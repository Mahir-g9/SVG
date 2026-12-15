use axum::{
    extract::DefaultBodyLimit,
    http::Method,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, net::SocketAddr, sync::Arc};
use tokio::sync::Semaphore;
use tower_http::cors::{Any, CorsLayer};

#[derive(Deserialize, Clone, Default)]
struct Weights {
    color_threshold: Option<f64>,
    simplify_tol: Option<f64>,
    smooth: Option<usize>,
    swarm: Option<usize>,
    palette_max: Option<usize>,
    fill_holes: Option<f64>,
    sharpen: Option<f64>,
    bg_snap: Option<f64>,
}

#[derive(Deserialize)]
struct VectorizeReq {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    weights: Option<Weights>,
}

#[derive(Serialize)]
struct VectorizeRes {
    bots: usize,
    best_score: f64,
    avg_score: f64,
    svg: String,
    weights: ResolvedWeights,
}

#[derive(Serialize, Clone)]
struct ResolvedWeights {
    color_threshold: f64,
    simplify_tol: f64,
    smooth: usize,
    swarm: usize,
    palette_max: usize,
    fill_holes: f64,
    sharpen: f64,
    bg_snap: f64,
}

impl ResolvedWeights {
    fn from_opt(w: Option<Weights>) -> Self {
        let w = w.unwrap_or_default();
        Self {
            color_threshold: w.color_threshold.unwrap_or(1100.0).clamp(200.0, 6000.0),
            simplify_tol: w.simplify_tol.unwrap_or(3.2).clamp(1.2, 8.5),
            smooth: w.smooth.unwrap_or(2).clamp(1, 4),
            swarm: w.swarm.unwrap_or(500).clamp(50, 1000),
            palette_max: w.palette_max.unwrap_or(8).clamp(2, 14),
            fill_holes: if w.fill_holes.unwrap_or(1.0) > 0.5 { 1.0 } else { 0.0 },
            sharpen: if w.sharpen.unwrap_or(0.0) > 0.5 { 1.0 } else { 0.0 },
            bg_snap: if w.bg_snap.unwrap_or(0.0) > 0.5 { 1.0 } else { 0.0 },
        }
    }
}

struct Lcg(u64);
impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 32) as f64) / (u32::MAX as f64)
    }
}

fn mutate(base: &ResolvedWeights, rng: &mut Lcg) -> ResolvedWeights {
    let mut w = base.clone();
    if rng.next_f64() < 0.45 {
        w.color_threshold = (w.color_threshold + (rng.next_f64() - 0.5) * 600.0).clamp(200.0, 6000.0);
    }
    if rng.next_f64() < 0.45 {
        w.simplify_tol = (w.simplify_tol + (rng.next_f64() - 0.5) * 1.6).clamp(1.2, 8.5);
    }
    if rng.next_f64() < 0.35 {
        let delta = ((rng.next_f64() - 0.5) * 4.0).round() as isize;
        w.smooth = ((w.smooth as isize) + delta).clamp(1, 4) as usize;
    }
    if rng.next_f64() < 0.30 {
        let delta = ((rng.next_f64() - 0.5) * 6.0).round() as isize;
        w.palette_max = ((w.palette_max as isize) + delta).clamp(2, 14) as usize;
    }
    if rng.next_f64() < 0.25 {
        w.fill_holes = if w.fill_holes > 0.5 { 0.0 } else { 1.0 };
    }
    if rng.next_f64() < 0.20 {
        w.sharpen = if w.sharpen > 0.5 { 0.0 } else { 1.0 };
    }
    if rng.next_f64() < 0.25 {
        w.bg_snap = if w.bg_snap > 0.5 { 0.0 } else { 1.0 };
    }
    w
}

fn is_corner(prev: (f64, f64), curr: (f64, f64), next: (f64, f64), cos_thresh: f64) -> bool {
    let v1x = prev.0 - curr.0;
    let v1y = prev.1 - curr.1;
    let v2x = next.0 - curr.0;
    let v2y = next.1 - curr.1;
    let l1 = (v1x * v1x + v1y * v1y).sqrt();
    let l2 = (v2x * v2x + v2y * v2y).sqrt();
    if l1 < 1e-6 || l2 < 1e-6 {
        return true;
    }
    let cos_a = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
    // cos_a > cos_thresh means sharper angle than threshold (e.g., 0.35 ~ 70 deg)
    cos_a > cos_thresh
}

fn pt_seg_dist_sq(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (mut x, mut y) = a;
    let dx = b.0 - x;
    let dy = b.1 - y;
    let len_sq = dx * dx + dy * dy;
    if len_sq > 0.0 {
        let t = (((p.0 - x) * dx + (p.1 - y) * dy) / len_sq).clamp(0.0, 1.0);
        x += dx * t;
        y += dy * t;
    }
    let ex = p.0 - x;
    let ey = p.1 - y;
    ex * ex + ey * ey
}

fn rdp_step(pts: &[(f64, f64)], first: usize, last: usize, sq_tol: f64, out: &mut Vec<(f64, f64)>) {
    let mut max_d = sq_tol;
    let mut idx = None;
    for i in (first + 1)..last {
        let d = pt_seg_dist_sq(pts[i], pts[first], pts[last]);
        if d > max_d {
            max_d = d;
            idx = Some(i);
        }
    }
    if let Some(m) = idx {
        if m - first > 1 {
            rdp_step(pts, first, m, sq_tol, out);
        }
        out.push(pts[m]);
        if last - m > 1 {
            rdp_step(pts, m, last, sq_tol, out);
        }
    }
}

fn simplify_closed(pts: &[(f64, f64)], tol: f64) -> Vec<(f64, f64)> {
    let n = pts.len();
    if n < 4 {
        return pts.to_vec();
    }
    // Split at sharpest point so closed loop simplifies cleanly without seam bias
    let mut split = 0usize;
    let mut max_span = -1.0f64;
    for i in 0..n {
        let a = pts[(i + n - 1) % n];
        let b = pts[i];
        let c = pts[(i + 1) % n];
        let d = (a.0 - b.0).hypot(a.1 - b.1) + (c.0 - b.0).hypot(c.1 - b.1);
        if d > max_span {
            max_span = d;
            split = i;
        }
    }
    let mut ordered = Vec::with_capacity(n + 1);
    for k in 0..n {
        ordered.push(pts[(split + k) % n]);
    }
    ordered.push(ordered[0]);

    let mut out = vec![ordered[0]];
    rdp_step(&ordered, 0, ordered.len() - 1, tol * tol, &mut out);
    out.push(*ordered.last().unwrap());
    if out.len() > 1 {
        out.pop();
    }
    out
}

fn build_corner_aware_d(poly: &[(f64, f64)], sharpen_mode: bool) -> String {
    let n = poly.len();
    if n < 3 {
        return String::new();
    }

    let mut corners = vec![false; n];
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        corners[i] = sharpen_mode || is_corner(prev, curr, next, 0.30);
    }

    // Ensure at least one anchor point
    let start_idx = corners.iter().position(|&c| c).unwrap_or(0);
    let r2 = |v: f64| (v * 100.0).round() / 100.0;

    let mut d = format!("M{} {} ", r2(poly[start_idx].0), r2(poly[start_idx].1));
    let mut i = 1usize;
    while i <= n {
        let idx1 = (start_idx + i) % n;
        let p1 = poly[idx1];

        if corners[idx1] {
            d.push_str(&format!("L{} {} ", r2(p1.0), r2(p1.1)));
            i += 1;
        } else if i < n {
            let idx2 = (start_idx + i + 1) % n;
            let p2 = poly[idx2];
            let mid_x = r2((p1.0 + p2.0) * 0.5);
            let mid_y = r2((p1.1 + p2.1) * 0.5);
            d.push_str(&format!("Q{} {} {} {} ", r2(p1.0), r2(p1.1), mid_x, mid_y));
            if corners[idx2] {
                d.push_str(&format!("L{} {} ", r2(p2.0), r2(p2.1)));
                i += 2;
            } else {
                i += 1;
            }
        } else {
            d.push_str(&format!("L{} {} ", r2(p1.0), r2(p1.1)));
            i += 1;
        }
    }
    d.push_str("Z ");
    d
}

fn trace_contours(mask: &[u8], w: usize, h: usize) -> Vec<Vec<(f64, f64)>> {
    let mut edges: HashMap<(i32, i32), Vec<(i32, i32)>> = HashMap::new();
    let mut push_edge = |x1: i32, y1: i32, x2: i32, y2: i32| {
        edges.entry((x1, y1)).or_default().push((x2, y2));
    };

    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] == 0 {
                continue;
            }
            let xi = x as i32;
            let yi = y as i32;
            if y == 0 || mask[(y - 1) * w + x] == 0 {
                push_edge(xi, yi, xi + 1, yi);
            }
            if x == w - 1 || mask[y * w + x + 1] == 0 {
                push_edge(xi + 1, yi, xi + 1, yi + 1);
            }
            if y == h - 1 || mask[(y + 1) * w + x] == 0 {
                push_edge(xi + 1, yi + 1, xi, yi + 1);
            }
            if x == 0 || mask[y * w + x - 1] == 0 {
                push_edge(xi, yi + 1, xi, yi);
            }
        }
    }

    let mut contours = Vec::new();
    while !edges.is_empty() {
        let (sx, sy) = *edges.keys().next().unwrap();
        let (mut cx, mut cy) = (sx, sy);
        let mut pts = vec![(cx as f64, cy as f64)];
        let mut guard = 0;
        while guard < 60000 {
            guard += 1;
            let next_pt = if let Some(arr) = edges.get_mut(&(cx, cy)) {
                let p = arr.pop();
                if arr.is_empty() {
                    edges.remove(&(cx, cy));
                }
                p
            } else {
                None
            };
            let Some((nx, ny)) = next_pt else { break; };
            cx = nx;
            cy = ny;
            if cx == sx && cy == sy {
                break;
            }
            pts.push((cx as f64, cy as f64));
        }
        if pts.len() >= 4 {
            contours.push(pts);
        }
    }
    contours
}

fn build_svg_and_score(pixels: &[u8], w: usize, h: usize, weights: &ResolvedWeights) -> (String, f64) {
    let total = w * h;
    if pixels.len() < total * 4 {
        return (String::new(), 0.0);
    }

    let bg_r = pixels[0];
    let bg_g = pixels[1];
    let bg_b = pixels[2];

    let mut hist: HashMap<u32, usize> = HashMap::new();
    for chunk in pixels.chunks_exact(4).take(total) {
        let mut r = chunk[0];
        let mut g = chunk[1];
        let mut b = chunk[2];
        if weights.bg_snap > 0.5 {
            let dr = r as f64 - bg_r as f64;
            let dg = g as f64 - bg_g as f64;
            let db = b as f64 - bg_b as f64;
            if dr * dr + dg * dg + db * db < 2800.0 {
                r = bg_r;
                g = bg_g;
                b = bg_b;
            }
        }
        let qr = (r >> 3) << 3;
        let qg = (g >> 3) << 3;
        let qb = (b >> 3) << 3;
        let key = ((qr as u32) << 16) | ((qg as u32) << 8) | (qb as u32);
        *hist.entry(key).or_insert(0) += 1;
    }

    let mut sorted: Vec<(u32, usize)> = hist.into_iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1));

    let mut palette: Vec<[u8; 3]> = Vec::new();
    for (k, _) in sorted {
        let r = ((k >> 16) & 255) as u8;
        let g = ((k >> 8) & 255) as u8;
        let b = (k & 255) as u8;
        let near = palette.iter().any(|p| {
            let dr = r as f64 - p[0] as f64;
            let dg = g as f64 - p[1] as f64;
            let db = b as f64 - p[2] as f64;
            dr * dr + dg * dg + db * db < weights.color_threshold
        });
        if !near {
            palette.push([r, g, b]);
            if palette.len() >= weights.palette_max {
                break;
            }
        }
    }
    if palette.is_empty() {
        palette.push([bg_r, bg_g, bg_b]);
    }

    let mut labels = vec![0usize; total];
    let mut approx_rgb = vec![0u8; total * 3];

    for (p, chunk) in pixels.chunks_exact(4).take(total).enumerate() {
        let r = chunk[0] as f64;
        let g = chunk[1] as f64;
        let b = chunk[2] as f64;
        let mut best_idx = 0usize;
        let mut best_dist = f64::INFINITY;
        for (j, col) in palette.iter().enumerate() {
            let dr = r - col[0] as f64;
            let dg = g - col[1] as f64;
            let db = b - col[2] as f64;
            let d = dr * dr + dg * dg + db * db;
            if d < best_dist {
                best_dist = d;
                best_idx = j;
            }
        }
        labels[p] = best_idx;
        approx_rgb[p * 3] = palette[best_idx][0];
        approx_rgb[p * 3 + 1] = palette[best_idx][1];
        approx_rgb[p * 3 + 2] = palette[best_idx][2];
    }

    // Clean isolated anti-aliasing specks
    if w > 2 && h > 2 {
        let copy = labels.clone();
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = y * w + x;
                let n = [copy[idx - 1], copy[idx + 1], copy[idx - w], copy[idx + w]];
                let same = n.iter().filter(|&&v| v == copy[idx]).count();
                if same == 0 || (weights.fill_holes > 0.5 && same <= 1) {
                    let mut counts: HashMap<usize, usize> = HashMap::new();
                    for &v in &n {
                        *counts.entry(v).or_insert(0) += 1;
                    }
                    if let Some((&top_lbl, _)) = counts.iter().max_by_key(|(_, &c)| c) {
                        labels[idx] = top_lbl;
                        approx_rgb[idx * 3] = palette[top_lbl][0];
                        approx_rgb[idx * 3 + 1] = palette[top_lbl][1];
                        approx_rgb[idx * 3 + 2] = palette[top_lbl][2];
                    }
                }
            }
        }
    }

    // Weight non-background pixels 4x higher so background-only tricks don't fake 90%+
    let mut weighted_err = 0.0f64;
    let mut weight_sum = 0.0f64;
    for p in 0..total {
        let tr = pixels[p * 4] as f64;
        let tg = pixels[p * 4 + 1] as f64;
        let tb = pixels[p * 4 + 2] as f64;
        let bg_dist = ((tr - bg_r as f64).powi(2) + (tg - bg_g as f64).powi(2) + (tb - bg_b as f64).powi(2)).sqrt();
        let px_weight = if bg_dist > 25.0 { 4.0 } else { 1.0 };

        let diff = ((approx_rgb[p * 3] as f64 - tr).abs()
            + (approx_rgb[p * 3 + 1] as f64 - tg).abs()
            + (approx_rgb[p * 3 + 2] as f64 - tb).abs()) / (3.0 * 255.0);

        weighted_err += diff * px_weight;
        weight_sum += px_weight;
    }
    let score = (1.0 - (weighted_err / weight_sum.max(1.0))).clamp(0.0, 1.0);

    let min_area = ((total as f64) * 0.0015).round().max(16.0) as usize;
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" shape-rendering="geometricPrecision">"#
    );

    for (pi, col) in palette.iter().enumerate() {
        let mut mask = vec![0u8; total];
        let mut cnt = 0usize;
        for i in 0..total {
            if labels[i] == pi {
                mask[i] = 1;
                cnt += 1;
            }
        }
        if cnt < min_area {
            continue;
        }
        let contours = trace_contours(&mask, w, h);
        let mut d_path = String::new();
        for cpts in contours {
            if cpts.len() < 6 {
                continue;
            }
            let simp = simplify_closed(&cpts, weights.simplify_tol.max(2.0));
            if simp.len() < 3 {
                continue;
            }
            d_path.push_str(&build_corner_aware_d(&simp, weights.sharpen > 0.5));
        }
        if !d_path.trim().is_empty() {
            svg.push_str(&format!(
                r##"<path d="{}" fill="#{:02x}{:02x}{:02x}" fill-rule="evenodd"/>"##,
                d_path.trim(),
                col[0],
                col[1],
                col[2]
            ));
        }
    }
    svg.push_str("</svg>");
    (svg, score)
}

async fn run_swarm(Json(req): Json<VectorizeReq>, sem: Arc<Semaphore>) -> Json<VectorizeRes> {
    let _permit = sem.acquire().await.unwrap();
    let base_w = ResolvedWeights::from_opt(req.weights);
    let bots = base_w.swarm;
    let w = req.width.clamp(8, 512);
    let h = req.height.clamp(8, 512);
    let pixels = req.pixels;

    let res = tokio::task::spawn_blocking(move || {
        let mut rng = Lcg(0x9E3779B97F4A7C15 ^ ((w as u64) << 16) ^ (h as u64));
        let mut best_score = -1.0f64;
        let mut best_svg = String::new();
        let mut best_weights = base_w.clone();
        let mut score_sum = 0.0f64;

        for _ in 0..bots {
            let cand_w = mutate(&base_w, &mut rng);
            let (svg, score) = build_svg_and_score(&pixels, w, h, &cand_w);
            score_sum += score;
            if score > best_score {
                best_score = score;
                best_svg = svg;
                best_weights = cand_w;
            }
        }

        VectorizeRes {
            bots,
            best_score: best_score.max(0.0),
            avg_score: score_sum / (bots.max(1) as f64),
            svg: best_svg,
            weights: best_weights,
        }
    })
    .await
    .unwrap();

    Json(res)
}

#[tokio::main]
async fn main() {
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(10000);

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers(Any);

    let swarm_sem = Arc::new(Semaphore::new(4));
    let app = Router::new()
        .route("/", get(|| async { "Rust SVG Swarm API online" }))
        .route("/health", get(|| async { "ok" }))
        .route(
            "/vectorize",
            post({
                let sem = swarm_sem.clone();
                move |body| run_swarm(body, sem)
            }),
        )
        .layer(DefaultBodyLimit::max(10 * 1024 * 1024))
        .layer(cors);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    println!("Listening on http://{}", addr);
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
