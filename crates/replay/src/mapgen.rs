//! `replay mapgen`: inspect one generated map (parameters, attempts, ASCII
//! top view) or sweep many seeds for rejection rate, fallbacks and timing.

use std::time::Instant;

use sim::level::Obb;
use sim::mapgen::{self, GeneratedMap, MapGenParams, PieceKind};
use sim::Vec3;

/// Parse a decimal or `0x` hex u64.
pub fn parse_seed(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

/// Height of the top surface of `b` above (x, z), if the point is over it.
fn top_at(b: &Obb, x: f64, z: f64) -> Option<f64> {
    let d = Vec3::new(x - b.center.x, 0.0, z - b.center.z);
    let by = b.basis.y;
    if by.y < 0.5 {
        return None;
    }
    let dy = (b.half.y - by.x * d.x - by.z * d.z) / by.y;
    let d = Vec3::new(d.x, dy, d.z);
    if d.dot(b.basis.x).abs() <= b.half.x && d.dot(b.basis.z).abs() <= b.half.z {
        Some(b.center.y + dy)
    } else {
        None
    }
}

/// Top view at 1 m: `#` outer wall, `.` floor, digits = top height in 0.5 m
/// units (2 = 1 m, 5 = 2.5 m), `/` ramp, `=` crawlspace roof, `A`/`B`
/// spawns, `P` pickups. +z (side A) is at the top.
pub fn ascii(m: &GeneratedMap) -> String {
    let (w, d) = (m.width as i64, m.depth as i64);
    let mut rows = Vec::new();
    let border = "#".repeat(w as usize + 2);
    rows.push(border.clone());
    for jz in 0..d {
        let z = m.depth * 0.5 - jz as f64 - 0.5;
        let mut row = String::from("#");
        for ix in 0..w {
            let x = -m.width * 0.5 + ix as f64 + 0.5;
            let mut best: Option<(f64, char)> = None;
            // Boxes 0..5 are the floor and outer walls; pieces follow in order.
            for (b, piece) in m.boxes.iter().skip(5).zip(&m.pieces) {
                if let Some(h) = top_at(b, x, z) {
                    let ch = match piece.kind {
                        PieceKind::Ramp => '/',
                        PieceKind::CrawlRoof => '=',
                        PieceKind::Rail => 'i',
                        _ => char::from_digit(((h / 0.5).round() as u32).clamp(1, 9), 10).unwrap(),
                    };
                    if best.is_none_or(|(bh, _)| h > bh) {
                        best = Some((h, ch));
                    }
                }
            }
            row.push(best.map_or('.', |b| b.1));
        }
        row.push('#');
        rows.push(row);
    }
    rows.push(border);
    let mut grid: Vec<Vec<char>> = rows.iter().map(|r| r.chars().collect()).collect();
    let mut mark = |p: Vec3, c: char| {
        let ix = (p.x + m.width * 0.5).floor() as i64 + 1;
        let jz = (m.depth * 0.5 - p.z).floor() as i64 + 1;
        if ix >= 0 && jz >= 0 && (jz as usize) < grid.len() && (ix as usize) < grid[0].len() {
            grid[jz as usize][ix as usize] = c;
        }
    };
    for k in &m.pickups {
        mark(k.base, 'P');
    }
    mark(m.spawns[0].pos, 'A');
    mark(m.spawns[1].pos, 'B');
    grid.iter()
        .map(|r| r.iter().collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn show(seed: u64) {
    let p = MapGenParams::default();
    let t0 = Instant::now();
    let r = mapgen::generate_report(seed, &p);
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let m = &r.map;
    let count = |k: PieceKind| m.pieces.iter().filter(|q| q.kind == k).count();
    println!("map {} (seed {seed}, 0x{seed:016x})", m.id);
    println!(
        "symmetry {} · {} x {} m · attempts {}{} · {:.2} ms",
        m.symmetry.as_str(),
        m.width,
        m.depth,
        m.attempts,
        if m.fallback { " (FALLBACK)" } else { "" },
        ms
    );
    if !r.rejects.is_empty() {
        let names: Vec<_> = r.rejects.iter().map(|x| x.as_str()).collect();
        println!("rejected: {}", names.join(", "));
    }
    println!(
        "verticality {} · crawlspace {} · {} boxes: {} low walls, {} rails, {} crates, {} full walls, {} pillars, {} platforms, {} ramps",
        m.has_verticality,
        m.has_crawlspace,
        m.boxes.len(),
        count(PieceKind::LowWall),
        count(PieceKind::Rail),
        count(PieceKind::Crate),
        count(PieceKind::FullWall),
        count(PieceKind::Pillar),
        count(PieceKind::Platform),
        count(PieceKind::Ramp),
    );
    for (i, s) in m.spawns.iter().enumerate() {
        println!(
            "spawn {}: ({:.2}, {:.2}, {:.2}) yaw {:.1}°",
            ["A", "B"][i],
            s.pos.x,
            s.pos.y,
            s.pos.z,
            s.yaw.to_degrees()
        );
    }
    for k in &m.pickups {
        println!("pickup ({:.2}, {:.2}, {:.2})", k.base.x, k.base.y, k.base.z);
    }
    println!(
        "open lanes {:.0}%",
        mapgen::open_lane_fraction(m, &sim::Tuning::default()) * 100.0
    );
    println!("{}", ascii(m));
    println!("legend: # wall  . floor  digits top height x0.5 m  / ramp  = crawlspace roof  A B spawns  P pickup");
}

pub fn sweep(start: u64, count: u64) {
    let p = MapGenParams::default();
    let mut fallbacks = Vec::new();
    let (mut rejected, mut attempts) = (0usize, 0u64);
    let mut reasons: Vec<(&str, usize)> = Vec::new();
    let (mut worst, mut worst_seed, mut total) = (0.0f64, start, 0.0f64);
    let (mut rot, mut vert, mut crawl) = (0, 0, 0);
    for seed in start..start.saturating_add(count) {
        let t0 = Instant::now();
        let r = mapgen::generate_report(seed, &p);
        let dt = t0.elapsed().as_secs_f64();
        total += dt;
        if dt > worst {
            worst = dt;
            worst_seed = seed;
        }
        attempts += r.map.attempts as u64;
        rejected += r.rejects.len();
        for x in &r.rejects {
            match reasons.iter_mut().find(|(n, _)| *n == x.as_str()) {
                Some(e) => e.1 += 1,
                None => reasons.push((x.as_str(), 1)),
            }
        }
        if r.map.fallback {
            fallbacks.push(seed);
        }
        rot += (r.map.symmetry == sim::Symmetry::Rotate180) as usize;
        vert += r.map.has_verticality as usize;
        crawl += r.map.has_crawlspace as usize;
    }
    let n = count.max(1) as f64;
    println!(
        "{count} seeds from {start}: {} fallbacks ({:.2}%), {rejected} rejected attempts ({:.1}% of {attempts})",
        fallbacks.len(),
        fallbacks.len() as f64 / n * 100.0,
        rejected as f64 / attempts.max(1) as f64 * 100.0
    );
    reasons.sort_by_key(|r| std::cmp::Reverse(r.1));
    for (name, c) in &reasons {
        println!("  {name}: {c}");
    }
    println!(
        "rotate180 {:.0}% · verticality {:.0}% · crawlspace {:.0}%",
        rot as f64 / n * 100.0,
        vert as f64 / n * 100.0,
        crawl as f64 / n * 100.0
    );
    println!(
        "time: {:.2} ms mean, {:.2} ms worst (seed {worst_seed})",
        total / n * 1e3,
        worst * 1e3
    );
    if !fallbacks.is_empty() {
        println!(
            "fallback seeds: {:?}",
            &fallbacks[..fallbacks.len().min(20)]
        );
    }
}
