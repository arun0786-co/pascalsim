//! pascalsim: predict the time of the measured README rows.
//!
//! usage: pascalsim [id-substring ...] [--out results/pred.csv]

use pascalsim::bench::{prepare, time_row};
use pascalsim::config::Config;
use pascalsim::ptx::parse;
use std::io::Write;
use std::time::Instant;

/// Split one CSV line, honouring double quotes.
fn csv_fields(line: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    let mut quoted = false;
    for c in line.chars() {
        match c {
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(String::new()),
            c => out.last_mut().unwrap().push(c),
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.iter().position(|a| a == "--out").map(|i| args[i + 1].clone());
    let filters: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| !a.starts_with("--") && (*i == 0 || args[i - 1] != "--out"))
        .map(|(_, a)| a)
        .collect();
    let m = parse(include_str!("../ptx/clang/kernels.ptx"));
    let cfg = Config::default();
    let rows = std::fs::read_to_string("truth/rows.csv").expect("run from the repo root");
    let mut lines = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    println!("{:45} {:>10} {:>10} {:>8} {:>7}", "row", "measured", "predicted", "error", "wall s");
    for line in rows.lines().skip(1) {
        let cols = csv_fields(line);
        let (id, role) = (cols[0].as_str(), cols[7].as_str());
        let measured: f64 = cols[5].parse().unwrap();
        if role == "not_simulated" || role == "phase2" {
            continue;
        }
        if !filters.is_empty() && !filters.iter().any(|f| id.contains(f.as_str())) {
            continue;
        }
        let Some(mut p) = prepare(id) else {
            missing.push(id.to_string());
            continue;
        };
        let t = Instant::now();
        let r = time_row(&cfg, &m, &mut p);
        let wall = t.elapsed().as_secs_f64();
        let err = (r.ms - measured) / measured;
        println!("{id:45} {measured:>10.4} {:>10.4} {:>+7.1}% {wall:>7.1}", r.ms, 100.0 * err);
        let s = &r.stats[0];
        lines.push(format!(
            "{id},{role},{measured},{:.6},{:.4},{},{},{},{},{:.1}",
            r.ms, err, s.blocks_per_sm, s.warp_insts, s.l2_sectors, s.dram_sectors, wall
        ));
        std::io::stdout().flush().ok();
    }
    if !missing.is_empty() {
        println!("\nno launch sequence yet for {} rows: {}", missing.len(), missing.join(" "));
    }
    if let Some(path) = out {
        let mut f = std::fs::File::create(&path).unwrap();
        writeln!(f, "id,role,measured_ms,predicted_ms,error,blocks_per_sm,warp_insts,l2_sectors,dram_sectors,wall_s").unwrap();
        for l in lines {
            writeln!(f, "{l}").unwrap();
        }
    }
}
