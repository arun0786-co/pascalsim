//! pascalsim: predict the time of the measured README rows.
//!
//! usage: pascalsim [id-substring ...] [--out results/pred.csv] [--phase2 | --phase3]
//!        pascalsim --fit
//!
//! Without --phase2 it runs the calibration and development rows; with it,
//! only the held-out test rows (run once, at the frozen tag); --phase3 runs
//! truth/rows3.csv, the kernels added to macrograd-cuda later.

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

/// Time one row with the given config.
fn predict(cfg: &Config, m: &pascalsim::ptx::Module, id: &str) -> f64 {
    let mut p = prepare(id).expect("no launch sequence");
    time_row(cfg, m, &mut p).ms
}

/// Fit each of the 4 calibration constants to its row (docs/method.md), by
/// bisection on a log scale, twice round since they interact a little.
fn fit(m: &pascalsim::ptx::Module) {
    let mut cfg = Config::default();
    let rows = [
        ("launch_us", "cross_entropy/thread_per_row/64x10", 0.0028),
        ("dram_gbs", "elementwise/relu_forward/n=16777223", 0.371),
        ("l2_gbs", "matmul_naive/cols/2048", 35.2191),
        ("atom_cycles", "reduction/atomic/n=16777223", 27.4),
    ];
    for round in 0..2 {
        for (name, id, want) in rows {
            if name == "launch_us" {
                // the time is linear in the launch gap: solve for it directly
                let mut c = cfg.clone();
                c.launch_us = 0.0;
                let kernel = predict(&c, m, id);
                cfg.launch_us = (want - kernel) * 1000.0;
                println!("round {round} {name} = {:.4} (kernel alone {:.5} ms)", cfg.launch_us, kernel);
                continue;
            }
            let get = |c: &Config| match name {
                "dram_gbs" => c.dram_gbs,
                "l2_gbs" => c.l2_gbs,
                _ => c.atom_cycles,
            };
            let set = |c: &mut Config, v: f64| match name {
                "dram_gbs" => c.dram_gbs = v,
                "l2_gbs" => c.l2_gbs = v,
                _ => c.atom_cycles = v,
            };
            // more bandwidth is faster; more cycles per atomic is slower
            let faster_when_up = name != "atom_cycles";
            let (mut lo, mut hi) = (get(&cfg) / 3.0, get(&cfg) * 3.0);
            for _ in 0..14 {
                let mid = (lo * hi).sqrt();
                let mut c = cfg.clone();
                set(&mut c, mid);
                let t = predict(&c, m, id);
                if (t > want) == faster_when_up { lo = mid } else { hi = mid }
                if (t - want).abs() / want < 0.001 {
                    lo = mid;
                    hi = mid;
                    break;
                }
            }
            set(&mut cfg, (lo * hi).sqrt());
            let t = predict(&cfg, m, id);
            println!("round {round} {name} = {:.4} ({id}: {t:.5} ms, measured {want}, {:+.2}%)", get(&cfg), 100.0 * (t - want) / want);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|a| a == "--fit").unwrap_or(false) {
        fit(&parse(include_str!("../ptx/clang/kernels.ptx")));
        return;
    }
    let out = args.iter().position(|a| a == "--out").map(|i| args[i + 1].clone());
    let filters: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| !a.starts_with("--") && (*i == 0 || args[i - 1] != "--out"))
        .map(|(_, a)| a)
        .collect();
    let phase3 = args.iter().any(|a| a == "--phase3");
    let mut m = parse(include_str!("../ptx/clang/kernels.ptx"));
    if phase3 {
        m.kernels.extend(parse(include_str!("../ptx/clang/kernels3.ptx")).kernels);
    }
    let cfg = Config::default();
    let rows = std::fs::read_to_string(if phase3 { "truth/rows3.csv" } else { "truth/rows.csv" }).expect("run from the repo root");
    let mut lines = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    println!("{:45} {:>10} {:>10} {:>8} {:>7}", "row", "measured", "predicted", "error", "wall s");
    for line in rows.lines().skip(1) {
        let cols = csv_fields(line);
        let (id, role) = (cols[0].as_str(), cols[7].as_str());
        let measured: f64 = cols[5].parse().unwrap();
        let want_phase2 = args.iter().any(|a| a == "--phase2");
        if role == "not_simulated" || (!phase3 && (role == "phase2") != want_phase2) {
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
            "{id},{role},{measured},{:.6},{:.4},{},{},{},{},{},{},{:.0},{},{:.1}",
            r.ms, err, s.blocks_per_sm, s.warp_insts, s.machine_insts, s.l2_sectors, s.dram_sectors, s.shared_passes, s.cycles, s.blocks_skipped, wall
        ));
        std::io::stdout().flush().ok();
    }
    if !missing.is_empty() {
        println!("\nno launch sequence yet for {} rows: {}", missing.len(), missing.join(" "));
    }
    if let Some(path) = out {
        let mut f = std::fs::File::create(&path).unwrap();
        writeln!(f, "id,role,measured_ms,predicted_ms,error,blocks_per_sm,warp_insts,machine_insts,l2_sectors,dram_sectors,shared_passes,cycles,blocks_skipped,wall_s").unwrap();
        for l in lines {
            writeln!(f, "{l}").unwrap();
        }
    }
}
