//! How much single config changes move chosen rows: one line per row, one
//! column per variant, each the error against the measured time.
//!
//! usage: cargo run --release --example sens -- results/freeze2_phase2.csv id-substring ...
use pascalsim::bench::{prepare, time_row};
use pascalsim::config::Config;
use pascalsim::ptx::parse;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let csv = std::fs::read_to_string(&args[0]).unwrap();
    let pats = &args[1..];
    let m = parse(include_str!("../ptx/clang/kernels.ptx"));
    let base = Config::default();
    let variants: Vec<(&str, Config)> = vec![
        ("base", base.clone()),
        ("l2+140", Config { lat_l2: base.lat_l2 + 140.0, ..base.clone() }),
        ("fill2", Config { dram_fill: 2, ..base.clone() }),
        ("both", Config { lat_l2: base.lat_l2 + 140.0, dram_fill: 2, ..base.clone() }),
        ("shared32", Config { lat_shared: 32.0, ..base.clone() }),
    ];
    print!("{:50}", "row");
    for (n, _) in &variants {
        print!(" {n:>9}");
    }
    println!();
    for line in csv.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let (id, meas) = (f[0], f[2].parse::<f64>().unwrap());
        if !pats.is_empty() && !pats.iter().any(|p| id.contains(p.as_str())) {
            continue;
        }
        print!("{id:50}");
        for (_, c) in &variants {
            let mut p = prepare(id).unwrap();
            let ms = time_row(c, &m, &mut p).ms;
            print!(" {:>+8.1}%", 100.0 * (ms / meas - 1.0));
        }
        println!();
    }
}
