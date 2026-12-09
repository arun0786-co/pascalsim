//! Every scored row of truth/rows.csv has a launch sequence: its kernels
//! exist and its arguments pack. Nothing is timed here.

use pascalsim::bench::prepare;
use pascalsim::func::Params;
use pascalsim::ptx::parse;

fn fields(line: &str) -> Vec<String> {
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

#[test]
fn every_scored_row_has_a_launch_sequence() {
    let m = parse(include_str!("../ptx/clang/kernels.ptx"));
    let rows = std::fs::read_to_string("truth/rows.csv").unwrap();
    let mut missing = Vec::new();
    let mut n = 0;
    for line in rows.lines().skip(1) {
        let f = fields(line);
        if f[7] == "not_simulated" {
            continue;
        }
        n += 1;
        match prepare(&f[0]) {
            None => missing.push(f[0].clone()),
            Some(p) => {
                assert!(!p.steps.is_empty(), "{}", f[0]);
                for s in &p.steps {
                    let k = m.kernel(&s.kernel);
                    Params::pack(k, &s.args);
                }
            }
        }
    }
    assert!(missing.is_empty(), "{} of {n} rows have no launch sequence: {missing:?}", missing.len());
}

#[test]
fn every_phase3_row_has_a_launch_sequence() {
    let mut m = parse(include_str!("../ptx/clang/kernels.ptx"));
    m.kernels.extend(parse(include_str!("../ptx/clang/kernels3.ptx")).kernels);
    let rows = std::fs::read_to_string("truth/rows3.csv").unwrap();
    let mut missing = Vec::new();
    for line in rows.lines().skip(1) {
        let id = fields(line)[0].clone();
        match prepare(&id) {
            None => missing.push(id),
            Some(p) => {
                assert!(!p.steps.is_empty(), "{id}");
                for s in &p.steps {
                    Params::pack(m.kernel(&s.kernel), &s.args);
                }
            }
        }
    }
    assert!(missing.is_empty(), "no launch sequence: {missing:?}");
}
