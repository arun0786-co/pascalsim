//! An estimate of registers per thread, for kernels whose real count
//! (from ptxas) is not known.
//!
//! The estimate is the largest number of 32-bit values live at once, from a
//! liveness analysis of the scheduled PTX: a 64-bit register counts twice,
//! predicates live in their own file and count zero. ptxas allocates
//! registers with its own scheduling and rematerialization, so this is only
//! an approximation; `tests` compare it with the six counts the README gives.

use crate::ptx::{Kernel, Op, Operand, SINK};

fn width(name: &str) -> u32 {
    if name.starts_with("%p") {
        0
    } else if name.starts_with("%rd") || name.starts_with("%fd") || name == "%SP" || name == "%SPL" {
        2
    } else {
        1
    }
}

fn collect(o: &Operand, out: &mut Vec<u32>) {
    match o {
        Operand::Reg(r) => out.push(*r),
        Operand::Addr(b, _) => collect(b, out),
        Operand::Vec(rs) => out.extend(rs.iter().copied().filter(|&r| r != SINK)),
        _ => {}
    }
}

/// The live-value estimate mapped onto ptxas's counts by a straight line
/// fitted to the six README kernels (1.137 x - 15.26, rounded up): within
/// 8% of ptxas on those six. Used only where the real count is unknown.
pub fn corrected(k: &Kernel) -> u32 {
    let e = estimate(k) as f64;
    ((1.1371 * e - 15.261).ceil() as u32).clamp(16, 255)
}

pub fn estimate(k: &Kernel) -> u32 {
    let n = k.insts.len();
    let w: Vec<u32> = k.reg_names.iter().map(|s| width(s)).collect();
    let mut uses: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut defs: Vec<Vec<u32>> = Vec::with_capacity(n);
    for i in &k.insts {
        let mut u = Vec::new();
        let mut d = Vec::new();
        if let Some((p, _)) = i.guard {
            u.push(p);
        }
        let writes_first = !matches!(i.op, Op::St(_) | Op::Bra | Op::Ret | Op::Bar);
        for (j, o) in i.ops.iter().enumerate() {
            if j == 0 && writes_first && !matches!(o, Operand::Addr(..)) {
                collect(o, &mut d);
            } else {
                collect(o, &mut u);
            }
        }
        // a guarded write may not happen, so the old value stays live
        if i.guard.is_some() {
            u.extend(d.iter().copied());
        }
        uses.push(u);
        defs.push(d);
    }
    let succ = |pc: usize| -> Vec<usize> {
        let i = &k.insts[pc];
        match i.op {
            Op::Bra if i.guard.is_some() => vec![i.target, pc + 1],
            Op::Bra => vec![i.target],
            Op::Ret if i.guard.is_none() => vec![],
            _ => vec![pc + 1],
        }
        .into_iter()
        .filter(|&s| s < n)
        .collect()
    };
    // live-in per instruction, iterated to a fixed point (bitsets as Vec<u64>)
    let words = k.nregs.div_ceil(64);
    let mut live_in = vec![vec![0u64; words]; n];
    let mut changed = true;
    while changed {
        changed = false;
        for pc in (0..n).rev() {
            let mut out = vec![0u64; words];
            for s in succ(pc) {
                for (o, x) in out.iter_mut().zip(&live_in[s]) {
                    *o |= x;
                }
            }
            for &d in &defs[pc] {
                out[d as usize / 64] &= !(1 << (d % 64));
            }
            for &u in &uses[pc] {
                out[u as usize / 64] |= 1 << (u % 64);
            }
            if out != live_in[pc] {
                live_in[pc] = out;
                changed = true;
            }
        }
    }
    let mut most = 0;
    for pc in 0..n {
        let mut c = 0;
        for r in 0..k.nregs {
            if live_in[pc][r / 64] >> (r % 64) & 1 == 1 {
                c += w[r];
            }
        }
        // values written here are live too, at the same time as the inputs
        c += defs[pc].iter().map(|&d| w[d as usize]).sum::<u32>();
        most = most.max(c);
    }
    most
}

#[cfg(test)]
mod tests {
    use crate::ptx::parse;

    /// The estimate against ptxas's counts for the measured build (README
    /// resources table). Printed, not asserted exactly: it is an estimate.
    #[test]
    fn against_readme_counts() {
        let m = parse(include_str!("../ptx/clang/kernels.ptx"));
        let known = [
            ("matmul_rows", 32),
            ("matmul_cols", 32),
            ("matmul_tiledILi16", 27),
            ("matmul_tiled_k12matmul_tiledILi32", 28),
            ("matmul_1dILi64", 64),
            ("matmul_2dILi128", 120),
        ];
        let mut worst = 0.0f64;
        for (name, real) in known {
            let e = super::estimate(m.kernel(name));
            let rel = (e as f64 - real as f64) / real as f64;
            println!("{name:40} ptxas {real:4} estimate {e:4} ({:+.0}%)", 100.0 * rel);
            worst = worst.max(rel.abs());
        }
        assert!(worst < 0.6, "estimate off by {:.0}%", 100.0 * worst);
    }
}
