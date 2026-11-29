//! Shared loads per kernel after merging (32-bit, 128-bit), to compare with the SASS.
use pascalsim::ptx::{parse, Op, Space};

fn main() {
    let m = parse(include_str!("../ptx/clang/kernels.ptx"));
    for k in &m.kernels {
        let ld = |v: u8| k.insts.iter().filter(|i| i.op == Op::Ld(Space::Shared) && i.vec == v).count();
        if ld(1) + ld(2) + ld(4) > 0 {
            println!("{} {} {} {}", ld(1), ld(2), ld(4), k.name);
        }
    }
}
