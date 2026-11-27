//! How fast the functional model runs: warp instructions per second.
use pascalsim::func::{run, Arg, Dim3, Global, Params};
use pascalsim::ptx::parse;
use std::time::Instant;

fn main() {
    let m = parse(include_str!("../ptx/clang/kernels.ptx"));
    for (name, n, block, tile) in [("matmul_tiledILi32", 512usize, 32u32, 32u32), ("matmul_2dILi128", 512, 256, 128), ("matmul_cols", 512, 32, 32)] {
        let k = m.kernel(name);
        let mut g = Global::new();
        let a = g.alloc(4 * n * n);
        let b = g.alloc(4 * n * n);
        let c = g.alloc(4 * n * n);
        let p = Params::pack(k, &[Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(c), Arg::I32(n as i32), Arg::I32(n as i32), Arg::I32(n as i32)]);
        let grid = Dim3::new(n as u32 / tile, n as u32 / tile, 1);
        let blk = if block == 256 { Dim3::new(256, 1, 1) } else { Dim3::new(block, block, 1) };
        let t = Instant::now();
        let count = run(k, grid, blk, &p, &mut g);
        let s = t.elapsed().as_secs_f64();
        println!("{name:20} n={n}: {count} warp instructions in {s:.2} s, {:.1} M/s", count as f64 / s / 1e6);
    }
}
