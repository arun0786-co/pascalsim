//! Every vendored kernel, run through the functional model at small sizes
//! and checked against a CPU version in double precision, with the same
//! error measures as macrograd-cuda's own tests.

use pascalsim::func::{run, Arg, Dim3, Global, Params};
use pascalsim::ptx::{parse, Kernel, Module};
use std::sync::OnceLock;

fn module() -> &'static Module {
    static M: OnceLock<Module> = OnceLock::new();
    M.get_or_init(|| parse(include_str!("../ptx/clang/kernels.ptx")))
}

/// xorshift, so tests need no dependencies
struct Rng(u64);
impl Rng {
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * ((self.0 >> 40) as f32 / (1u64 << 24) as f32)
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(lo, hi)).collect()
    }
}

fn launch(k: &Kernel, g: &mut Global, grid: (u32, u32), block: (u32, u32), args: &[Arg]) {
    let p = Params::pack(k, args);
    run(k, Dim3::new(grid.0, grid.1, 1), Dim3::new(block.0, block.1, 1), &p, g);
}

fn buf(g: &mut Global, v: &[f32]) -> u64 {
    let a = g.alloc(4 * v.len());
    g.write_f32(a, v);
    a
}

#[test]
fn vector_add_exact() {
    let k = module().kernel("vector_add");
    let n = 100_003;
    let mut r = Rng(1);
    let (a, b) = (r.vec(n, -1.0, 1.0), r.vec(n, -1.0, 1.0));
    let mut g = Global::new();
    let (da, db, dc) = (buf(&mut g, &a), buf(&mut g, &b), buf(&mut g, &vec![f32::NAN; n]));
    launch(k, &mut g, ((n as u32).div_ceil(256), 1), (256, 1), &[Arg::Ptr(da), Arg::Ptr(db), Arg::Ptr(dc), Arg::I32(n as i32)]);
    let c = g.read_f32(dc, n);
    for i in 0..n {
        assert_eq!(c[i], a[i] + b[i], "at {i}");
    }
}

fn inputs_elementwise(n: usize) -> Vec<f32> {
    // uniform in [-6, 6] plus 0, tiny values and values up to +-100, as in the README
    let mut r = Rng(7);
    let mut x = r.vec(n, -6.0, 6.0);
    let special = [0.0, -0.0, 1e-30, -1e-30, 1e-7, 100.0, -100.0, 20.0, -20.0, 88.0, -88.0];
    x[..special.len()].copy_from_slice(&special);
    x
}

#[test]
fn elementwise_against_double() {
    let m = module();
    let n = 20_000;
    let x = inputs_elementwise(n);
    let mut r = Rng(3);
    let dy = r.vec(n, -1.0, 1.0);
    let dx0 = r.vec(n, -1.0, 1.0);
    type Ref = fn(f64) -> f64;
    let k = (2.0f64 / std::f64::consts::PI).sqrt();
    let ops: [(&str, Ref, Ref, bool); 4] = [
        ("Relu", |x| x.max(0.0), |x| if x > 0.0 { 1.0 } else { 0.0 }, false),
        ("Tanh", f64::tanh, |x| 1.0 - x.tanh().powi(2), true),
        ("Sigmoid", |x| 1.0 / (1.0 + (-x).exp()), |x| { let s = 1.0 / (1.0 + (-x).exp()); s * (1.0 - s) }, true),
        ("Gelu", |x| { let k = (2.0f64 / std::f64::consts::PI).sqrt(); 0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh()) },
         |x| { let k = (2.0f64 / std::f64::consts::PI).sqrt(); let t = (k * (x + 0.044715 * x * x * x)).tanh();
               0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * x * x) }, false),
    ];
    let _ = k;
    for (name, fwd, slope, from_y) in ops {
        let mut g = Global::new();
        let dxin = buf(&mut g, &x);
        let dyout = buf(&mut g, &vec![f32::NAN; n]);
        let fk = m.kernel(&format!("forward_kernelINS_{}{}", name.len(), name));
        launch(fk, &mut g, ((n as u32).div_ceil(256), 1), (256, 1), &[Arg::Ptr(dxin), Arg::Ptr(dyout), Arg::I32(n as i32)]);
        let y = g.read_f32(dyout, n);
        let mut worst = 0.0f64;
        for i in 0..n {
            let want = fwd(x[i] as f64);
            worst = worst.max((y[i] as f64 - want).abs() / (1.0 + want.abs()));
        }
        assert!(worst < 1e-6, "{name} forward error {worst}");

        // backward: dx += dy * f'(x), slope from y for tanh and sigmoid
        let ddy = buf(&mut g, &dy);
        let ddx = buf(&mut g, &dx0);
        let input = if from_y { dyout } else { dxin };
        let bk = m.kernel(&format!("backward_kernelINS_{}{}", name.len(), name));
        launch(bk, &mut g, ((n as u32).div_ceil(256), 1), (256, 1), &[Arg::Ptr(input), Arg::Ptr(ddy), Arg::Ptr(ddx), Arg::I32(n as i32)]);
        let dx = g.read_f32(ddx, n);
        let mut worst = 0.0f64;
        for i in 0..n {
            let want = dx0[i] as f64 + dy[i] as f64 * slope(x[i] as f64);
            worst = worst.max((dx[i] as f64 - want).abs() / (1.0 + want.abs()));
        }
        assert!(worst < 1e-6, "{name} backward error {worst}");
    }
}

const SIZES: [usize; 12] = [1, 2, 31, 32, 33, 255, 256, 257, 1000, 65536, 65537, 65793];

fn sum_ref(x: &[f32]) -> (f64, f64) {
    (x.iter().map(|&v| v as f64).sum(), x.iter().map(|&v| (v as f64).abs()).sum())
}

#[test]
fn reductions() {
    let m = module();
    for &n in &SIZES {
        let x = Rng(n as u64 + 11).vec(n, 0.0, 1.0);
        let (want, scale) = sum_ref(&x);

        // atomic: every thread adds into out[0]
        let mut g = Global::new();
        let dx = buf(&mut g, &x);
        let out = buf(&mut g, &[0.0]);
        launch(m.kernel("sum_atomic"), &mut g, ((n as u32).div_ceil(256), 1), (256, 1), &[Arg::Ptr(dx), Arg::Ptr(out), Arg::I32(n as i32)]);
        let e = (g.read_f32(out, 1)[0] as f64 - want).abs() / scale.max(1e-30);
        assert!(e < 1e-5, "atomic n={n}: {e}");

        // shared tree: launched again on the partials until one is left
        let k = m.kernel("sum_shared");
        let mut g = Global::new();
        let mut src = buf(&mut g, &x);
        let mut len = n;
        loop {
            let blocks = len.div_ceil(256);
            let dst = buf(&mut g, &vec![f32::NAN; blocks]);
            launch(k, &mut g, (blocks as u32, 1), (256, 1), &[Arg::Ptr(src), Arg::Ptr(dst), Arg::I32(len as i32)]);
            src = dst;
            len = blocks;
            if blocks == 1 {
                break;
            }
        }
        let e = (g.read_f32(src, 1)[0] as f64 - want).abs() / scale.max(1e-30);
        assert!(e < 1e-6, "shared n={n}: {e}");

        // shuffle: 224 blocks of 256 (8 per SM on 28 SMs), then 1 block of 1024
        for first in [224u32, 1] {
            let k = m.kernel("sum_shuffle");
            let mut g = Global::new();
            let dx = buf(&mut g, &x);
            let part = buf(&mut g, &vec![f32::NAN; first as usize]);
            let out = buf(&mut g, &[f32::NAN]);
            launch(k, &mut g, (first, 1), (256, 1), &[Arg::Ptr(dx), Arg::Ptr(part), Arg::I32(n as i32)]);
            launch(k, &mut g, (1, 1), (1024, 1), &[Arg::Ptr(part), Arg::Ptr(out), Arg::I32(first as i32)]);
            let e = (g.read_f32(out, 1)[0] as f64 - want).abs() / scale.max(1e-30);
            assert!(e < 1e-6, "shuffle n={n} blocks={first}: {e}");
        }
    }
}

fn softmax_input(rows: usize, cols: usize) -> Vec<f32> {
    // uniform in [-10, 10], some rows shifted by +-1000, some with every third value -inf
    let mut r = Rng((rows * 131 + cols) as u64);
    let mut x = r.vec(rows * cols, -10.0, 10.0);
    for row in 0..rows {
        let v = &mut x[row * cols..(row + 1) * cols];
        match row % 4 {
            1 => v.iter_mut().for_each(|a| *a += 1000.0),
            2 => v.iter_mut().for_each(|a| *a -= 1000.0),
            3 => v.iter_mut().step_by(3).skip(1).for_each(|a| *a = f32::NEG_INFINITY),
            _ => {}
        }
    }
    x
}

fn softmax_ref(x: &[f32], cols: usize) -> Vec<f64> {
    x.chunks(cols)
        .flat_map(|r| {
            let m = r.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
            let s: f64 = r.iter().map(|&v| (v as f64 - m).exp()).sum();
            r.iter().map(move |&v| (v as f64 - m).exp() / s).collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn softmax_forward_and_backward() {
    let m = module();
    for (rows, cols) in [(1, 1), (3, 31), (5, 33), (2, 256), (7, 257), (2, 1000), (257, 3), (1, 4097)] {
        let x = softmax_input(rows, cols);
        let want = softmax_ref(&x, cols);
        for name in ["softmax_naive", "softmax_block", "softmax_online"] {
            let k = m.kernel(name);
            let mut g = Global::new();
            let dx = buf(&mut g, &x);
            let dy = buf(&mut g, &vec![f32::NAN; x.len()]);
            if name == "softmax_naive" {
                launch(k, &mut g, ((rows as u32).div_ceil(256), 1), (256, 1), &[Arg::Ptr(dx), Arg::Ptr(dy), Arg::I32(rows as i32), Arg::I32(cols as i32)]);
            } else {
                launch(k, &mut g, (rows as u32, 1), (256, 1), &[Arg::Ptr(dx), Arg::Ptr(dy), Arg::I32(cols as i32)]);
            }
            let y = g.read_f32(dy, x.len());
            for i in 0..x.len() {
                let err = if want[i] == 0.0 { y[i] as f64 } else { (y[i] as f64 - want[i]).abs() / want[i] };
                assert!(err < 1e-4, "{name} {rows}x{cols} at {i}: {} vs {}", y[i], want[i]);
            }
        }
        // backward: dx += y * (dy - sum(dy * y)), with y from the reference
        let y: Vec<f32> = want.iter().map(|&v| v as f32).collect();
        let mut r = Rng(5);
        let dyv = r.vec(x.len(), -1.0, 1.0);
        let dx0 = r.vec(x.len(), -1.0, 1.0);
        let mut g = Global::new();
        let (yd, dyd, dxd) = (buf(&mut g, &y), buf(&mut g, &dyv), buf(&mut g, &dx0));
        launch(m.kernel("softmax_backward"), &mut g, (rows as u32, 1), (256, 1), &[Arg::Ptr(yd), Arg::Ptr(dyd), Arg::Ptr(dxd), Arg::I32(cols as i32)]);
        let dx = g.read_f32(dxd, x.len());
        for row in 0..rows {
            let s = row * cols..(row + 1) * cols;
            let dot: f64 = s.clone().map(|i| dyv[i] as f64 * y[i] as f64).sum();
            let size: f64 = s.clone().map(|i| (dyv[i] as f64 * y[i] as f64).abs()).sum();
            for i in s {
                let want = dx0[i] as f64 + y[i] as f64 * (dyv[i] as f64 - dot);
                let scale = dx0[i].abs() as f64 + y[i] as f64 * (dyv[i].abs() as f64 + size);
                assert!((dx[i] as f64 - want).abs() <= 1e-6 * scale.max(1e-30), "backward {rows}x{cols} at {i}");
            }
        }
    }
}

/// C = A @ B with every value checked, C filled with NaN first, and 128 rows
/// past the end of C checked to be untouched.
fn check_matmul(name: &str, mm: usize, nn: usize, kk: usize) {
    let m = module();
    let k = m.kernel(name);
    let mut r = Rng((mm * 7 + nn * 3 + kk) as u64);
    let (a, b) = (r.vec(mm * kk, -1.0, 1.0), r.vec(kk * nn, -1.0, 1.0));
    let mut g = Global::new();
    let (da, db) = (buf(&mut g, &a), buf(&mut g, &b));
    let dc = buf(&mut g, &vec![f32::NAN; (mm + 128) * nn]);
    let args = [Arg::Ptr(da), Arg::Ptr(db), Arg::Ptr(dc), Arg::I32(mm as i32), Arg::I32(nn as i32), Arg::I32(kk as i32)];
    let full = k.name.as_str();
    let (grid, block) = match full {
        n if n.contains("matmul_rows") => (((mm as u32).div_ceil(32), (nn as u32).div_ceil(32)), (32, 32)),
        n if n.contains("matmul_cols") || n.contains("matmul_naiveEPKf") => (((nn as u32).div_ceil(32), (mm as u32).div_ceil(32)), (32, 32)),
        n if n.contains("ILi16") => (((nn as u32).div_ceil(16), (mm as u32).div_ceil(16)), (16, 16)),
        n if n.contains("ILi32") || n.contains("blocked_k12matmul_tiled") => (((nn as u32).div_ceil(32), (mm as u32).div_ceil(32)), (32, 32)),
        n if n.contains("1d") => (((nn as u32).div_ceil(64), (mm as u32).div_ceil(64)), (512, 1)),
        n if n.contains("2d") => (((nn as u32).div_ceil(128), (mm as u32).div_ceil(128)), (256, 1)),
        n => panic!("{n}"),
    };
    launch(k, &mut g, grid, block, &args);
    let c = g.read_f32(dc, (mm + 128) * nn);
    for i in 0..mm {
        for j in 0..nn {
            let want: f64 = (0..kk).map(|t| a[i * kk + t] as f64 * b[t * nn + j] as f64).sum();
            let scale: f64 = (0..kk).map(|t| (a[i * kk + t] as f64 * b[t * nn + j] as f64).abs()).sum();
            let e = (c[i * nn + j] as f64 - want).abs() / scale.max(1e-30);
            assert!(e < 3e-7, "{name} {mm}x{nn}x{kk} C[{i}][{j}] = {} want {want}", c[i * nn + j]);
        }
    }
    assert!(c[mm * nn..].iter().all(|v| v.is_nan()), "{name} wrote past the end of C");
}

const SHAPES: [(usize, usize, usize); 8] =
    [(1, 1, 1), (1, 7, 3), (5, 1, 9), (33, 17, 1), (64, 64, 64), (100, 130, 37), (129, 65, 70), (200, 257, 33)];

#[test]
fn matmul_naive_and_tiled() {
    for name in ["matmul_rows", "matmul_cols", "matmul_tiled_k12matmul_naive", "matmul_tiledILi16", "matmul_tiledILi32"] {
        for (mm, nn, kk) in SHAPES {
            check_matmul(name, mm, nn, kk);
        }
    }
}

#[test]
fn matmul_blocked() {
    for name in ["blocked_k12matmul_tiled", "matmul_1dILi64", "matmul_1d_freeILi64", "matmul_2dILi128"] {
        for (mm, nn, kk) in SHAPES {
            check_matmul(name, mm, nn, kk);
        }
    }
}
