//! The phase 2 kernels (cross entropy, optimizers, linear layer matmuls with
//! split K, column sums) through the functional model, against CPU versions
//! in double precision.

use pascalsim::func::{run, Arg, Dim3, Global, Params};
use pascalsim::ptx::{parse, Module};
use std::sync::OnceLock;

fn module() -> &'static Module {
    static M: OnceLock<Module> = OnceLock::new();
    M.get_or_init(|| parse(include_str!("../ptx/clang/kernels.ptx")))
}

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

fn buf(g: &mut Global, v: &[f32]) -> u64 {
    let a = g.alloc(4 * v.len().max(1));
    g.write_f32(a, v);
    a
}

fn ibuf(g: &mut Global, v: &[i32]) -> u64 {
    let a = g.alloc(4 * v.len().max(1));
    for (i, x) in v.iter().enumerate() {
        let o = a as usize + 4 * i;
        g.mem[o..o + 4].copy_from_slice(&x.to_le_bytes());
    }
    a
}

fn launch(name: &str, g: &mut Global, grid: (u32, u32, u32), block: (u32, u32), args: &[Arg]) {
    let k = module().kernel(name);
    let p = Params::pack(k, args);
    run(k, Dim3::new(grid.0, grid.1, grid.2), Dim3::new(block.0, block.1, 1), &p, g);
}

#[test]
fn cross_entropy_forward_mean_backward() {
    for (rows, cols) in [(1, 1), (5, 10), (64, 10), (33, 31), (9, 257), (3, 1500)] {
        let mut r = Rng((rows * 31 + cols) as u64);
        let mut x = r.vec(rows * cols, -10.0, 10.0);
        for row in (1..rows).step_by(3) {
            x[row * cols..(row + 1) * cols].iter_mut().for_each(|v| *v += 1000.0);
        }
        let labels: Vec<i32> = (0..rows).map(|i| ((i * 7) % cols) as i32).collect();
        // reference: loss per row, mean, and the gradient with dloss = 1
        let mut want_rows = vec![0f64; rows];
        let mut want_dx = vec![0f64; rows * cols];
        for i in 0..rows {
            let xr = &x[i * cols..(i + 1) * cols];
            let m = xr.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
            let d: f64 = xr.iter().map(|&v| (v as f64 - m).exp()).sum();
            want_rows[i] = d.ln() + m - xr[labels[i] as usize] as f64;
            for j in 0..cols {
                let p = (xr[j] as f64 - m).exp() / d;
                want_dx[i * cols + j] = (p - if j as i32 == labels[i] { 1.0 } else { 0.0 }) / rows as f64;
            }
        }
        let mean = want_rows.iter().sum::<f64>() / rows as f64;
        for (name, grid, block) in [
            ("ce_forward_thread", (rows as u32).div_ceil(256), 256),
            ("ce_forward_warp", (rows as u32).div_ceil(8), 256),
            ("ce_forward_block", rows as u32, 256),
        ] {
            let mut g = Global::new();
            let (xd, ld) = (buf(&mut g, &x), ibuf(&mut g, &labels));
            let (row_loss, stats, loss) = (g.alloc(4 * rows), g.alloc(8 * rows), g.alloc(4));
            let mut args = vec![Arg::Ptr(xd), Arg::Ptr(ld), Arg::Ptr(row_loss), Arg::Ptr(stats)];
            if name != "ce_forward_block" {
                args.push(Arg::I32(rows as i32));
            }
            args.push(Arg::I32(cols as i32));
            launch(name, &mut g, (grid, 1, 1), (block, 1), &args);
            launch("mean_rows", &mut g, (1, 1, 1), (1024, 1), &[Arg::Ptr(row_loss), Arg::Ptr(loss), Arg::I32(rows as i32)]);
            let got = g.read_f32(row_loss, rows);
            for i in 0..rows {
                assert!((got[i] as f64 - want_rows[i]).abs() <= 1e-5 * (1.0 + want_rows[i].abs() + 1000.0), "{name} {rows}x{cols} row {i}");
            }
            let l = g.read_f32(loss, 1)[0] as f64;
            assert!((l - mean).abs() <= 1e-5 * (1.0 + mean.abs() + 1000.0), "{name} mean {l} vs {mean}");

            // backward from these stats, dloss = 1, into dx that starts at 0.5
            let dloss = buf(&mut g, &[1.0]);
            let dx = buf(&mut g, &vec![0.5; rows * cols]);
            let n = (rows * cols) as u32;
            launch("ce_backward", &mut g, (n.div_ceil(256), 1, 1), (256, 1),
                   &[Arg::Ptr(xd), Arg::Ptr(ld), Arg::Ptr(stats), Arg::Ptr(dloss), Arg::Ptr(dx), Arg::I32(rows as i32), Arg::I32(cols as i32)]);
            let got = g.read_f32(dx, rows * cols);
            for i in 0..rows * cols {
                assert!((got[i] as f64 - 0.5 - want_dx[i]).abs() < 1e-6, "{name} backward {rows}x{cols} at {i}");
            }
        }
    }
}

#[test]
fn sgd_and_adamw() {
    for n in [1usize, 255, 1000, 70_001] {
        let mut r = Rng(n as u64 + 3);
        let (w, grad, vel) = (r.vec(n, -1.0, 1.0), r.vec(n, -1.0, 1.0), r.vec(n, -1.0, 1.0));
        let (lr, mom, wd) = (0.1f32, 0.9f32, 0.01f32);
        let blocks = (n as u32).div_ceil(256).min(224);
        let mut g = Global::new();
        let (wd_, gd, vd) = (buf(&mut g, &w), buf(&mut g, &grad), buf(&mut g, &vel));
        launch("sgd_step", &mut g, (blocks, 1, 1), (256, 1),
               &[Arg::Ptr(wd_), Arg::Ptr(gd), Arg::Ptr(vd), Arg::F32(lr), Arg::F32(mom), Arg::F32(wd), Arg::U64(n as u64)]);
        let (w2, v2) = (g.read_f32(wd_, n), g.read_f32(vd, n));
        for i in 0..n {
            let gi = grad[i] as f64 + wd as f64 * w[i] as f64;
            let vi = mom as f64 * vel[i] as f64 + gi;
            assert!((v2[i] as f64 - vi).abs() < 1e-6 * (1.0 + vi.abs()), "sgd vel {n} {i}");
            assert!((w2[i] as f64 - (w[i] as f64 - lr as f64 * vi)).abs() < 1e-6, "sgd w {n} {i}");
        }

        // AdamW at step 3 with the constants the host works out in double
        let (b1, b2, eps, wdecay, step) = (0.9f64, 0.999f64, 1e-8f64, 0.01f64, 3);
        let k = [lr as f64, b1, 1.0 - b1, b2, 1.0 - b2, eps, 1.0 - lr as f64 * wdecay, 1.0 / (1.0 - b1.powi(step)), 1.0 / (1.0 - b2.powi(step))];
        let bytes: Vec<u8> = k.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        let bytes: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let (m0, v0) = (r.vec(n, -0.1, 0.1), r.vec(n, 0.0, 0.01));
        let mut g = Global::new();
        let (wd_, gd, md, vd) = (buf(&mut g, &w), buf(&mut g, &grad), buf(&mut g, &m0), buf(&mut g, &v0));
        launch("adamw_step", &mut g, (blocks, 1, 1), (256, 1), &[Arg::Ptr(wd_), Arg::Ptr(gd), Arg::Ptr(md), Arg::Ptr(vd), Arg::Bytes(bytes), Arg::U64(n as u64)]);
        let w2 = g.read_f32(wd_, n);
        for i in 0..n {
            let gi = grad[i] as f64;
            let mi = b1 * m0[i] as f64 + (1.0 - b1) * gi;
            let vi = b2 * v0[i] as f64 + (1.0 - b2) * gi * gi;
            let want = w[i] as f64 * k[6] - k[0] * (mi * k[7]) / ((vi * k[8]).sqrt() + eps);
            assert!((w2[i] as f64 - want).abs() < 2e-6 * (1.0 + want.abs()), "adamw {n} {i}: {} vs {want}", w2[i]);
        }
    }
}

/// C (M, N) = op(A) @ op(B) (+ bias) (+ C), with K split into `splits`
/// parts added by add_parts, as linear.cu's run() does.
fn check_linear(big: bool, ta: bool, tb: bool, mm: usize, nn: usize, kk: usize, splits: usize, bias: bool, acc: bool) {
    let (bm, bn) = if big { (128u32, 128u32) } else { (64, 64) };
    let mut r = Rng((mm * 3 + nn * 5 + kk * 7 + splits) as u64);
    let a = r.vec(mm * kk, -1.0, 1.0);
    let b = r.vec(kk * nn, -1.0, 1.0);
    let bv = r.vec(nn, -1.0, 1.0);
    let c0 = r.vec(mm * nn, -1.0, 1.0);
    let at = |i: usize, t: usize| if ta { a[t * mm + i] } else { a[i * kk + t] };
    let bt = |t: usize, j: usize| if tb { b[j * kk + t] } else { b[t * nn + j] };
    let mut g = Global::new();
    let (ad, bd, biasd) = (buf(&mut g, &a), buf(&mut g, &b), buf(&mut g, &bv));
    let cd = buf(&mut g, &[c0.clone(), vec![f32::NAN; 1024]].concat());
    let tile = if big { "4TileILi128ELi128ELi8ELi8EE" } else { "4TileILi64ELi64ELi4ELi4EE" };
    let name = format!("linear_k9matmul_2dINS_{tile}ELb{}ELb{}E", ta as u8, tb as u8);
    let grid = |_z: u32| (nn as u32).div_ceil(bn);
    let chunk = if splits == 1 { kk } else { kk.div_ceil(splits).div_ceil(8) * 8 };
    let parts_n = kk.div_ceil(chunk.max(1)).max(1);
    let biasp = if bias { Arg::Ptr(biasd) } else { Arg::Ptr(0) };
    if splits == 1 {
        launch(&name, &mut g, (grid(0), (mm as u32).div_ceil(bm), 1), (256, 1),
               &[Arg::Ptr(ad), Arg::Ptr(bd), Arg::Ptr(cd), biasp, Arg::Bool(acc), Arg::I32(mm as i32), Arg::I32(nn as i32), Arg::I32(kk as i32), Arg::I32(chunk as i32)]);
    } else {
        let parts = g.alloc(4 * mm * nn * parts_n);
        launch(&name, &mut g, (grid(0), (mm as u32).div_ceil(bm), parts_n as u32), (256, 1),
               &[Arg::Ptr(ad), Arg::Ptr(bd), Arg::Ptr(parts), Arg::Ptr(0), Arg::Bool(false), Arg::I32(mm as i32), Arg::I32(nn as i32), Arg::I32(kk as i32), Arg::I32(chunk as i32)]);
        let mn = (mm * nn) as u32;
        launch("add_parts", &mut g, (mn.div_ceil(256), 1, 1), (256, 1),
               &[Arg::Ptr(parts), Arg::I32(parts_n as i32), Arg::Ptr(cd), biasp, Arg::Bool(acc), Arg::I32(mm as i32), Arg::I32(nn as i32)]);
    }
    let c = g.read_f32(cd, mm * nn + 1024);
    for i in 0..mm {
        for j in 0..nn {
            let dot: f64 = (0..kk).map(|t| at(i, t) as f64 * bt(t, j) as f64).sum();
            let scale: f64 = (0..kk).map(|t| (at(i, t) as f64 * bt(t, j) as f64).abs()).sum::<f64>() + 2.0;
            let want = dot + if bias { bv[j] as f64 } else { 0.0 } + if acc { c0[i * nn + j] as f64 } else { 0.0 };
            let got = c[i * nn + j] as f64;
            assert!((got - want).abs() <= 3e-7 * scale, "{name} {mm}x{nn}x{kk} split {splits} C[{i}][{j}] = {got} want {want}");
        }
    }
    assert!(c[mm * nn..].iter().all(|v| v.is_nan()), "{name} wrote past the end of C");
}

#[test]
fn linear_matmuls() {
    for big in [true, false] {
        for (ta, tb) in [(false, false), (false, true), (true, false)] {
            for (mm, nn, kk) in [(1, 1, 1), (64, 10, 33), (130, 70, 9), (5, 129, 64)] {
                check_linear(big, ta, tb, mm, nn, kk, 1, true, false);
                check_linear(big, ta, tb, mm, nn, kk, 1, false, true);
            }
        }
    }
    // split K: small tiles, as the AUTO and SPLIT plans use
    for (mm, nn, kk, s) in [(64, 64, 64, 2), (70, 33, 100, 4), (64, 128, 784, 16), (3, 5, 40, 3)] {
        check_linear(false, false, false, mm, nn, kk, s, true, true);
    }
}

#[test]
fn column_sums() {
    for (rows, cols) in [(1, 1), (64, 128), (100, 33), (7, 1000)] {
        let mut r = Rng((rows + cols) as u64);
        let dy = r.vec(rows * cols, -1.0, 1.0);
        let db0 = r.vec(cols, -1.0, 1.0);
        let mut g = Global::new();
        let (dyd, dbd) = (buf(&mut g, &dy), buf(&mut g, &db0));
        launch("column_sum", &mut g, ((cols as u32).div_ceil(32), 1, 1), (32, 8), &[Arg::Ptr(dyd), Arg::Ptr(dbd), Arg::I32(rows as i32), Arg::I32(cols as i32)]);
        let db = g.read_f32(dbd, cols);
        for c in 0..cols {
            let want = db0[c] as f64 + (0..rows).map(|r| dy[r * cols + c] as f64).sum::<f64>();
            assert!((db[c] as f64 - want).abs() < 1e-5, "column_sum {rows}x{cols} col {c}");
        }
    }
}
