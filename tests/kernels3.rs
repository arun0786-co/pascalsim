//! The phase 3 kernels (transpose, layer norm, rms norm, prefix sum, silu)
//! through the functional model, against CPU versions in double precision.

use pascalsim::func::{run, Arg, Dim3, Global, Params};
use pascalsim::ptx::{parse, Module};
use std::sync::OnceLock;

fn module() -> &'static Module {
    static M: OnceLock<Module> = OnceLock::new();
    M.get_or_init(|| parse(include_str!("../ptx/clang/kernels3.ptx")))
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

fn launch(name: &str, g: &mut Global, grid: (u32, u32), block: (u32, u32), args: &[Arg]) {
    let k = module().kernel(name);
    let p = Params::pack(k, args);
    run(k, Dim3::new(grid.0, grid.1, 1), Dim3::new(block.0, block.1, 1), &p, g);
}

/// largest |got - want| / (1 + |want|)
fn worst(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(&a, &b)| (a as f64 - b).abs() / (1.0 + b.abs())).fold(0.0, f64::max)
}

#[test]
fn transpose_all_three_exact() {
    for (rr, cc) in [(1, 1), (31, 33), (64, 8), (100, 1), (33, 97)] {
        let x = Rng((rr * 100 + cc) as u64).vec(rr * cc, -1.0, 1.0);
        for name in ["transpose_naive", "transpose_tiledILi0", "transpose_tiledILi1"] {
            let mut g = Global::new();
            let (xi, y) = (buf(&mut g, &x), buf(&mut g, &vec![f32::NAN; rr * cc + 64]));
            launch(name, &mut g, ((cc as u32).div_ceil(32), (rr as u32).div_ceil(32)), (32, 8), &[Arg::Ptr(xi), Arg::Ptr(y), Arg::I32(rr as i32), Arg::I32(cc as i32)]);
            let out = g.read_f32(y, rr * cc + 64);
            for r in 0..rr {
                for c in 0..cc {
                    assert_eq!(out[c * rr + r].to_bits(), x[r * cc + c].to_bits(), "{name} {rr}x{cc}");
                }
            }
            assert!(out[rr * cc..].iter().all(|v| v.is_nan()), "{name} wrote past the end");
        }
    }
}

/// layer norm (ln) or rms norm, forward, dx and the parameter gradients, for
/// a warp per row (C <= 1024) and a block per row
fn norm(ln: bool) {
    for (rr, cc) in [(9, 100), (3, 1500), (70, 33)] {
        let mut r = Rng((rr * 7 + cc) as u64 + ln as u64);
        let mut x = r.vec(rr * cc, -2.0, 2.0);
        x[..cc].iter_mut().for_each(|v| *v += 1000.0);
        let gamma = r.vec(cc, 0.5, 1.5);
        let beta = r.vec(cc, -1.0, 1.0);
        let dy = r.vec(rr * cc, -1.0, 1.0);
        let dx0 = r.vec(rr * cc, -1.0, 1.0);
        let (dg0, db0) = (r.vec(cc, -1.0, 1.0), r.vec(cc, -1.0, 1.0));
        let mut g = Global::new();
        let (xi, gi, bi, dyi) = (buf(&mut g, &x), buf(&mut g, &gamma), buf(&mut g, &beta), buf(&mut g, &dy));
        let (y, mean, rstd) = (g.alloc(4 * rr * cc), g.alloc(4 * rr), g.alloc(4 * rr));
        let (dx, dgi, dbi) = (buf(&mut g, &dx0), buf(&mut g, &dg0), buf(&mut g, &db0));
        let group = if cc <= 1024 { 32 } else { 256 };
        let grid = if group == 32 { ((rr as u32).div_ceil(8), 1) } else { (rr as u32, 1) };
        let (ri, ci) = (Arg::I32(rr as i32), Arg::I32(cc as i32));
        let pre = if ln { "ln" } else { "rms" };
        let mut fa = vec![Arg::Ptr(xi), Arg::Ptr(gi)];
        if ln {
            fa.push(Arg::Ptr(bi));
        }
        fa.push(Arg::Ptr(y));
        if ln {
            fa.push(Arg::Ptr(mean));
        }
        fa.extend([Arg::Ptr(rstd), ri.clone(), ci.clone(), Arg::F32(1e-5)]);
        launch(&format!("{pre}_forwardILi{group}E"), &mut g, grid, (256, 1), &fa);
        let mut da = vec![Arg::Ptr(xi), Arg::Ptr(gi), Arg::Ptr(dyi)];
        if ln {
            da.push(Arg::Ptr(mean));
        }
        da.extend([Arg::Ptr(rstd), Arg::Ptr(dx), ri.clone(), ci.clone()]);
        launch(&format!("{pre}_backward_dxILi{group}E"), &mut g, grid, (256, 1), &da);
        // parameter gradients in 2 parts of rows, as the host code would split a tall matrix
        let rows_per_part = rr.div_ceil(2);
        let count = rr.div_ceil(rows_per_part);
        let per = if ln { 2 } else { 1 };
        let parts = g.alloc(4 * count * per * cc);
        let mut pa = vec![Arg::Ptr(xi), Arg::Ptr(dyi)];
        if ln {
            pa.push(Arg::Ptr(mean));
        }
        pa.extend([Arg::Ptr(rstd), Arg::Ptr(parts), ri, ci.clone(), Arg::I32(rows_per_part as i32)]);
        let (n1, n2) = if ln { ("ln_param_parts", "ln_param_add") } else { ("rms_gamma_parts", "rms_gamma_add") };
        launch(n1, &mut g, ((cc as u32).div_ceil(32), count as u32), (32, 8), &pa);
        let mut aa = vec![Arg::Ptr(parts), Arg::I32(count as i32), Arg::Ptr(dgi)];
        if ln {
            aa.push(Arg::Ptr(dbi));
        }
        aa.push(ci);
        launch(n2, &mut g, ((cc as u32).div_ceil(256), 1), (256, 1), &aa);

        // reference in double
        let (mut wy, mut wdx) = (vec![0f64; rr * cc], vec![0f64; rr * cc]);
        let (mut wdg, mut wdb) = (vec![0f64; cc], vec![0f64; cc]);
        for i in 0..rr {
            let xr: Vec<f64> = x[i * cc..(i + 1) * cc].iter().map(|&v| v as f64).collect();
            let m = if ln { xr.iter().sum::<f64>() / cc as f64 } else { 0.0 };
            let var = xr.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / cc as f64;
            let rs = 1.0 / (var + 1e-5).sqrt();
            let xh: Vec<f64> = xr.iter().map(|v| (v - m) * rs).collect();
            let gg: Vec<f64> = (0..cc).map(|j| dy[i * cc + j] as f64 * gamma[j] as f64).collect();
            let mg = if ln { gg.iter().sum::<f64>() / cc as f64 } else { 0.0 };
            let mgx = (0..cc).map(|j| gg[j] * xh[j]).sum::<f64>() / cc as f64;
            for j in 0..cc {
                wy[i * cc + j] = gamma[j] as f64 * xh[j] + if ln { beta[j] as f64 } else { 0.0 };
                wdx[i * cc + j] = dx0[i * cc + j] as f64 + rs * (gg[j] - mg - xh[j] * mgx);
                wdg[j] += dy[i * cc + j] as f64 * xh[j];
                wdb[j] += dy[i * cc + j] as f64;
            }
        }
        for j in 0..cc {
            wdg[j] += dg0[j] as f64;
            wdb[j] += db0[j] as f64;
        }
        let tag = format!("{pre} {rr}x{cc}");
        if ln {
            assert!(worst(&g.read_f32(y, rr * cc), &wy) < 1e-5, "{tag} y");
            assert!(worst(&g.read_f32(dbi, cc), &wdb) < 1e-5, "{tag} dbeta");
        } else {
            assert!(worst(&g.read_f32(y, rr * cc), &wy) < 1e-5, "{tag} y");
        }
        assert!(worst(&g.read_f32(dx, rr * cc), &wdx) < 1e-4, "{tag} dx");
        assert!(worst(&g.read_f32(dgi, cc), &wdg) < 1e-4, "{tag} dgamma");
    }
}

#[test]
fn layer_norm() {
    norm(true);
}

#[test]
fn rms_norm() {
    norm(false);
}

/// prefix sums of whole numbers are exact in float, so the GPU must match bit for bit
#[test]
fn cumsum_rows_and_tiles_forward_and_backward() {
    for (rr, cc) in [(1, 1), (3, 3000), (2, 1024), (5, 100)] {
        let mut r = Rng((rr * 13 + cc) as u64);
        let x: Vec<f32> = r.vec(rr * cc, -3.5, 3.5).iter().map(|v| v.round()).collect();
        let dx0: Vec<f32> = r.vec(rr * cc, -3.5, 3.5).iter().map(|v| v.round()).collect();
        let mut fwd = vec![0f32; rr * cc];
        let mut bwd = dx0.clone();
        for i in 0..rr {
            let row = &x[i * cc..(i + 1) * cc];
            let (mut s, mut t) = (0f32, 0f32);
            for j in 0..cc {
                s += row[j];
                fwd[i * cc + j] = s;
                t += row[cc - 1 - j];
                bwd[i * cc + cc - 1 - j] += t;
            }
        }
        for rev in [false, true] {
            let b = if rev { "1" } else { "0" };
            let want = if rev { &bwd } else { &fwd };
            for tiles in [false, true] {
                let mut g = Global::new();
                let xi = buf(&mut g, &x);
                let sevens = vec![7.0; rr * cc];
                let out = buf(&mut g, if rev { &dx0 } else { &sevens });
                let ci = Arg::I32(cc as i32);
                if tiles {
                    let nt = cc.div_ceil(1024);
                    let sums = g.alloc(8 * rr * nt);
                    let scanned = sums + 4 * (rr * nt) as u64;
                    let ti = Arg::I32(nt as i32);
                    launch(&format!("tile_sumsILb{b}E"), &mut g, (rr as u32, nt as u32), (256, 1), &[Arg::Ptr(xi), Arg::Ptr(sums), ci.clone(), ti.clone()]);
                    launch("scan_rowsILb0ELb0E", &mut g, (rr as u32, 1), (256, 1), &[Arg::Ptr(sums), Arg::Ptr(scanned), ti.clone()]);
                    launch(&format!("scan_tilesILb{b}ELb{b}E"), &mut g, (rr as u32, nt as u32), (256, 1), &[Arg::Ptr(xi), Arg::Ptr(out), Arg::Ptr(sums), Arg::Ptr(scanned), ci, ti]);
                } else {
                    launch(&format!("scan_rowsILb{b}ELb{b}E"), &mut g, (rr as u32, 1), (256, 1), &[Arg::Ptr(xi), Arg::Ptr(out), ci]);
                }
                let got = g.read_f32(out, rr * cc);
                assert!(got.iter().zip(want).all(|(a, b)| a == b), "{rr}x{cc} reverse={rev} tiles={tiles}");
            }
        }
    }
}

#[test]
fn silu_forward_and_backward() {
    let n = 5000;
    let mut r = Rng(99);
    let mut x = r.vec(n, -6.0, 6.0);
    x[..4].copy_from_slice(&[0.0, -100.0, 100.0, 1e-30]);
    let (dy, dx0) = (r.vec(n, -1.0, 1.0), r.vec(n, -1.0, 1.0));
    let mut g = Global::new();
    let (xi, y, dyi, dx) = (buf(&mut g, &x), g.alloc(4 * n), buf(&mut g, &dy), buf(&mut g, &dx0));
    let blocks = (n as u32).div_ceil(256);
    launch("forward_kernelINS_4Silu", &mut g, (blocks, 1), (256, 1), &[Arg::Ptr(xi), Arg::Ptr(y), Arg::I32(n as i32)]);
    launch("backward_kernelINS_4Silu", &mut g, (blocks, 1), (256, 1), &[Arg::Ptr(xi), Arg::Ptr(dyi), Arg::Ptr(dx), Arg::I32(n as i32)]);
    let s = |v: f64| 1.0 / (1.0 + (-v).exp());
    let wy: Vec<f64> = x.iter().map(|&v| v as f64 * s(v as f64)).collect();
    let wdx: Vec<f64> = (0..n).map(|i| {
        let v = x[i] as f64;
        dx0[i] as f64 + dy[i] as f64 * (s(v) + v * s(v) * (1.0 - s(v)))
    }).collect();
    assert!(worst(&g.read_f32(y, n), &wy) < 1e-6);
    assert!(worst(&g.read_f32(dx, n), &wdx) < 1e-6);
}
