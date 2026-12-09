//! The measured rows of truth/rows.csv as launch sequences, replaying what
//! macrograd-cuda's host code does for each (same grid, block and sizes).
//!
//! The README times are the mean of 100 back-to-back launches after a
//! warmup. Here each row's launch sequence runs once to warm L2, then again
//! for timing. A row's time is the sum over its launches of the kernel's
//! cycles plus the fixed launch gap (Config::launch_us).

use crate::config::Config;
use crate::func::{Arg, Dim3, Global, Params};
use crate::mem::MemSys;
use crate::ptx::{Kernel, Module};
use crate::timing::{simulate, Launch, Stats};

pub struct Row {
    pub id: String,
    pub run: Box<dyn Fn(&Module) -> Vec<Step>>,
}

/// One launch of a row's sequence, with its buffers already set up in
/// `global` by the row (shared by all steps of the row).
pub struct Step {
    pub kernel: String,
    pub grid: Dim3,
    pub block: Dim3,
    pub args: Vec<Arg>,
}

pub struct Prepared {
    pub global: Global,
    pub steps: Vec<Step>,
}

/// Registers per thread: ptxas's count for the measured (nvcc) build where
/// the README gives it, otherwise ptxas's count for this PTX
/// (ptx/clang/registers.csv and registers3.csv, from CUDA 12.4 ptxas -v), and only for a kernel
/// in neither, the estimate from regs.rs.
pub fn regs_for(k: &Kernel) -> u32 {
    readme_regs(&k.name).or_else(|| ptxas_regs(&k.name)).unwrap_or_else(|| crate::regs::corrected(k))
}

fn ptxas_regs(name: &str) -> Option<u32> {
    [include_str!("../ptx/clang/registers.csv"), include_str!("../ptx/clang/registers3.csv")]
        .iter()
        .flat_map(|t| t.lines().skip(1))
        .find_map(|l| {
            let mut f = l.split(',');
            (f.next()? == name).then(|| f.next()?.parse().ok()).flatten()
        })
}

fn readme_regs(name: &str) -> Option<u32> {
    Some(if name.contains("matmul_rows") || name.contains("matmul_cols") || name.contains("matmul_naiveEPKf") {
        32
    } else if name.contains("matmul_tiledILi16") {
        27
    } else if name.contains("matmul_tiled") {
        28
    } else if name.contains("matmul_1d_free") {
        68
    } else if name.contains("matmul_1d") {
        64
    } else if name.contains("blocked_k9matmul_2d") {
        120
    } else {
        return None;
    })
}

/// PASCALSIM_FULL=1 turns sampling off (to measure its error).
pub fn cfg_sample() -> bool {
    std::env::var("PASCALSIM_FULL").is_err()
}

pub struct Result {
    pub ms: f64,
    pub stats: Vec<Stats>,
}

pub fn time_row(cfg: &Config, m: &Module, p: &mut Prepared) -> Result {
    let mut mem = MemSys::new(cfg);
    let mut ms = 0.0;
    let mut stats = Vec::new();
    for pass in 0..2 {
        for s in &p.steps {
            let k: &Kernel = m.kernel(&s.kernel);
            let l = Launch { kernel: k, grid: s.grid, block: s.block, params: Params::pack(k, &s.args), regs_per_thread: regs_for(k), sample: cfg_sample() };
            let st = simulate(cfg, &l, &mut p.global, &mut mem);
            if pass == 1 {
                ms += cfg.launch_us / 1000.0 + cfg.cycles_to_ms(st.cycles);
                stats.push(st);
            }
        }
    }
    Result { ms, stats }
}

/// xorshift, so the inputs are the same on every run
pub struct Rng(pub u64);
impl Rng {
    pub fn f(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * ((self.0 >> 40) as f32 / (1u64 << 24) as f32)
    }
    pub fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(lo, hi)).collect()
    }
}

fn buf(g: &mut Global, v: &[f32]) -> u64 {
    let a = g.alloc(4 * v.len());
    g.write_f32(a, v);
    a
}

pub const N: usize = (1 << 24) + 7;
const T: u32 = 256;

/// "R x C" shapes as written in the ids: "4096x4096"
fn dims2(shape: &str) -> Option<(usize, usize)> {
    let (a, b) = shape.split_once('x')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

fn d1(x: u32) -> Dim3 {
    Dim3::new(x, 1, 1)
}

fn step(kernel: &str, grid: Dim3, block: Dim3, args: Vec<Arg>) -> Step {
    Step { kernel: kernel.to_string(), grid, block, args }
}

#[derive(Clone, Copy, PartialEq)]
enum Plan {
    Fixed,
    Auto,
}

/// linear.cu run(): a matmul with Big (128 x 128) or Small (64 x 64) tiles and
/// K in `splits` parts, each a whole number of 8-wide steps, the parts added
/// by add_parts.
#[allow(clippy::too_many_arguments)]
fn run_tiles(steps: &mut Vec<Step>, g: &mut Global, big: bool, ta: bool, tb: bool, a: u64, b: u64, c: u64, bias: u64, acc: bool, m: usize, n: usize, k: usize, splits: usize) {
    let (bm, bn) = if big { (128, 128) } else { (64, 64) };
    let k_chunk = k.div_ceil(splits).div_ceil(8) * 8;
    let splits = k.div_ceil(k_chunk);
    let tile = if big { "4TileILi128ELi128ELi8ELi8EE" } else { "4TileILi64ELi64ELi4ELi4EE" };
    let name = format!("linear_k9matmul_2dINS_{tile}ELb{}ELb{}E", ta as u8, tb as u8);
    let grid = Dim3::new((n as u32).div_ceil(bn), (m as u32).div_ceil(bm), splits as u32);
    let dims = [Arg::I32(m as i32), Arg::I32(n as i32), Arg::I32(k as i32), Arg::I32(k_chunk as i32)];
    if splits == 1 {
        let mut args = vec![Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(c), Arg::Ptr(bias), Arg::Bool(acc)];
        args.extend(dims);
        steps.push(step(&name, grid, d1(256), args));
    } else {
        let parts = g.alloc(4 * splits * m * n);
        let mut args = vec![Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(parts), Arg::Ptr(0), Arg::Bool(false)];
        args.extend(dims);
        steps.push(step(&name, grid, d1(256), args));
        let mn = (m * n) as u64;
        steps.push(step("add_parts", d1(mn.div_ceil(256) as u32), d1(256),
            vec![Arg::Ptr(parts), Arg::I32(splits as i32), Arg::Ptr(c), Arg::Ptr(bias), Arg::Bool(acc), Arg::I32(m as i32), Arg::I32(n as i32)]));
    }
}

/// linear.cu matmul(): FIXED always uses Big tiles; AUTO uses Big tiles from
/// 8 blocks per SM up, else Small ones, splitting K when those give fewer
/// than 2 blocks per SM (28 SMs).
#[allow(clippy::too_many_arguments)]
fn matmul_plan(steps: &mut Vec<Step>, g: &mut Global, plan: Plan, ta: bool, tb: bool, a: u64, b: u64, c: u64, bias: u64, acc: bool, m: usize, n: usize, k: usize) {
    let sms = 28usize;
    if plan == Plan::Fixed {
        return run_tiles(steps, g, true, ta, tb, a, b, c, bias, acc, m, n, k, 1);
    }
    let big = m.div_ceil(128) * n.div_ceil(128);
    if big >= 8 * sms {
        return run_tiles(steps, g, true, ta, tb, a, b, c, bias, acc, m, n, k, 1);
    }
    let small = m.div_ceil(64) * n.div_ceil(64);
    let mut splits = 1;
    if small < 2 * sms {
        splits = (2 * sms).div_ceil(small).min((k / 32).max(1));
    }
    run_tiles(steps, g, false, ta, tb, a, b, c, bias, acc, m, n, k, splits)
}

/// Set up the buffers and launches for one row id of truth/rows.csv.
/// Returns None for rows that are not simulated yet.
pub fn prepare(id: &str) -> Option<Prepared> {
    let mut g = Global::new();
    let mut r = Rng(12345);
    let parts: Vec<&str> = id.split('/').collect();
    let (table, kernel, shape) = (parts[0], parts[1], parts[2]);
    let nb = (N as u32).div_ceil(T);
    let steps = match (table, kernel) {
        ("vector_add", _) => {
            let (a, b, c) = (buf(&mut g, &r.vec(N, -1.0, 1.0)), buf(&mut g, &r.vec(N, -1.0, 1.0)), g.alloc(4 * N));
            vec![step("vector_add", d1(nb), d1(T), vec![Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(c), Arg::I32(N as i32)])]
        }
        ("elementwise", "memcpy_d2d") => {
            let n = 1 << 24;
            let (x, y) = (buf(&mut g, &r.vec(n, -1.0, 1.0)), g.alloc(4 * n));
            vec![step("copy_kernel", d1((n as u32).div_ceil(T)), d1(T), vec![Arg::Ptr(x), Arg::Ptr(y), Arg::I32(n as i32)])]
        }
        ("elementwise", k) => {
            let (op, dir) = k.split_once('_').unwrap();
            let name = match op {
                "relu" => "4Relu",
                "tanh" => "4Tanh",
                "sigmoid" => "7Sigmoid",
                "gelu" => "4Gelu",
                "silu" => "4Silu",
                _ => return None,
            };
            let x = buf(&mut g, &r.vec(N, -6.0, 6.0));
            let y = buf(&mut g, &r.vec(N, -1.0, 1.0));
            if dir == "forward" {
                vec![step(&format!("forward_kernelINS_{name}"), d1(nb), d1(T), vec![Arg::Ptr(x), Arg::Ptr(y), Arg::I32(N as i32)])]
            } else {
                let dy = buf(&mut g, &r.vec(N, -1.0, 1.0));
                let dx = buf(&mut g, &r.vec(N, -1.0, 1.0));
                let input = if op == "tanh" || op == "sigmoid" { y } else { x };
                vec![step(&format!("backward_kernelINS_{name}"), d1(nb), d1(T), vec![Arg::Ptr(input), Arg::Ptr(dy), Arg::Ptr(dx), Arg::I32(N as i32)])]
            }
        }
        ("cross_entropy", "thread_per_row") if shape == "64x10" => {
            // the README's MNIST batch: 64 rows of 10 logits, labels 0..9
            let (rows, cols) = (64usize, 10usize);
            let x = buf(&mut g, &r.vec(rows * cols, -10.0, 10.0));
            let labels = g.alloc(4 * rows);
            for i in 0..rows {
                let o = labels as usize + 4 * i;
                g.mem[o..o + 4].copy_from_slice(&((i % cols) as i32).to_le_bytes());
            }
            let (row_loss, stats) = (g.alloc(4 * rows), g.alloc(8 * rows));
            vec![step("ce_forward_thread", d1(1), d1(T), vec![Arg::Ptr(x), Arg::Ptr(labels), Arg::Ptr(row_loss), Arg::Ptr(stats), Arg::I32(rows as i32), Arg::I32(cols as i32)])]
        }
        ("cross_entropy", k) => {
            let (rows, cols) = shape.split_once('x').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()))?;
            let x = buf(&mut g, &r.vec(rows * cols, -10.0, 10.0));
            let labels = g.alloc(4 * rows);
            for i in 0..rows {
                let o = labels as usize + 4 * i;
                g.mem[o..o + 4].copy_from_slice(&(((i * 7) % cols) as i32).to_le_bytes());
            }
            let (row_loss, stats, loss) = (g.alloc(4 * rows), g.alloc(8 * rows), g.alloc(4));
            let (ru, cu) = (rows as u32, cols as i32);
            // each forward is timed together with its mean (cross_entropy.cu forward_*)
            let mean = step("mean_rows", d1(1), d1(1024), vec![Arg::Ptr(row_loss), Arg::Ptr(loss), Arg::I32(rows as i32)]);
            match k {
                "thread_per_row" => vec![step("ce_forward_thread", d1(ru.div_ceil(T)), d1(T), vec![Arg::Ptr(x), Arg::Ptr(labels), Arg::Ptr(row_loss), Arg::Ptr(stats), Arg::I32(rows as i32), Arg::I32(cu)]), mean],
                "warp_per_row" => vec![step("ce_forward_warp", d1(ru.div_ceil(T / 32)), d1(T), vec![Arg::Ptr(x), Arg::Ptr(labels), Arg::Ptr(row_loss), Arg::Ptr(stats), Arg::I32(rows as i32), Arg::I32(cu)]), mean],
                "block_per_row" => vec![step("ce_forward_block", d1(ru), d1(T), vec![Arg::Ptr(x), Arg::Ptr(labels), Arg::Ptr(row_loss), Arg::Ptr(stats), Arg::I32(cu)]), mean],
                "backward" => {
                    // stats as the forward leaves them: m and 1/d per row
                    let st: Vec<f32> = (0..rows).flat_map(|_| [10.0f32, 1.0 / cols as f32]).collect();
                    g.write_f32(stats, &st);
                    let (dloss, dx) = (buf(&mut g, &[1.0]), buf(&mut g, &vec![0.0; rows * cols]));
                    let n = (rows * cols) as u64;
                    vec![step("ce_backward", d1(n.div_ceil(T as u64) as u32), d1(T), vec![Arg::Ptr(x), Arg::Ptr(labels), Arg::Ptr(stats), Arg::Ptr(dloss), Arg::Ptr(dx), Arg::I32(rows as i32), Arg::I32(cu)])]
                }
                _ => return None,
            }
        }
        ("optim", k) => {
            let n: usize = if shape == "2^24" { 1 << 24 } else { shape.parse().ok()? };
            let blocks = (n as u32).div_ceil(T).min(28 * 8); // optim.cu blocks_for
            let (w, gr) = (buf(&mut g, &r.vec(n, -1.0, 1.0)), buf(&mut g, &r.vec(n, -1.0, 1.0)));
            match k {
                "sgd" => {
                    let v = buf(&mut g, &r.vec(n, -1.0, 1.0));
                    vec![step("sgd_step", d1(blocks), d1(T), vec![Arg::Ptr(w), Arg::Ptr(gr), Arg::Ptr(v), Arg::F32(0.05), Arg::F32(0.9), Arg::F32(0.0), Arg::U64(n as u64)])]
                }
                "adamw" => {
                    let (m, v) = (buf(&mut g, &r.vec(n, -0.1, 0.1)), buf(&mut g, &r.vec(n, 0.0, 0.01)));
                    let k = [1e-3f32, 0.9, 0.1, 0.999, 0.001, 1e-8, 0.99999, 10.0, 1000.0];
                    let bytes: &'static [u8] = Box::leak(k.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().into_boxed_slice());
                    vec![step("adamw_step", d1(blocks), d1(T), vec![Arg::Ptr(w), Arg::Ptr(gr), Arg::Ptr(m), Arg::Ptr(v), Arg::Bytes(bytes), Arg::U64(n as u64)])]
                }
                _ => return None,
            }
        }
        ("linear" | "linear_auto", k) => {
            // R x I -> O: y (R, O) = x (R, I) @ W (I, O) + b
            let (ri, o) = shape.split_once("->")?;
            let (rr, ii) = ri.split_once('x')?;
            let (rr, ii, o): (usize, usize, usize) = (rr.parse().ok()?, ii.parse().ok()?, o.parse().ok()?);
            let x = buf(&mut g, &r.vec(rr * ii, -1.0, 1.0));
            let w = buf(&mut g, &r.vec(ii * o, -0.1, 0.1));
            let b = buf(&mut g, &r.vec(o, -0.1, 0.1));
            let y = g.alloc(4 * rr * o);
            let dy = buf(&mut g, &r.vec(rr * o, -1.0, 1.0));
            let (dx, dw, db) = (g.alloc(4 * rr * ii), g.alloc(4 * ii * o), g.alloc(4 * o));
            let fixed = table == "linear" || k.starts_with("fixed");
            let plan = if fixed { Plan::Fixed } else { Plan::Auto };
            let mut steps = Vec::new();
            if k.ends_with("forward") {
                matmul_plan(&mut steps, &mut g, plan, false, false, x, w, y, b, false, rr, o, ii);
            } else {
                matmul_plan(&mut steps, &mut g, plan, false, true, dy, w, dx, 0, true, rr, ii, o);
                matmul_plan(&mut steps, &mut g, plan, true, false, x, dy, dw, 0, true, ii, o, rr);
                steps.push(step("column_sum", d1((o as u32).div_ceil(32)), Dim3::new(32, 8, 1), vec![Arg::Ptr(dy), Arg::Ptr(db), Arg::I32(rr as i32), Arg::I32(o as i32)]));
            }
            steps
        }
        ("split_k", k) => {
            let dims: Vec<usize> = shape.split('x').map(|v| v.parse().ok()).collect::<Option<Vec<_>>>()?;
            let (mm, nn, kk) = (dims[0], dims[1], dims[2]);
            let a = buf(&mut g, &r.vec(mm * kk, -1.0, 1.0));
            let b = buf(&mut g, &r.vec(kk * nn, -1.0, 1.0));
            let c = g.alloc(4 * mm * nn);
            let (big, splits) = match k {
                "128_x_128" => (true, 1),
                "64_x_64" => (false, 1),
                "64_x_64_2_parts" => (false, 2),
                "4_parts" => (false, 4),
                "8_parts" => (false, 8),
                "16_parts" => (false, 16),
                _ => return None,
            };
            let mut steps = Vec::new();
            run_tiles(&mut steps, &mut g, big, false, false, a, b, c, 0, false, mm, nn, kk, splits);
            steps
        }
        ("transpose", k) => {
            // transpose.cu: 32 x 32 tiles, blocks of 32 x 8
            let (rr, cc) = dims2(shape)?;
            let (x, y) = (buf(&mut g, &r.vec(rr * cc, -1.0, 1.0)), g.alloc(4 * rr * cc));
            let name = match k {
                "naive" => "transpose_naive",
                "tiled" => "transpose_tiledILi0",
                "padded" => "transpose_tiledILi1",
                _ => return None,
            };
            let grid = Dim3::new((cc as u32).div_ceil(32), (rr as u32).div_ceil(32), 1);
            vec![step(name, grid, Dim3::new(32, 8, 1), vec![Arg::Ptr(x), Arg::Ptr(y), Arg::I32(rr as i32), Arg::I32(cc as i32)])]
        }
        ("layer_norm" | "rms_norm", k) => {
            // layer_norm.cu and rms_norm.cu: a warp per row up to 1024 columns,
            // else a block of 256; the parameter gradients in parts of rows
            // (8 blocks per SM's worth, at least 64 rows each), then added
            let (rr, cc) = dims2(shape)?;
            let ln = table == "layer_norm";
            let x = buf(&mut g, &r.vec(rr * cc, -2.0, 2.0));
            let gamma = buf(&mut g, &r.vec(cc, 0.5, 1.5));
            let beta = buf(&mut g, &r.vec(cc, -1.0, 1.0));
            let dy = buf(&mut g, &r.vec(rr * cc, -1.0, 1.0));
            let dx = buf(&mut g, &r.vec(rr * cc, -1.0, 1.0));
            let y = g.alloc(4 * rr * cc);
            let mean = buf(&mut g, &r.vec(rr, -0.1, 0.1));
            let rstd = buf(&mut g, &r.vec(rr, 0.5, 1.5));
            let (dgamma, dbeta) = (buf(&mut g, &r.vec(cc, -1.0, 1.0)), buf(&mut g, &r.vec(cc, -1.0, 1.0)));
            let warp = cc <= 1024;
            let (grid, group) = if warp { (d1((rr as u32).div_ceil(T / 32)), 32) } else { (d1(rr as u32), 256) };
            let (ri, ci) = (Arg::I32(rr as i32), Arg::I32(cc as i32));
            let pre = if ln { "ln" } else { "rms" };
            match k {
                "forward" => {
                    let mut args = vec![Arg::Ptr(x), Arg::Ptr(gamma)];
                    if ln {
                        args.push(Arg::Ptr(beta));
                    }
                    args.push(Arg::Ptr(y));
                    if ln {
                        args.push(Arg::Ptr(mean));
                    }
                    args.extend([Arg::Ptr(rstd), ri, ci, Arg::F32(1e-5)]);
                    vec![step(&format!("{pre}_forwardILi{group}E"), grid, d1(T), args)]
                }
                "dx" => {
                    let mut args = vec![Arg::Ptr(x), Arg::Ptr(gamma), Arg::Ptr(dy)];
                    if ln {
                        args.push(Arg::Ptr(mean));
                    }
                    args.extend([Arg::Ptr(rstd), Arg::Ptr(dx), ri, ci]);
                    vec![step(&format!("{pre}_backward_dxILi{group}E"), grid, d1(T), args)]
                }
                "dgamma_dbeta" | "dgamma" => {
                    let col_blocks = cc.div_ceil(32);
                    let want = (8 * 28 / col_blocks).max(1);
                    let count = want.min(rr / 64).max(1);
                    let rows_per_part = rr.div_ceil(count);
                    let count = rr.div_ceil(rows_per_part);
                    let per = if ln { 2 } else { 1 };
                    let parts = g.alloc(4 * count * per * cc);
                    let pgrid = Dim3::new(col_blocks as u32, count as u32, 1);
                    let mut a1 = vec![Arg::Ptr(x), Arg::Ptr(dy)];
                    if ln {
                        a1.push(Arg::Ptr(mean));
                    }
                    a1.extend([Arg::Ptr(rstd), Arg::Ptr(parts), ri, ci, Arg::I32(rows_per_part as i32)]);
                    let mut a2 = vec![Arg::Ptr(parts), Arg::I32(count as i32), Arg::Ptr(dgamma)];
                    if ln {
                        a2.push(Arg::Ptr(dbeta));
                    }
                    a2.push(ci);
                    let (n1, n2) = if ln { ("ln_param_parts", "ln_param_add") } else { ("rms_gamma_parts", "rms_gamma_add") };
                    vec![step(n1, pgrid, Dim3::new(32, 8, 1), a1), step(n2, d1((cc as u32).div_ceil(T)), d1(T), a2)]
                }
                _ => return None,
            }
        }
        ("cumsum", k) => {
            // cumsum.cu: a block of 256 per row, or for few rows, tiles of 1024:
            // sum each tile, scan the sums, scan each tile again from there.
            // auto uses rows from 2 rows per SM (56) up or when C fits one tile
            let (rr, cc) = dims2(shape)?;
            let (x, out) = (buf(&mut g, &r.vec(rr * cc, -1.0, 1.0)), buf(&mut g, &r.vec(rr * cc, -1.0, 1.0)));
            let (rows, rev) = match k {
                "rows" => (true, false),
                "tiles" => (false, false),
                "backward_auto" => (rr >= 56 || cc <= 1024, true),
                _ => return None,
            };
            let b = if rev { "1" } else { "0" };
            let ru = rr as u32;
            if rows {
                vec![step(&format!("scan_rowsILb{b}ELb{b}E"), d1(ru), d1(T), vec![Arg::Ptr(x), Arg::Ptr(out), Arg::I32(cc as i32)])]
            } else {
                let tiles = cc.div_ceil(1024);
                let sums = g.alloc(4 * 2 * rr * tiles);
                let scanned = sums + 4 * (rr * tiles) as u64;
                let grid = Dim3::new(ru, tiles as u32, 1);
                let (ci, ti) = (Arg::I32(cc as i32), Arg::I32(tiles as i32));
                vec![
                    step(&format!("tile_sumsILb{b}E"), grid, d1(T), vec![Arg::Ptr(x), Arg::Ptr(sums), ci.clone(), ti.clone()]),
                    step("scan_rowsILb0ELb0E", d1(ru), d1(T), vec![Arg::Ptr(sums), Arg::Ptr(scanned), ti.clone()]),
                    step(&format!("scan_tilesILb{b}ELb{b}E"), grid, d1(T), vec![Arg::Ptr(x), Arg::Ptr(out), Arg::Ptr(sums), Arg::Ptr(scanned), ci, ti]),
                ]
            }
        }
        ("matmul_float4", k) => {
            let n: usize = shape.parse().ok()?;
            let a = buf(&mut g, &r.vec(n * n, -1.0, 1.0));
            let b = buf(&mut g, &r.vec(n * n, -1.0, 1.0));
            let c = g.alloc(4 * n * n);
            let nu = n as u32;
            let args = vec![Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(c), Arg::I32(n as i32), Arg::I32(n as i32), Arg::I32(n as i32)];
            let name = match k {
                "2d" => "matmul_2dILi128",
                "2d_float4" => "matmul_2d_vec",
                _ => return None,
            };
            vec![step(name, Dim3::new(nu.div_ceil(128), nu.div_ceil(128), 1), d1(256), args)]
        }
        ("reduction", "atomic") => {
            let (x, out) = (buf(&mut g, &r.vec(N, 0.0, 1.0)), g.alloc(4));
            vec![step("sum_atomic", d1(nb), d1(T), vec![Arg::Ptr(x), Arg::Ptr(out), Arg::I32(N as i32)])]
        }
        ("reduction", "shared_tree") => {
            // 65537 blocks, then 257, 2 and 1, into two scratch buffers in turn
            let x = buf(&mut g, &r.vec(N, 0.0, 1.0));
            let bufs = [g.alloc(4 * 65537), g.alloc(4 * 65537)];
            let out = g.alloc(4);
            let mut steps = Vec::new();
            let (mut src, mut n, mut pass) = (x, N, 0);
            loop {
                let blocks = n.div_ceil(T as usize);
                let dst = if blocks == 1 { out } else { bufs[pass % 2] };
                steps.push(step("sum_shared", d1(blocks as u32), d1(T), vec![Arg::Ptr(src), Arg::Ptr(dst), Arg::I32(n as i32)]));
                if blocks == 1 {
                    break;
                }
                src = dst;
                n = blocks;
                pass += 1;
            }
            steps
        }
        ("reduction", "shuffle") => {
            let (x, part, out) = (buf(&mut g, &r.vec(N, 0.0, 1.0)), g.alloc(4 * 224), g.alloc(4));
            vec![
                step("sum_shuffle", d1(224), d1(T), vec![Arg::Ptr(x), Arg::Ptr(part), Arg::I32(N as i32)]),
                step("sum_shuffle", d1(1), d1(1024), vec![Arg::Ptr(part), Arg::Ptr(out), Arg::I32(224)]),
            ]
        }
        ("softmax", k) => {
            let (rows, cols) = shape.split_once('x').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()))?;
            let mut x = r.vec(rows * cols, -10.0, 10.0);
            for row in 0..rows {
                let v = &mut x[row * cols..(row + 1) * cols];
                match row % 8 {
                    1 => v.iter_mut().for_each(|a| *a += 1000.0),
                    2 => v.iter_mut().for_each(|a| *a -= 1000.0),
                    3 => v.iter_mut().step_by(3).for_each(|a| *a = f32::NEG_INFINITY),
                    _ => {}
                }
            }
            let xd = buf(&mut g, &x);
            let y = g.alloc(4 * rows * cols);
            match k {
                "naive" => vec![step("softmax_naive", d1((rows as u32).div_ceil(T)), d1(T), vec![Arg::Ptr(xd), Arg::Ptr(y), Arg::I32(rows as i32), Arg::I32(cols as i32)])],
                "block" => vec![step("softmax_block", d1(rows as u32), d1(T), vec![Arg::Ptr(xd), Arg::Ptr(y), Arg::I32(cols as i32)])],
                "online" => vec![step("softmax_online", d1(rows as u32), d1(T), vec![Arg::Ptr(xd), Arg::Ptr(y), Arg::I32(cols as i32)])],
                "backward" => {
                    let yv: Vec<f32> = (0..rows * cols).map(|i| 1.0 / cols as f32 + 0.0 * i as f32).collect();
                    let yd = buf(&mut g, &yv);
                    let dy = buf(&mut g, &r.vec(rows * cols, -1.0, 1.0));
                    let dx = buf(&mut g, &r.vec(rows * cols, -1.0, 1.0));
                    vec![step("softmax_backward", d1(rows as u32), d1(T), vec![Arg::Ptr(yd), Arg::Ptr(dy), Arg::Ptr(dx), Arg::I32(cols as i32)])]
                }
                _ => return None,
            }
        }
        ("matmul_naive" | "matmul_tiled" | "matmul_blocked" | "resources", k) => {
            let n: usize = shape.parse().ok()?;
            let name = match (table, k) {
                ("matmul_naive", "rows") | ("resources", "naive_rows") => "matmul_rows",
                ("matmul_naive", "cols") | ("resources", "naive_cols") => "matmul_cols",
                ("matmul_tiled", "naive_columns_across_the_warp") => "matmul_tiled_k12matmul_naive",
                ("matmul_tiled", "tiled_T=16") | ("resources", "tiled_16") => "matmul_tiledILi16",
                ("matmul_tiled", "tiled_T=32") | ("resources", "tiled_32") => "matmul_tiledILi32",
                ("matmul_blocked", "tiled_T=32") => "blocked_k12matmul_tiled",
                ("matmul_blocked", "1d") | ("resources", "1d") => "matmul_1dILi64",
                ("matmul_blocked", "1d_68_registers") => "matmul_1d_freeILi64",
                ("matmul_blocked", "2d") | ("resources", "2d") => "matmul_2dILi128",
                _ => return None,
            };
            let a = buf(&mut g, &r.vec(n * n, -1.0, 1.0));
            let b = buf(&mut g, &r.vec(n * n, -1.0, 1.0));
            let c = g.alloc(4 * n * n);
            let nu = n as u32;
            let (grid, block) = match name {
                "matmul_rows" | "matmul_cols" | "matmul_tiled_k12matmul_naive" | "blocked_k12matmul_tiled" | "matmul_tiledILi32" => (Dim3::new(nu.div_ceil(32), nu.div_ceil(32), 1), Dim3::new(32, 32, 1)),
                "matmul_tiledILi16" => (Dim3::new(nu.div_ceil(16), nu.div_ceil(16), 1), Dim3::new(16, 16, 1)),
                "matmul_1dILi64" | "matmul_1d_freeILi64" => (Dim3::new(nu.div_ceil(64), nu.div_ceil(64), 1), d1(512)),
                "matmul_2dILi128" => (Dim3::new(nu.div_ceil(128), nu.div_ceil(128), 1), d1(256)),
                _ => unreachable!(),
            };
            let args = vec![Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(c), Arg::I32(n as i32), Arg::I32(n as i32), Arg::I32(n as i32)];
            vec![step(name, grid, block, args)]
        }
        _ => return None,
    };
    Some(Prepared { global: g, steps })
}
