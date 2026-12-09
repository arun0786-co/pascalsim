//! Cycle-approximate timing of one kernel launch.
//!
//! Instructions are executed by the functional model when they issue, so
//! addresses and branches are real. Around that:
//!
//! - Each SM has 4 partitions. A warp belongs to partition (warp slot % 4).
//!   Each partition issues at most one instruction per cycle, picking
//!   greedy-then-oldest: the warp it issued last if that one is ready,
//!   otherwise the oldest ready warp.
//! - A PTX instruction stands for one or more machine instructions (see
//!   `cost`). It holds the issue port for that many cycles, and its results
//!   are ready a latency later. A warp is ready when every register its next
//!   instruction reads or writes is ready.
//! - Shared memory, shuffles and local memory go through one unit per SM,
//!   one pass per cycle; bank conflicts add passes.
//! - Global accesses take one cycle per 128-byte line in the SM's load/store
//!   unit, then each 32-byte sector goes to L2 and, on a miss, to DRAM
//!   (mem.rs). A load's registers are ready when its last sector is back.
//! - A block's warps wait at bar.sync until every live warp has arrived.
//!   When a block finishes, the SM gets the next block in blockIdx order.

use crate::config::Config;
use crate::func::{BlockCtx, Dim3, Exec, Global, Params, Warp, WARP};
use crate::mem::{bank_passes, coalesce, MemSys};
use crate::ptx::{Inst, Kernel, Op, Operand, Space, Ty};

/// Which unit an instruction uses.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Unit {
    Alu,
    Sfu,
    Mem,
    Branch,
    Free,
}

/// (machine instructions, unit, extra latency class) for a PTX instruction
/// on Pascal. These follow how ptxas usually lowers PTX for sm_61; they are
/// estimates until checked against real SASS (docs/unverified.md).
fn cost(i: &Inst) -> (u32, Unit) {
    let wide = matches!(i.ty, Ty::S64 | Ty::U64 | Ty::B64);
    let imm_pow2 = |n: usize| matches!(i.ops.get(n), Some(Operand::Imm(v)) if v.is_power_of_two());
    match i.op {
        // parameters are read straight from the constant bank as an operand
        Op::Ld(Space::Param) => (0, Unit::Free),
        // generic-to-global conversion of a kernel argument is a no-op
        Op::Cvta => (0, Unit::Free),
        Op::Mov => match i.ops.get(1) {
            Some(Operand::Sreg(_)) => (1, Unit::Alu),
            // register moves and constants are folded into later instructions
            _ => (0, Unit::Free),
        },
        Op::Ld(_) | Op::St(_) | Op::AtomAdd(_) | Op::ShflDown | Op::ShflBfly | Op::ShflUp => (1, Unit::Mem),
        Op::Bra | Op::Ret | Op::Bar => (1, Unit::Branch),
        Op::Ex2 => (2, Unit::Sfu), // RRO + MUFU.EX2
        Op::Rcp { approx: true } => (1, Unit::Sfu),
        Op::Rcp { approx: false } => (7, Unit::Sfu),
        Op::Div => (9, Unit::Sfu),
        // integer division is a software sequence on the GPU (unverified counts)
        Op::IDiv | Op::Rem => (if wide { 70 } else { 20 }, Unit::Alu),
        Op::Sqrt => (8, Unit::Sfu), // MUFU.RSQ, Newton steps and a fix-up (unverified count)
        // no 32-bit integer multiplier on Maxwell/Pascal: 3 XMADs, or a shift
        Op::MulLo | Op::MadLo if i.ty != Ty::F32 => {
            if imm_pow2(2) && i.op == Op::MulLo {
                (if wide { 2 } else { 1 }, Unit::Alu)
            } else if wide {
                (6, Unit::Alu)
            } else {
                (3, Unit::Alu)
            }
        }
        Op::MulWide => (if imm_pow2(2) { 2 } else { 4 }, Unit::Alu),
        Op::Add | Op::Sub | Op::Shl | Op::Shr | Op::And | Op::Or | Op::Xor if wide => (2, Unit::Alu),
        Op::Cvt { .. } if matches!(i.ty, Ty::S64 | Ty::U64) => (1, Unit::Alu),
        Op::Cvt { .. } if matches!(i.ty2, Ty::S64 | Ty::U64) => (0, Unit::Free), // take the low half
        _ => (1, Unit::Alu),
    }
}

/// Machine instructions the model charges for the whole kernel body, counting
/// each PTX instruction once (a static count, not a dynamic one).
pub fn static_cost(k: &Kernel) -> u32 {
    k.insts.iter().map(|i| cost(i).0).sum()
}

fn regs_of(o: &Operand, out: &mut Vec<u32>) {
    match o {
        Operand::Reg(r) => out.push(*r),
        Operand::Addr(b, _) => regs_of(b, out),
        Operand::Vec(rs) => out.extend(rs.iter().copied().filter(|&r| r != crate::ptx::SINK)),
        _ => {}
    }
}

/// Every register an instruction reads or writes, for the scoreboard.
fn inst_regs(i: &Inst) -> Vec<u32> {
    let mut v = Vec::new();
    if let Some((p, _)) = i.guard {
        v.push(p);
    }
    for o in &i.ops {
        regs_of(o, &mut v);
    }
    v
}

/// The registers an instruction writes.
fn dest_regs(i: &Inst) -> Vec<u32> {
    let mut v = Vec::new();
    match i.op {
        Op::St(_) | Op::Bra | Op::Ret | Op::Bar => {}
        _ => {
            if let Some(o) = i.ops.first() {
                regs_of(o, &mut v)
            }
        }
    }
    v
}

struct WarpSlot {
    warp: Warp,
    block: usize,
    partition: usize,
    age: u64,
    reg_ready: Vec<f64>,
    ready_at: f64,
}

struct BlockSlot<'a> {
    ctx: BlockCtx<'a>,
    warps: Vec<usize>,
    live: usize,
}

struct Sm<'a> {
    warps: Vec<Option<WarpSlot>>,
    blocks: Vec<Option<BlockSlot<'a>>>,
    issue_free: Vec<f64>,
    /// earliest time a warp of each partition can be ready; a lower bound,
    /// so the partition's warps need no scan before then
    part_next: Vec<f64>,
    sfu_free: Vec<f64>,
    last: Vec<Option<usize>>,
    smem_free: f64,
    lsu_free: f64,
    resident: u32,
}

/// Counters from one launch.
#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub cycles: f64,
    pub warp_insts: u64,
    pub machine_insts: u64,
    pub blocks_per_sm: u32,
    pub l2_sectors: u64,
    pub dram_sectors: u64,
    pub l2_hits: u64,
    pub l2_misses: u64,
    pub shared_passes: u64,
    pub blocks_simulated: u64,
    /// blocks not run, charged at the measured steady rate
    pub blocks_skipped: u64,
    /// the cycles charged for them
    pub skipped_cycles: f64,
}

pub struct Launch<'k> {
    pub kernel: &'k Kernel,
    pub grid: Dim3,
    pub block: Dim3,
    pub params: Params,
    pub regs_per_thread: u32,
    /// skip the middle of long launches once their block rate is steady
    pub sample: bool,
}

/// Sampling: once 3 consecutive windows of one wave (blocks that fit on the
/// GPU at once) finish at block rates within this fraction of each other,
/// the blocks after them, except the last full wave and the partial one,
/// are skipped and charged at that rate. The last waves are simulated with
/// their real block ids, so the tail where the GPU runs out of work is
/// simulated, not extrapolated. Launches of 6 waves or fewer run in full.
const STEADY: f64 = 0.01;

/// Simulate one launch. `mem` carries L2 contents from earlier launches.
pub fn simulate<'k>(cfg: &Config, l: &Launch<'k>, g: &mut Global, mem: &mut MemSys) -> Stats {
    let k = l.kernel;
    let threads = l.block.count();
    let nwarps = threads.div_ceil(WARP as u32) as usize;
    let per_sm = cfg.blocks_per_sm(threads, l.regs_per_thread, k.shared_bytes as u32);
    assert!(per_sm > 0, "{}: a block does not fit on an SM", k.name);
    let total_blocks = l.grid.count() as u64;
    let block_id = |n: u64| {
        let (gx, gy) = (l.grid.x as u64, l.grid.y as u64);
        Dim3::new((n % gx) as u32, ((n / gx) % gy) as u32, (n / (gx * gy)) as u32)
    };
    let regs_list: Vec<Vec<u32>> = k.insts.iter().map(inst_regs).collect();
    let dests: Vec<Vec<u32>> = k.insts.iter().map(dest_regs).collect();
    let costs: Vec<(u32, Unit)> = k.insts.iter().map(cost).collect();

    mem.new_launch();
    let (hits0, misses0, l2s0, dram0) = (mem.l2.hits, mem.l2.misses, mem.l2_sectors, mem.dram_sectors);
    let mut st = Stats { blocks_per_sm: per_sm, ..Default::default() };
    let slots_per_sm = per_sm as usize * nwarps;
    let mut sms: Vec<Sm> = (0..cfg.sms)
        .map(|_| Sm {
            warps: (0..slots_per_sm).map(|_| None).collect(),
            blocks: (0..per_sm).map(|_| None).collect(),
            issue_free: vec![0.0; cfg.partitions],
            sfu_free: vec![0.0; cfg.partitions],
            last: vec![None; cfg.partitions],
            part_next: vec![0.0; cfg.partitions],
            smem_free: 0.0,
            lsu_free: 0.0,
            resident: 0,
        })
        .collect();
    let mut next_block: u64 = 0;
    let mut age: u64 = 0;
    let mut done_blocks: u64 = 0;
    let wave = cfg.sms as u64 * per_sm as u64;
    let mut finished_at: Vec<f64> = Vec::new();
    let mut skipped = false;

    // blocks go to SMs in turn, block 0 to SM 0, block 1 to SM 1, ...
    'fill: for _ in 0..per_sm {
        for sm in sms.iter_mut() {
            if next_block == total_blocks {
                break 'fill;
            }
            start_block(cfg, sm, l, nwarps, block_id(next_block), 0.0, &mut age);
            next_block += 1;
        }
    }

    let mut now = 0.0f64;
    while done_blocks < total_blocks {
        let mut next_event = f64::INFINITY;
        let mut issued_any = false;
        for sm in sms.iter_mut() {
            if sm.resident == 0 {
                continue;
            }
            for p in 0..cfg.partitions {
                if sm.part_next[p] > now {
                    next_event = next_event.min(sm.part_next[p]);
                    continue;
                }
                if sm.issue_free[p] > now {
                    next_event = next_event.min(sm.issue_free[p]);
                    continue;
                }
                // greedy-then-oldest among ready warps of this partition
                let mut pick: Option<usize> = None;
                if let Some(w) = sm.last[p] {
                    if let Some(ws) = &sm.warps[w] {
                        if !ws.warp.done() && !ws.warp.at_barrier && ws.ready_at <= now {
                            pick = Some(w);
                        }
                    }
                }
                if pick.is_none() {
                    let mut soonest = f64::INFINITY;
                    let mut best_age = u64::MAX;
                    for (w, ws) in sm.warps.iter().enumerate() {
                        let Some(ws) = ws else { continue };
                        if ws.partition != p || ws.warp.done() || ws.warp.at_barrier {
                            continue;
                        }
                        if ws.ready_at <= now {
                            if ws.age < best_age {
                                best_age = ws.age;
                                pick = Some(w);
                            }
                        } else {
                            next_event = next_event.min(ws.ready_at);
                            soonest = soonest.min(ws.ready_at);
                        }
                    }
                    if pick.is_none() {
                        sm.part_next[p] = soonest;
                    }
                }
                let Some(w) = pick else { continue };
                // structural hazard: the special function unit
                let ws = sm.warps[w].as_mut().unwrap();
                let (pc, _) = ws.warp.next_pc().unwrap();
                let (n, unit) = costs[pc];
                if unit == Unit::Sfu && sm.sfu_free[p] > now {
                    next_event = next_event.min(sm.sfu_free[p]);
                    continue;
                }
                // issue: execute it
                let blk = sm.blocks[ws.block].as_mut().unwrap();
                let ex: Exec = ws.warp.step(k, &mut blk.ctx, g);
                st.warp_insts += 1;
                st.machine_insts += n as u64;
                issued_any = true;
                sm.last[p] = Some(w);
                let issue_end = now + n.max(1) as f64;
                sm.issue_free[p] = now + n as f64;
                let inst = &k.insts[pc];
                let mut ready = issue_end - 1.0 + cfg.lat_alu;
                match unit {
                    Unit::Free => ready = now,
                    Unit::Sfu => {
                        sm.sfu_free[p] = now.max(sm.sfu_free[p]) + cfg.sfu_cycles;
                        ready = sm.sfu_free[p] + cfg.lat_sfu;
                    }
                    Unit::Alu if matches!(inst.ops.get(1), Some(Operand::Sreg(_))) => ready = now + cfg.lat_s2r,
                    Unit::Mem => {
                        ready = memory(cfg, inst, &ex, sm_mem(&mut sm.smem_free, &mut sm.lsu_free), mem, now, &mut st);
                    }
                    _ => {}
                }
                for &r in &dests[pc] {
                    ws.reg_ready[r as usize] = ready;
                }
                // barrier: release the block when every live warp has arrived
                let block_slot = ws.block;
                let warp_done = ex.done;
                if !ws.warp.done() {
                    if let Some((npc, _)) = ws.warp.next_pc() {
                        ws.ready_at = regs_list[npc].iter().map(|&r| ws.reg_ready[r as usize]).fold(issue_end, f64::max);
                        sm.part_next[p] = sm.part_next[p].min(ws.ready_at);
                    }
                }
                let blk = sm.blocks[block_slot].as_mut().unwrap();
                if warp_done {
                    blk.live -= 1;
                }
                if ex.barrier || warp_done {
                    let all_in = blk.warps.iter().all(|&i| {
                        let x = &sm.warps[i].as_ref().unwrap().warp;
                        x.done() || x.at_barrier
                    });
                    let any_waiting = blk.warps.iter().any(|&i| sm.warps[i].as_ref().unwrap().warp.at_barrier);
                    if all_in && any_waiting {
                        for i in blk.warps.clone() {
                            let x = sm.warps[i].as_mut().unwrap();
                            if !x.warp.done() {
                                x.warp.release_barrier();
                                let (npc, _) = x.warp.next_pc().unwrap();
                                x.ready_at = regs_list[npc].iter().map(|&r| x.reg_ready[r as usize]).fold(now + cfg.lat_bar, f64::max);
                                let xp = x.partition;
                                sm.part_next[xp] = sm.part_next[xp].min(x.ready_at);
                            }
                        }
                    }
                }
                // block finished: free it and start the next one here
                if sm.blocks[block_slot].as_ref().unwrap().live == 0 {
                    for i in sm.blocks[block_slot].take().unwrap().warps {
                        sm.warps[i] = None;
                    }
                    sm.resident -= 1;
                    done_blocks += 1;
                    st.blocks_simulated += 1;
                    // the time the block's work is really done: its stores and
                    // atomics may still be queued (an atomic-bound launch finishes
                    // blocks fast and pays at the end), so rates use the drain too
                    finished_at.push(now.max(mem.drain));
                    if l.sample && !skipped && total_blocks > 6 * wave {
                        let n = finished_at.len() as u64;
                        // rates over the last 3 windows of one wave each, after 2 waves of warm-up
                        if n >= 5 * wave && n % wave == 0 {
                            let t = |i: u64| finished_at[(i - 1) as usize];
                            let rates: Vec<f64> = (0..3).map(|j| wave as f64 / (t(n - j * wave) - t(n - (j + 1) * wave)).max(1e-9)).collect();
                            let (lo, hi) = rates.iter().fold((f64::MAX, 0f64), |(a, b), &r| (a.min(r), b.max(r)));
                            let tail = wave + total_blocks % wave;
                            if hi / lo - 1.0 < STEADY && total_blocks - next_block > tail + wave {
                                let skip = total_blocks - next_block - tail;
                                let rate = wave as f64 * 3.0 / (t(n) - t(n - 3 * wave));
                                st.blocks_skipped = skip;
                                st.skipped_cycles = skip as f64 / rate;
                                next_block += skip;
                                done_blocks += skip;
                                skipped = true;
                            }
                        }
                    }
                    for x in sm.last.iter_mut() {
                        if x.is_some_and(|w| sm.warps[w].is_none()) {
                            *x = None;
                        }
                    }
                    if next_block < total_blocks {
                        start_block(cfg, sm, l, nwarps, block_id(next_block), now + 1.0, &mut age);
                        next_block += 1;
                    }
                }
            }
        }
        now = if issued_any { now + 1.0 } else { next_event.max(now + 1.0).ceil() };
        if std::env::var("PASCALSIM_TRACE").is_ok() && (now as u64) % 1_000_000 == 0 {
            eprintln!("t={now} done={done_blocks}/{total_blocks} next={next_block}");
        }
        assert!(now.is_finite(), "{}: no warp can make progress", k.name);
    }
    // the kernel ends when the last stores have reached L2
    st.cycles = now.max(mem.drain) + st.skipped_cycles;
    st.l2_sectors = mem.l2_sectors - l2s0;
    st.dram_sectors = mem.dram_sectors - dram0;
    st.l2_hits = mem.l2.hits - hits0;
    st.l2_misses = mem.l2.misses - misses0;
    st
}

/// Put a new block in a free slot of an SM.
fn start_block<'a>(cfg: &Config, sm: &mut Sm<'a>, l: &'a Launch, nwarps: usize, ctaid: Dim3, now: f64, age: &mut u64) {
    let k = l.kernel;
    let slot = sm.blocks.iter().position(|x| x.is_none()).unwrap();
    let ctx = BlockCtx { shared: vec![0; k.shared_bytes], ctaid, ntid: l.block, nctaid: l.grid, params: &l.params };
    let mut ids = Vec::new();
    for w in 0..nwarps {
        let ws = slot * nwarps + w;
        let warp = Warp::new(k, l.block, w as u32);
        sm.warps[ws] = Some(WarpSlot { warp, block: slot, partition: ws % cfg.partitions, age: *age, reg_ready: vec![0.0; k.nregs], ready_at: now });
        *age += 1;
        ids.push(ws);
    }
    sm.blocks[slot] = Some(BlockSlot { ctx, warps: ids, live: nwarps });
    sm.resident += 1;
    for t in sm.part_next.iter_mut() {
        *t = t.min(now);
    }
}

struct SmMem<'a> {
    smem_free: &'a mut f64,
    lsu_free: &'a mut f64,
}

fn sm_mem<'a>(smem_free: &'a mut f64, lsu_free: &'a mut f64) -> SmMem<'a> {
    SmMem { smem_free, lsu_free }
}

/// Time a memory instruction; returns when its result registers are ready.
fn memory(cfg: &Config, inst: &Inst, ex: &Exec, sm: SmMem, mem: &mut MemSys, now: f64, st: &mut Stats) -> f64 {
    match inst.op {
        Op::ShflDown | Op::ShflBfly | Op::ShflUp => {
            let start = now.max(*sm.smem_free);
            *sm.smem_free = start + 1.0;
            start + cfg.lat_shfl
        }
        _ => {
            let Some(acc) = &ex.mem else { return now };
            if ex.exec == 0 {
                return now + 1.0;
            }
            match acc.space.unwrap() {
                Space::Shared => {
                    let passes = bank_passes(acc, ex.exec);
                    st.shared_passes += passes as u64;
                    let start = now.max(*sm.smem_free);
                    *sm.smem_free = start + passes as f64;
                    start + passes as f64 + cfg.lat_shared
                }
                Space::Local => {
                    // per-thread local words are interleaved across lanes, so a
                    // warp's access is one 128-byte line per word, served by L1
                    let start = now.max(*sm.smem_free);
                    *sm.smem_free = start + 1.0;
                    start + cfg.lat_local
                }
                Space::Global => {
                    let (lines, sectors) = coalesce(acc, ex.exec);
                    let start = now.max(*sm.lsu_free);
                    *sm.lsu_free = start + lines.len() as f64;
                    if acc.atomic {
                        let mut done = start;
                        for l in 0..WARP {
                            if ex.exec >> l & 1 == 1 {
                                done = done.max(mem.atomic(start, acc.addr[l]));
                            }
                        }
                        return done;
                    }
                    let mut done = start;
                    for (i, s) in sectors.iter().enumerate() {
                        // sectors of the k-th line leave the SM k cycles later
                        let line_idx = lines.partition_point(|&ln| ln < s * 32 / 128);
                        let t = mem.sector(start + line_idx as f64, *s, acc.store);
                        if !acc.store {
                            done = done.max(t);
                        }
                        let _ = i;
                    }
                    if acc.store { now } else { done }
                }
                Space::Param => now,
            }
        }
    }
}
