//! Instruction scheduling inside basic blocks, standing in for ptxas.
//!
//! The GPU issues each warp's instructions in order, so the order decides
//! how much memory latency overlaps. clang's PTX often puts each load right
//! before its use (load, max, load, max, ...); ptxas reorders the machine
//! code so that the loads go first and are all in flight together. Running
//! clang's order directly would serialize those loads.
//!
//! This pass reorders the instructions of each basic block with a list
//! scheduler: an instruction may move only past instructions it does not
//! depend on (registers read or written, memory in the same space where one
//! of the two writes, barriers and branches as fences), and among those
//! ready, the one with the longest latency-weighted path to the end of the
//! block goes first. Block boundaries, labels and branch targets stay where
//! they are, so the results of every kernel are unchanged.

use crate::ptx::{Inst, Op, Operand, Space, SINK};

fn regs(o: &Operand, out: &mut Vec<u32>) {
    match o {
        Operand::Reg(r) => out.push(*r),
        Operand::Addr(b, _) => regs(b, out),
        Operand::Vec(rs) => out.extend(rs.iter().copied().filter(|&r| r != SINK)),
        _ => {}
    }
}

fn reads_writes(i: &Inst) -> (Vec<u32>, Vec<u32>) {
    let mut r = Vec::new();
    let mut w = Vec::new();
    if let Some((p, _)) = i.guard {
        r.push(p);
    }
    let writes_first = !matches!(i.op, Op::St(_) | Op::Bra | Op::Ret | Op::Bar);
    for (n, o) in i.ops.iter().enumerate() {
        match o {
            Operand::Addr(..) => regs(o, &mut r),
            _ if n == 0 && writes_first => regs(o, &mut w),
            _ => regs(o, &mut r),
        }
    }
    (r, w)
}

/// (space, writes) for memory instructions
fn memory(i: &Inst) -> Option<(Space, bool)> {
    match i.op {
        Op::Ld(Space::Param) => None,
        Op::Ld(s) => Some((s, false)),
        Op::St(s) => Some((s, true)),
        Op::AtomAdd(s) => Some((s, true)),
        _ => None,
    }
}

fn fence(i: &Inst) -> bool {
    matches!(i.op, Op::Bar | Op::Bra | Op::Ret | Op::ShflDown | Op::ShflBfly | Op::ShflUp)
}

/// Rough latency for the priority only (not the timing model's numbers).
fn weight(i: &Inst) -> u32 {
    match i.op {
        Op::Ld(Space::Global) => 400,
        Op::Ld(Space::Local) => 80,
        Op::Ld(Space::Shared) => 24,
        Op::Ex2 | Op::Rcp { .. } | Op::Div | Op::Sqrt => 20,
        Op::Ld(Space::Param) | Op::Mov | Op::Cvta => 0,
        _ => 6,
    }
}

/// Reorder `insts[s..e]`, a basic block whose last instruction may be a
/// branch or return, in place.
fn schedule_block(insts: &mut [Inst]) {
    let n = insts.len();
    if n < 3 {
        return;
    }
    let info: Vec<(Vec<u32>, Vec<u32>)> = insts.iter().map(reads_writes).collect();
    let mem: Vec<Option<(Space, bool)>> = insts.iter().map(memory).collect();
    // preds[j]: instructions that must come before j
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for j in 0..n {
        for i in 0..j {
            let (ri, wi) = &info[i];
            let (rj, wj) = &info[j];
            let reg_dep = wi.iter().any(|x| rj.contains(x) || wj.contains(x)) || ri.iter().any(|x| wj.contains(x));
            let mem_dep = match (mem[i], mem[j]) {
                (Some((si, wi)), Some((sj, wj))) => si == sj && (wi || wj),
                _ => false,
            };
            let fenced = fence(&insts[i]) || fence(&insts[j]);
            if reg_dep || mem_dep || fenced {
                preds[j].push(i);
            }
        }
    }
    // priority: latency-weighted longest path to the end of the block
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let below = (i + 1..n).filter(|&j| preds[j].contains(&i)).map(|j| height[j]).max().unwrap_or(0);
        height[i] = below + weight(&insts[i]);
    }
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for _ in 0..n {
        let pick = (0..n)
            .filter(|&j| !placed[j] && preds[j].iter().all(|&p| placed[p]))
            .max_by_key(|&j| (height[j], std::cmp::Reverse(j)))
            .unwrap();
        placed[pick] = true;
        order.push(pick);
    }
    let old: Vec<Inst> = insts.to_vec();
    for (k, &j) in order.iter().enumerate() {
        insts[k] = old[j].clone();
    }
}

/// Merge 4 consecutive 32-bit shared loads into one 128-bit load, as ptxas
/// does: loads from one base register at offsets o, o+4, o+8, o+12 with o a
/// multiple of 16, in one basic block. This rule reproduces the LDS.128
/// counts in the SASS ptxas made from this PTX (ptx/clang/sass): 8 per tile
/// step in tiled T = 32, 2 per k step in the 2d matmul, 16 in the 1d one.
/// A later load moves up to the first only if nothing in between redefines
/// the base, writes shared memory, waits at a barrier, or touches its
/// destination. Returns the kernel with branch targets remapped.
pub fn merge_shared_loads(insts: Vec<Inst>) -> Vec<Inst> {
    // 128-bit loads first, then 64-bit pairs (LDS.64, as for 8-byte structs)
    merge_width(merge_width(insts, 4), 2)
}

fn merge_width(insts: Vec<Inst>, width: i64) -> Vec<Inst> {
    let n = insts.len();
    let mut leader = vec![false; n + 1];
    leader[0] = true;
    for (i, inst) in insts.iter().enumerate() {
        if inst.op == Op::Bra {
            leader[inst.target] = true;
        }
        if matches!(inst.op, Op::Bra | Op::Ret | Op::Bar) {
            leader[i + 1] = true;
        }
    }
    let block_end = |i: usize| (i + 1..=n).find(|&j| leader[j]).unwrap();
    // (dest, base, offset) of a plain ld.shared.b32
    let as_load = |i: &Inst| -> Option<(u32, u32, i64)> {
        if i.op != Op::Ld(Space::Shared) || i.vec != 1 || i.ty.bytes() != 4 || i.guard.is_some() {
            return None;
        }
        match (&i.ops[0], &i.ops[1]) {
            (Operand::Reg(d), Operand::Addr(b, off)) => match **b {
                Operand::Reg(r) => Some((*d, r, *off)),
                _ => None,
            },
            _ => None,
        }
    };
    let info: Vec<(Vec<u32>, Vec<u32>)> = insts.iter().map(reads_writes).collect();
    let mut removed = vec![false; n];
    let mut out_insts = insts.clone();
    for i in 0..n {
        if removed[i] {
            continue;
        }
        let Some((d0, base, o)) = as_load(&insts[i]) else { continue };
        if o.rem_euclid(4 * width) != 0 {
            continue;
        }
        let end = block_end(i);
        let mut group = vec![(i, d0)];
        let mut ok = true;
        for want in 1..width {
            let found = (i + 1..end).find(|&j| !removed[j] && as_load(&insts[j]).is_some_and(|(_, b, off)| b == base && off == o + 4 * want));
            let Some(j) = found else {
                ok = false;
                break;
            };
            let dj = as_load(&insts[j]).unwrap().0;
            // nothing between i and j may redefine the base, write shared
            // memory, sync, or read or write dj
            let clear = (i + 1..j).all(|m| {
                let (r, w) = &info[m];
                !w.contains(&base)
                    && !r.contains(&dj)
                    && !w.contains(&dj)
                    && !matches!(insts[m].op, Op::St(Space::Shared) | Op::AtomAdd(Space::Shared) | Op::Bar)
            });
            if !clear || dj == base || group.iter().any(|&(_, d)| d == dj) {
                ok = false;
                break;
            }
            group.push((j, dj));
        }
        if !ok {
            continue;
        }
        let mut v = insts[i].clone();
        v.vec = width as u8;
        v.ops = vec![Operand::Vec(group.iter().map(|&(_, d)| d).collect()), insts[i].ops[1].clone()];
        v.text = format!("ld.shared.v{width}.b32");
        out_insts[i] = v;
        for &(j, _) in &group[1..] {
            removed[j] = true;
        }
    }
    // drop the merged loads and remap branch targets
    let mut new_index = vec![0usize; n + 1];
    let mut k = 0;
    for i in 0..n {
        new_index[i] = k;
        if !removed[i] {
            k += 1;
        }
    }
    new_index[n] = k;
    out_insts
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !removed[*i])
        .map(|(_, mut inst)| {
            if inst.op == Op::Bra {
                inst.target = new_index[inst.target];
            }
            inst
        })
        .collect()
}

/// Schedule every basic block of a kernel. Branch targets are block starts,
/// which do not move.
pub fn schedule(insts: &mut [Inst]) {
    let n = insts.len();
    let mut leader = vec![false; n + 1];
    leader[0] = true;
    for (i, inst) in insts.iter().enumerate() {
        if inst.op == Op::Bra {
            leader[inst.target] = true;
        }
        if matches!(inst.op, Op::Bra | Op::Ret | Op::Bar) {
            leader[i + 1] = true;
        }
    }
    let starts: Vec<usize> = (0..=n).filter(|&i| leader[i] || i == n).collect();
    for w in starts.windows(2) {
        schedule_block(&mut insts[w[0]..w[1]]);
    }
}

#[cfg(test)]
mod tests {
    use crate::ptx::parse;

    #[test]
    fn loads_move_ahead_of_independent_uses() {
        let src = ".version 8.4\n.target sm_61\n.address_size 64\n.visible .entry k(\n.param .u64 k_p\n)\n{\n.reg .b32 %r<9>;\n.reg .b64 %rd<2>;\n\
                   ld.global.b32 %r1, [%rd1];\nmax.f32 %r2, %r0, %r1;\nld.global.b32 %r3, [%rd1+4];\nmax.f32 %r4, %r2, %r3;\n\
                   ld.global.b32 %r5, [%rd1+8];\nmax.f32 %r6, %r4, %r5;\nret;\n}\n";
        let mut k = parse(src).kernels.remove(0);
        super::schedule(&mut k.insts);
        let ops: Vec<&str> = k.insts.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(ops, ["ld.global.b32", "ld.global.b32", "ld.global.b32", "max.f32", "max.f32", "max.f32", "ret"]);
    }

    #[test]
    fn merges_four_aligned_shared_loads() {
        let src = ".version 8.4\n.target sm_61\n.address_size 64\n.visible .entry k(\n.param .u64 k_p\n)\n{\n.reg .b32 %r<12>;\n.reg .b64 %rd<2>;\n\
                   ld.shared.b32 %r1, [%rd1];\nfma.rn.f32 %r9, %r1, %r1, %r9;\nld.shared.b32 %r2, [%rd1+4];\nld.shared.b32 %r3, [%rd1+8];\nld.shared.b32 %r4, [%rd1+12];\n\
                   ld.shared.b32 %r5, [%rd1+20];\nld.shared.b32 %r6, [%rd1+24];\nret;\n}\n";
        // parse merges (and schedules) already
        let m = parse(src).kernels.remove(0).insts;
        let count = |t: &str| m.iter().filter(|i| i.text == t).count();
        // offsets 0..12 merge; 20 and 24 do not start at a multiple of 16
        assert_eq!((count("ld.shared.v4.b32"), count("ld.shared.b32")), (1, 2));
    }

    #[test]
    fn stores_keep_their_order_with_loads() {
        let src = ".version 8.4\n.target sm_61\n.address_size 64\n.visible .entry k(\n.param .u64 k_p\n)\n{\n.reg .b32 %r<9>;\n.reg .b64 %rd<2>;\n\
                   st.global.b32 [%rd1], %r1;\nld.global.b32 %r3, [%rd1];\nadd.f32 %r4, %r3, %r3;\nret;\n}\n";
        let mut k = parse(src).kernels.remove(0);
        super::schedule(&mut k.insts);
        assert_eq!(k.insts[0].text, "st.global.b32");
    }
}
