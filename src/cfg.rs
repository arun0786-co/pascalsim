//! Where a warp's lanes meet again after a branch.
//!
//! Pre-Volta GPUs keep a stack per warp: at a branch that splits the warp,
//! the two groups run one after the other and join at the branch's
//! immediate post-dominator, the first instruction that every path from the
//! branch must reach. This computes that point for every branch from the
//! control-flow graph of basic blocks.

use crate::ptx::{Inst, Op};

/// For each instruction index: the reconvergence pc if it is a branch, else
/// usize::MAX. A branch whose paths only meet at the kernel's exit also gets
/// usize::MAX: those lanes never join again.
pub fn reconvergence(insts: &[Inst]) -> Vec<usize> {
    let n = insts.len();
    // leaders: first instruction, branch targets, instructions after a branch or ret
    let mut leader = vec![false; n + 1];
    leader[0] = true;
    for (i, inst) in insts.iter().enumerate() {
        match inst.op {
            Op::Bra => {
                leader[inst.target] = true;
                leader[i + 1] = true;
            }
            Op::Ret => leader[i + 1] = true,
            _ => {}
        }
    }
    let starts: Vec<usize> = (0..n).filter(|&i| leader[i]).collect();
    let nb = starts.len();
    let exit = nb; // virtual exit block
    let block_of = |pc: usize| starts.partition_point(|&s| s <= pc) - 1;
    let end = |b: usize| if b + 1 < nb { starts[b + 1] } else { n };
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for b in 0..nb {
        let last = end(b) - 1;
        let inst = &insts[last];
        let fall = if end(b) < n { block_of(end(b)) } else { exit };
        match inst.op {
            Op::Bra => {
                succ[b].push(block_of(inst.target));
                if inst.guard.is_some() {
                    succ[b].push(fall);
                }
            }
            Op::Ret => {
                succ[b].push(exit);
                if inst.guard.is_some() {
                    succ[b].push(fall);
                }
            }
            _ => succ[b].push(fall),
        }
    }
    // post-dominator sets, by iteration to a fixed point
    let mut pdom: Vec<Vec<bool>> = vec![vec![true; nb + 1]; nb + 1];
    pdom[exit] = vec![false; nb + 1];
    pdom[exit][exit] = true;
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..nb).rev() {
            let mut new = vec![true; nb + 1];
            for &s in &succ[b] {
                for (x, keep) in new.iter_mut().enumerate() {
                    *keep &= pdom[s][x];
                }
            }
            new[b] = true;
            if new != pdom[b] {
                pdom[b] = new;
                changed = true;
            }
        }
    }
    // the immediate post-dominator is the strict post-dominator closest to b:
    // the one whose own set is all of b's strict post-dominators
    let ipdom = |b: usize| -> usize {
        let strict: Vec<usize> = (0..=nb).filter(|&x| x != b && pdom[b][x]).collect();
        *strict
            .iter()
            .find(|&&d| strict.iter().all(|&o| pdom[d][o]))
            .expect("no immediate post-dominator")
    };
    let mut out = vec![usize::MAX; n];
    for (i, inst) in insts.iter().enumerate() {
        if inst.op == Op::Bra && inst.guard.is_some() {
            let d = ipdom(block_of(i));
            out[i] = if d == exit { usize::MAX } else { starts[d] };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::ptx::parse;

    fn kernel(body: &str) -> String {
        format!(".version 8.4\n.target sm_61\n.address_size 64\n.visible .entry k(\n.param .u32 k_p\n)\n{{\n.reg .pred %p<3>;\n.reg .b32 %r<4>;\n{body}\n}}\n")
    }

    #[test]
    fn if_then_meets_after() {
        let src = kernel("setp.eq.s32 %p1, %r1, 0;\n@%p1 bra L1;\nadd.s32 %r2, %r2, 1;\nL1:\nadd.s32 %r3, %r3, 1;\nret;");
        let k = &parse(&src).kernels[0];
        let r = super::reconvergence(&k.insts);
        assert_eq!(r[1], 3); // the add after L1
    }

    #[test]
    fn loop_with_header_after_body() {
        // the layout clang uses: body first, jump to the header, header branches back
        let src = kernel(
            "bra.uni H;\nB:\nadd.s32 %r1, %r1, 1;\nH:\nsetp.lt.s32 %p1, %r1, 10;\n@%p1 bra B;\nadd.s32 %r2, %r2, 1;\nret;",
        );
        let k = &parse(&src).kernels[0];
        let r = super::reconvergence(&k.insts);
        assert_eq!(r[3], 4); // lanes that leave the loop wait at the first instruction after it
    }

    #[test]
    fn early_return_never_meets() {
        let src = kernel("setp.eq.s32 %p1, %r1, 0;\n@%p1 bra E;\nadd.s32 %r2, %r2, 1;\nret;\nE:\nret;");
        let k = &parse(&src).kernels[0];
        assert_eq!(super::reconvergence(&k.insts)[1], usize::MAX);
    }
}
