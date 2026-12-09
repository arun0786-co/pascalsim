//! Functional execution: what each instruction computes.
//!
//! A warp is 32 lanes with one register file each. Divergence works like
//! pre-Volta hardware: a stack of (pc, reconvergence pc, lanes) entries.
//! When a branch splits the warp, both groups get an entry and run one after
//! the other, and they join again at the branch's immediate post-dominator
//! (cfg.rs). The warp always runs the top entry.
//!
//! Every step returns an `Exec` record (which instruction, which lanes, which
//! addresses), so the timing model can run on top without knowing the
//! semantics.

use crate::ptx::{Cmp, Inst, Kernel, Op, Operand, Rnd, Space, Sreg, Ty, SINK};

pub const WARP: usize = 32;

/// Global memory: one flat byte array. Address 0 is never handed out.
pub struct Global {
    pub mem: Vec<u8>,
}

impl Default for Global {
    fn default() -> Self {
        Self::new()
    }
}

impl Global {
    pub fn new() -> Self {
        Global { mem: vec![0; 256] }
    }
    /// bytes of zeroes, 256-byte aligned like cudaMalloc
    pub fn alloc(&mut self, bytes: usize) -> u64 {
        let base = self.mem.len().div_ceil(256) * 256;
        self.mem.resize(base + bytes.div_ceil(256) * 256, 0);
        base as u64
    }
    pub fn write_f32(&mut self, addr: u64, v: &[f32]) {
        for (i, x) in v.iter().enumerate() {
            let a = addr as usize + 4 * i;
            self.mem[a..a + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    pub fn read_f32(&self, addr: u64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let a = addr as usize + 4 * i;
                f32::from_le_bytes(self.mem[a..a + 4].try_into().unwrap())
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Dim3 {
    pub fn new(x: u32, y: u32, z: u32) -> Dim3 {
        Dim3 { x, y, z }
    }
    pub fn count(self) -> u32 {
        self.x * self.y * self.z
    }
}

/// Kernel parameters, packed the way the PTX declares them.
pub struct Params {
    pub bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Ptr(u64),
    I32(i32),
    U64(u64),
    F32(f32),
    Bool(bool),
    /// a struct passed by value, as its bytes
    Bytes(&'static [u8]),
}

impl Params {
    pub fn pack(k: &Kernel, args: &[Arg]) -> Params {
        assert_eq!(args.len(), k.params.len(), "{}: wrong number of arguments", k.name);
        let mut bytes = vec![0u8; k.param_bytes];
        for ((_, off, size), a) in k.params.iter().zip(args) {
            let v: Vec<u8> = match a {
                Arg::Ptr(p) => p.to_le_bytes().to_vec(),
                Arg::I32(x) => x.to_le_bytes().to_vec(),
                Arg::F32(x) => x.to_le_bytes().to_vec(),
                Arg::U64(x) => x.to_le_bytes().to_vec(),
                Arg::Bool(b) => vec![*b as u8],
                Arg::Bytes(b) => b.to_vec(),
            };
            assert_eq!(v.len(), *size, "{}: argument size", k.name);
            bytes[*off..off + size].copy_from_slice(&v);
        }
        Params { bytes }
    }
}

/// A memory access by the lanes of one instruction.
#[derive(Clone, Debug, Default)]
pub struct MemAccess {
    pub space: Option<Space>,
    pub store: bool,
    pub atomic: bool,
    pub bytes: u32, // per lane
    pub addr: [u64; WARP],
}

/// What one step of a warp did.
#[derive(Clone, Debug, Default)]
pub struct Exec {
    pub pc: usize,
    pub active: u32, // lanes at this pc
    pub exec: u32,   // of those, lanes whose guard was true
    pub mem: Option<MemAccess>,
    pub barrier: bool,
    pub done: bool, // the warp has no live lanes left
}

#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub pc: usize,
    pub rpc: usize,
    pub mask: u32,
}

pub struct Warp {
    pub regs: Vec<[u64; WARP]>,
    pub stack: Vec<Entry>,
    pub live: u32,
    pub tid: [Dim3; WARP],
    pub local: Vec<Vec<u8>>,
    pub at_barrier: bool,
}

/// What a block shares: its shared memory and launch geometry.
pub struct BlockCtx<'a> {
    pub shared: Vec<u8>,
    pub ctaid: Dim3,
    pub ntid: Dim3,
    pub nctaid: Dim3,
    pub params: &'a Params,
}

impl Warp {
    /// Warp `w` of a block of `ntid` threads.
    pub fn new(k: &Kernel, ntid: Dim3, w: u32) -> Warp {
        let mut tid = [Dim3::default(); WARP];
        let mut live = 0u32;
        for (l, t) in tid.iter_mut().enumerate() {
            let flat = w * WARP as u32 + l as u32;
            if flat < ntid.count() {
                live |= 1 << l;
                *t = Dim3::new(flat % ntid.x, (flat / ntid.x) % ntid.y, flat / (ntid.x * ntid.y));
            }
        }
        Warp {
            regs: vec![[0; WARP]; k.nregs],
            stack: vec![Entry { pc: 0, rpc: usize::MAX, mask: live }],
            live,
            tid,
            local: if k.local_bytes > 0 { vec![vec![0; k.local_bytes]; WARP] } else { Vec::new() },
            at_barrier: false,
        }
    }

    pub fn done(&self) -> bool {
        self.live == 0
    }


    /// The pc and lanes the next step will run. Pops entries that have
    /// reached their reconvergence point or have no live lanes left.
    pub fn next_pc(&mut self) -> Option<(usize, u32)> {
        while let Some(top) = self.stack.last() {
            let m = top.mask & self.live;
            if m == 0 || top.pc == top.rpc {
                self.stack.pop();
                continue;
            }
            return Some((top.pc, m));
        }
        None
    }

    /// The warp waiting at a barrier moves past it.
    pub fn release_barrier(&mut self) {
        self.next_pc().expect("released a finished warp");
        self.stack.last_mut().unwrap().pc += 1;
        self.at_barrier = false;
    }

    fn val(&self, o: &Operand, l: usize, b: &BlockCtx) -> u64 {
        match o {
            Operand::Reg(r) => self.regs[*r as usize][l],
            Operand::Imm(v) => *v,
            Operand::Sreg(s) => (match s {
                Sreg::TidX => self.tid[l].x,
                Sreg::TidY => self.tid[l].y,
                Sreg::TidZ => self.tid[l].z,
                Sreg::NtidX => b.ntid.x,
                Sreg::NtidY => b.ntid.y,
                Sreg::NtidZ => b.ntid.z,
                Sreg::CtaidX => b.ctaid.x,
                Sreg::CtaidY => b.ctaid.y,
                Sreg::CtaidZ => b.ctaid.z,
                Sreg::NctaidX => b.nctaid.x,
                Sreg::NctaidY => b.nctaid.y,
                Sreg::NctaidZ => b.nctaid.z,
            }) as u64,
            o => panic!("not a value operand: {o:?}"),
        }
    }

    fn addr(&self, o: &Operand, l: usize, b: &BlockCtx) -> u64 {
        match o {
            Operand::Addr(base, off) => self.val(base, l, b).wrapping_add(*off as u64),
            o => panic!("not an address: {o:?}"),
        }
    }

    fn set(&mut self, o: &Operand, l: usize, v: u64, ty: Ty) {
        match o {
            Operand::Reg(r) => self.regs[*r as usize][l] = mask_ty(v, ty),
            o => panic!("not a destination: {o:?}"),
        }
    }

    /// Run one instruction for the lanes at the lowest pc.
    pub fn step(&mut self, k: &Kernel, b: &mut BlockCtx, g: &mut Global) -> Exec {
        let Some((pc, active)) = self.next_pc() else {
            return Exec { done: true, ..Default::default() };
        };
        let inst = &k.insts[pc];
        let mut exec = active;
        if let Some((p, neg)) = inst.guard {
            exec = 0;
            for l in 0..WARP {
                if active >> l & 1 == 1 && ((self.regs[p as usize][l] != 0) != neg) {
                    exec |= 1 << l;
                }
            }
        }
        let mut out = Exec { pc, active, exec, ..Default::default() };
        let lanes = |m: u32| (0..WARP).filter(move |l| m >> l & 1 == 1);

        match inst.op {
            Op::Bar => {
                // waits until the block releases it; guarded barriers don't occur here
                assert_eq!(exec, active, "guarded bar.sync");
                self.at_barrier = true;
                out.barrier = true;
                return out;
            }
            Op::Bra => {
                let taken = exec;
                let fall = active & !exec;
                let top = self.stack.last_mut().unwrap();
                if fall == 0 {
                    top.pc = inst.target;
                } else if taken == 0 {
                    top.pc = pc + 1;
                } else {
                    // split: this entry waits at the reconvergence point while the
                    // two groups run, the taken one first
                    let rpc = k.reconv[pc];
                    if rpc == top.rpc {
                        // the entry below already waits at rpc for these lanes, so
                        // this one is not needed (keeps divergent loops at depth 2)
                        self.stack.pop();
                    } else {
                        top.pc = rpc;
                    }
                    if pc + 1 != rpc {
                        self.stack.push(Entry { pc: pc + 1, rpc, mask: fall });
                    }
                    if inst.target != rpc {
                        self.stack.push(Entry { pc: inst.target, rpc, mask: taken });
                    }
                }
                return out;
            }
            Op::Ret => {
                self.live &= !exec;
                if self.live != 0 {
                    self.stack.last_mut().unwrap().pc = pc + 1;
                }
                out.done = self.live == 0;
                return out;
            }
            Op::ShflDown | Op::ShflBfly | Op::ShflUp => {
                // d, a, b (delta or lane mask), c (clamp), membermask
                let src: Vec<u64> = (0..WARP).map(|l| self.val(&inst.ops[1], l, b)).collect();
                for l in lanes(exec) {
                    let x = self.val(&inst.ops[2], l, b) as usize;
                    let c = self.val(&inst.ops[3], l, b) as usize & 31;
                    // up: lanes below the delta keep their own value (clamp 0)
                    let j = match inst.op {
                        Op::ShflDown => l + x,
                        Op::ShflUp => if x > l { l } else { l - x },
                        _ => l ^ x,
                    };
                    let j = if j > c && inst.op != Op::ShflUp { l } else { j };
                    self.set(&inst.ops[0], l, src[j], Ty::B32);
                }
            }
            Op::Ld(space) | Op::St(space) => {
                let store = matches!(inst.op, Op::St(_));
                let (data, ad) = if store { (&inst.ops[1], &inst.ops[0]) } else { (&inst.ops[0], &inst.ops[1]) };
                let w = inst.ty.bytes();
                let n = inst.vec as usize;
                let mut acc = MemAccess { space: Some(space), store, bytes: (w * n) as u32, ..Default::default() };
                for l in lanes(exec) {
                    let a = self.addr(ad, l, b);
                    acc.addr[l] = a;
                    for e in 0..n {
                        let ea = a + (e * w) as u64;
                        let reg = match data {
                            Operand::Vec(rs) => rs[e],
                            Operand::Reg(r) => *r,
                            Operand::Imm(v) if store => {
                                self.mem_write(space, ea, w, *v, l, b, g);
                                continue;
                            }
                            o => panic!("ld/st data {o:?}"),
                        };
                        if store {
                            let v = self.regs[reg as usize][l];
                            self.mem_write(space, ea, w, v, l, b, g);
                        } else if reg != SINK {
                            self.regs[reg as usize][l] = self.mem_read(space, ea, w, l, b, g);
                        }
                    }
                }
                if space != Space::Param {
                    out.mem = Some(acc);
                }
            }
            Op::AtomAdd(space) => {
                let mut acc = MemAccess { space: Some(space), atomic: true, bytes: 4, ..Default::default() };
                // lanes in order; the real order is unspecified
                for l in lanes(exec) {
                    let a = self.addr(&inst.ops[1], l, b);
                    acc.addr[l] = a;
                    let old = self.mem_read(space, a, 4, l, b, g);
                    let v = self.val(&inst.ops[2], l, b);
                    let new = match inst.ty {
                        // atom.add.f32 flushes subnormal inputs and results on global
                        // memory, not on shared (PTX ISA, atom)
                        Ty::F32 if space == Space::Global => f32_bits(ftz(round_sum(ftz(f32_of(old)) as f64, ftz(f32_of(v)) as f64, Rnd::Rn))),
                        Ty::F32 => f32_bits(round_sum(f32_of(old) as f64, f32_of(v) as f64, Rnd::Rn)),
                        _ => (old as u32).wrapping_add(v as u32) as u64,
                    };
                    self.mem_write(space, a, 4, new, l, b, g);
                    self.set(&inst.ops[0], l, old, Ty::B32);
                }
                out.mem = Some(acc);
            }
            _ => {
                for l in lanes(exec) {
                    self.alu(inst, l, b);
                }
            }
        }
        self.stack.last_mut().unwrap().pc = pc + 1;
        out
    }

    fn mem_read(&self, space: Space, a: u64, w: usize, l: usize, b: &BlockCtx, g: &Global) -> u64 {
        let a = a as usize;
        let src: &[u8] = match space {
            Space::Global => &g.mem,
            Space::Shared => &b.shared,
            Space::Local => &self.local[l],
            Space::Param => &b.params.bytes,
        };
        assert!(a + w <= src.len(), "{space:?} read out of bounds at {a:#x}");
        let mut buf = [0u8; 8];
        buf[..w].copy_from_slice(&src[a..a + w]);
        u64::from_le_bytes(buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn mem_write(&mut self, space: Space, a: u64, w: usize, v: u64, l: usize, b: &mut BlockCtx, g: &mut Global) {
        let a = a as usize;
        let dst: &mut [u8] = match space {
            Space::Global => &mut g.mem,
            Space::Shared => &mut b.shared,
            Space::Local => &mut self.local[l],
            Space::Param => panic!("store to param"),
        };
        assert!(a + w <= dst.len(), "{space:?} write out of bounds at {a:#x}");
        dst[a..a + w].copy_from_slice(&v.to_le_bytes()[..w]);
    }

    fn alu(&mut self, i: &Inst, l: usize, b: &BlockCtx) {
        let v = |n: usize| self.val(&i.ops[n], l, b);
        let ty = i.ty;
        let f = |n: usize| f32_of(self.val(&i.ops[n], l, b));
        let r: u64 = match i.op {
            Op::Mov => match (&i.ops[0], &i.ops[1]) {
                (Operand::Vec(rs), src) => {
                    // unpack a 64-bit value into two 32-bit registers
                    let x = self.val(src, l, b);
                    for (k, reg) in rs.iter().enumerate() {
                        if *reg != SINK {
                            self.regs[*reg as usize][l] = (x >> (32 * k)) & 0xffff_ffff;
                        }
                    }
                    return;
                }
                (_, Operand::Vec(rs)) => rs.iter().rev().fold(0, |acc, r| (acc << 32) | (self.regs[*r as usize][l] & 0xffff_ffff)),
                _ => v(1),
            },
            Op::Cvta => v(1),
            Op::Add if ty == Ty::F32 => f32_bits(round_sum(f(1) as f64, f(2) as f64, Rnd::Rn)),
            Op::Sub if ty == Ty::F32 => f32_bits(round_sum(f(1) as f64, -(f(2) as f64), Rnd::Rn)),
            Op::MulLo if ty == Ty::F32 => f32_bits(round_exact(f(1) as f64 * f(2) as f64, 0.0, Rnd::Rn)),
            Op::Add => v(1).wrapping_add(v(2)),
            Op::Sub => v(1).wrapping_sub(v(2)),
            Op::MulLo => v(1).wrapping_mul(v(2)),
            Op::MadLo => v(1).wrapping_mul(v(2)).wrapping_add(v(3)),
            Op::MulWide => match ty {
                Ty::S32 => ((v(1) as u32 as i32 as i64) * (v(2) as u32 as i32 as i64)) as u64,
                Ty::U32 => (v(1) as u32 as u64) * (v(2) as u32 as u64),
                _ => panic!("mul.wide.{ty:?}"),
            },
            Op::Shl => {
                let s = v(2) as u32;
                if s >= 8 * ty.bytes() as u32 { 0 } else { v(1) << s }
            }
            Op::Shr => {
                let s = (v(2) as u32).min(8 * ty.bytes() as u32 - 1);
                match ty {
                    Ty::S32 => ((v(1) as u32 as i32) >> s) as u32 as u64,
                    Ty::S64 => ((v(1) as i64) >> s) as u64,
                    _ if v(2) as u32 >= 8 * ty.bytes() as u32 => 0,
                    _ => mask_ty(v(1), ty) >> s,
                }
            }
            Op::And => v(1) & v(2),
            Op::Or => v(1) | v(2),
            Op::Xor => v(1) ^ v(2),
            Op::Not if ty == Ty::Pred => (v(1) == 0) as u64,
            Op::Not => !v(1),
            Op::Neg if ty == Ty::F32 => v(1) ^ 0x8000_0000,
            Op::Neg => v(1).wrapping_neg(),
            Op::Abs if ty == Ty::F32 => v(1) & 0x7fff_ffff,
            Op::Abs => (v(1) as u32 as i32).unsigned_abs() as u64,
            Op::Max if ty == Ty::F32 => fminmax(f(1), f(2), true),
            Op::Min if ty == Ty::F32 => fminmax(f(1), f(2), false),
            Op::Max => match ty {
                Ty::S32 => (v(1) as u32 as i32).max(v(2) as u32 as i32) as u32 as u64,
                _ => mask_ty(v(1), ty).max(mask_ty(v(2), ty)),
            },
            Op::Min => match ty {
                Ty::S32 => (v(1) as u32 as i32).min(v(2) as u32 as i32) as u32 as u64,
                _ => mask_ty(v(1), ty).min(mask_ty(v(2), ty)),
            },
            Op::Setp(c) => setp(c, ty, v(1), v(2)) as u64,
            Op::Selp => {
                if v(3) != 0 { v(1) } else { v(2) }
            }
            Op::Cvt { sat, .. } => cvt(i.ty, i.ty2, v(1), sat),
            Op::Fma(rnd) => {
                // a*b is exact in f64; the sum is rounded once
                f32_bits(round_sum(f(1) as f64 * f(2) as f64, f(3) as f64, rnd))
            }
            Op::Div => f32_bits(f(1) / f(2)),
            Op::IDiv | Op::Rem => {
                let (a, b) = (v(1), v(2));
                let div = i.op == Op::IDiv;
                match ty {
                    // division by zero gives an unspecified value on the GPU; these
                    // kernels never divide by zero, so stop instead of guessing
                    _ if mask_ty(b, ty) == 0 => panic!("integer division by zero"),
                    Ty::S32 => {
                        let (x, y) = (a as u32 as i32, b as u32 as i32);
                        (if div { x.wrapping_div(y) } else { x.wrapping_rem(y) }) as u32 as u64
                    }
                    Ty::S64 => (if div { (a as i64).wrapping_div(b as i64) } else { (a as i64).wrapping_rem(b as i64) }) as u64,
                    _ => {
                        let (x, y) = (mask_ty(a, ty), mask_ty(b, ty));
                        if div { x / y } else { x % y }
                    }
                }
            }
            Op::Rcp { approx } => {
                let x = if approx { ftz(f(1)) } else { f(1) };
                let y = 1.0 / x;
                f32_bits(if approx { ftz(y) } else { y })
            }
            Op::Ex2 => f32_bits(ftz(ftz(f(1)).exp2())),
            Op::Sqrt => f32_bits(f(1).sqrt()),
            op => panic!("alu: {op:?}"),
        };
        let dty = match i.op {
            Op::Setp(_) => Ty::Pred,
            Op::MulWide => Ty::B64,
            _ => ty,
        };
        self.set(&i.ops[0], l, r, dty);
    }
}

fn mask_ty(v: u64, ty: Ty) -> u64 {
    match ty.bytes() {
        1 if ty == Ty::Pred => (v != 0) as u64,
        1 => v & 0xff,
        2 => v & 0xffff,
        4 => v & 0xffff_ffff,
        _ => v,
    }
}

pub fn f32_of(v: u64) -> f32 {
    f32::from_bits(v as u32)
}

pub fn f32_bits(x: f32) -> u64 {
    x.to_bits() as u64
}

/// max.f32/min.f32: a NaN input gives the other input, two NaNs the
/// canonical NaN, and -0 counts as less than +0.
fn fminmax(a: f32, b: f32, max: bool) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0x7fff_ffff;
    }
    if a.is_nan() {
        return f32_bits(b);
    }
    if b.is_nan() {
        return f32_bits(a);
    }
    if a == b {
        // equal, possibly +0 and -0
        let neg = if max { a.is_sign_negative() && b.is_sign_negative() } else { a.is_sign_negative() || b.is_sign_negative() };
        return f32_bits(if neg { -a.abs() } else { a.abs() });
    }
    f32_bits(if (a > b) == max { a } else { b })
}

fn ftz(x: f32) -> f32 {
    if x.is_subnormal() { 0.0f32.copysign(x) } else { x }
}

/// Round a + b to f32 with one rounding. a and b are f64 values that hold
/// f32 inputs (or an exact f32 product), so their sum is s + e exactly.
fn round_sum(a: f64, b: f64, rnd: Rnd) -> f32 {
    let s = a + b;
    if s == 0.0 {
        // an exact zero: e is 0 too. IEEE gives -0 for x + (-x) only when
        // rounding down, and for (-0) + (-0) always
        let neg = if a == 0.0 && b == 0.0 { a.is_sign_negative() && b.is_sign_negative() } else { rnd == Rnd::Rm };
        return if neg || (rnd == Rnd::Rm && (a.is_sign_negative() || b.is_sign_negative())) { -0.0 } else { 0.0 };
    }
    // two-sum: the rounding error of s, exactly
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    round_exact(s, e, rnd)
}

/// Round the exact value s + e (|e| below half an ulp of s in f64) to f32.
fn round_exact(s: f64, e: f64, rnd: Rnd) -> f32 {
    if !s.is_finite() {
        return s as f32;
    }
    let r = s as f32; // nearest, ties to even, from s alone
    let rf = r as f64;
    // where the true value lies relative to r: -1 below, 0 equal, 1 above
    let side = if s > rf || (s == rf && e > 0.0) {
        1
    } else if s < rf || (s == rf && e < 0.0) {
        -1
    } else {
        0
    };
    match rnd {
        Rnd::Rn => {
            // s exactly halfway between two floats: e decides
            if side != 0 {
                let other = if side > 0 { r.next_up() } else { r.next_down() };
                // inf stands for 2^128 here, so the overflow midpoint works too
                let big = |x: f32| if x.is_infinite() { 2f64.powi(128).copysign(x as f64) } else { x as f64 };
                let mid = (big(r) + big(other)) / 2.0;
                if s == mid && e != 0.0 {
                    return if (e > 0.0) == (other > r) { other } else { r };
                }
            }
            r
        }
        Rnd::Rz => {
            // r is further from zero than the true value: step back toward zero
            if (r > 0.0 && side < 0) || (r < 0.0 && side > 0) { r.next_up_toward_zero() } else { r }
        }
        Rnd::Rm => {
            if side < 0 { r.next_down() } else { r }
        }
        Rnd::Rp => {
            if side > 0 { r.next_up() } else { r }
        }
    }
}

trait TowardZero {
    fn next_up_toward_zero(self) -> Self;
}

impl TowardZero for f32 {
    fn next_up_toward_zero(self) -> f32 {
        if self > 0.0 { self.next_down() } else { self.next_up() }
    }
}

fn setp(c: Cmp, ty: Ty, a: u64, b: u64) -> bool {
    use std::cmp::Ordering::*;
    if ty == Ty::F32 {
        let (x, y) = (f32_of(a), f32_of(b));
        let nan = x.is_nan() || y.is_nan();
        return match c {
            Cmp::Eq => !nan && x == y,
            Cmp::Ne => !nan && x != y,
            Cmp::Lt => !nan && x < y,
            Cmp::Le => !nan && x <= y,
            Cmp::Gt => !nan && x > y,
            Cmp::Ge => !nan && x >= y,
            Cmp::Equ => nan || x == y,
            Cmp::Neu => nan || x != y,
            Cmp::Ltu => nan || x < y,
            Cmp::Leu => nan || x <= y,
            Cmp::Gtu => nan || x > y,
            Cmp::Geu => nan || x >= y,
        };
    }
    let o = match ty {
        Ty::S32 => (a as u32 as i32).cmp(&(b as u32 as i32)),
        Ty::S64 => (a as i64).cmp(&(b as i64)),
        _ => mask_ty(a, ty).cmp(&mask_ty(b, ty)),
    };
    match c {
        Cmp::Eq => o == Equal,
        Cmp::Ne => o != Equal,
        Cmp::Lt => o == Less,
        Cmp::Le => o != Greater,
        Cmp::Gt => o == Greater,
        Cmp::Ge => o != Less,
        _ => panic!("unordered comparison on integers"),
    }
}

fn cvt(dst: Ty, src: Ty, v: u64, sat: bool) -> u64 {
    match (dst, src) {
        (Ty::F32, Ty::F32) => {
            let x = f32_of(v);
            let x = if sat { if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) } } else { x };
            f32_bits(x)
        }
        (Ty::F32, Ty::S32) => f32_bits(v as u32 as i32 as f32), // cvt.rn: nearest
        (Ty::F32, Ty::U32) => f32_bits(v as u32 as f32),
        (Ty::U64, Ty::U32) | (Ty::B64, Ty::U32) => v & 0xffff_ffff,
        (Ty::S64, Ty::S32) => v as u32 as i32 as i64 as u64,
        (Ty::U32, Ty::U64) | (Ty::S32, Ty::S64) | (Ty::U32, Ty::S64) => v & 0xffff_ffff,
        _ => panic!("cvt.{dst:?}.{src:?}"),
    }
}

/// Run a whole launch, block by block, with no timing. Returns the number
/// of warp instructions executed.
pub fn run(k: &Kernel, grid: Dim3, block: Dim3, params: &Params, g: &mut Global) -> u64 {
    let mut count = 0;
    let nwarps = block.count().div_ceil(WARP as u32);
    for bz in 0..grid.z {
        for by in 0..grid.y {
            for bx in 0..grid.x {
                let mut ctx = BlockCtx {
                    shared: vec![0; k.shared_bytes],
                    ctaid: Dim3::new(bx, by, bz),
                    ntid: block,
                    nctaid: grid,
                    params,
                };
                let mut warps: Vec<Warp> = (0..nwarps).map(|w| Warp::new(k, block, w)).collect();
                loop {
                    let mut progressed = false;
                    for w in warps.iter_mut() {
                        while !w.done() && !w.at_barrier {
                            w.step(k, &mut ctx, g);
                            count += 1;
                            progressed = true;
                        }
                    }
                    if warps.iter().all(|w| w.done()) {
                        break;
                    }
                    // every live warp waits at the barrier: let them all go
                    if warps.iter().all(|w| w.done() || w.at_barrier) {
                        for w in warps.iter_mut().filter(|w| !w.done()) {
                            w.release_barrier();
                        }
                    } else {
                        assert!(progressed, "deadlock");
                    }
                }
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_modes() {
        // 1 + 2^-30 rounds to 1 nearest and down, to the next float up
        let tiny = (2.0f64).powi(-30);
        assert_eq!(round_sum(1.0, tiny, Rnd::Rn), 1.0);
        assert_eq!(round_sum(1.0, tiny, Rnd::Rm), 1.0);
        assert_eq!(round_sum(1.0, tiny, Rnd::Rp), 1.0f32.next_up());
        assert_eq!(round_sum(-1.0, -tiny, Rnd::Rm), (-1.0f32).next_down());
        assert_eq!(round_sum(-1.0, -tiny, Rnd::Rz), -1.0);
        // exactly halfway between 1 and the next float: ties to even, unless
        // the error term breaks the tie
        let half = (2.0f64).powi(-24);
        assert_eq!(round_exact(1.0 + half, 0.0, Rnd::Rn), 1.0);
        assert_eq!(round_exact(1.0 + half, 1e-30, Rnd::Rn), 1.0f32.next_up());
        // just below the overflow midpoint: FLT_MAX, not inf
        let mid = 2f64.powi(128) - 2f64.powi(103);
        assert_eq!(round_sum(mid, -2f64.powi(-149), Rnd::Rn), f32::MAX);
        assert_eq!(round_sum(-mid, 2f64.powi(-149), Rnd::Rn), -f32::MAX);
        // exact zeros: -0 only when rounding down, or for -0 + -0
        assert!(round_sum(1.0, -1.0, Rnd::Rm).is_sign_negative());
        assert!(round_sum(1.0, -1.0, Rnd::Rn).is_sign_positive());
        assert!(round_sum(-0.0, -0.0, Rnd::Rn).is_sign_negative());
        assert!(round_sum(-0.0, 0.0, Rnd::Rn).is_sign_positive());
        // max/min on signed zeros and NaN
        assert_eq!(fminmax(0.0, -0.0, true), 0);
        assert_eq!(fminmax(0.0, -0.0, false), 0x8000_0000);
        assert_eq!(fminmax(f32::NAN, 2.0, true), f32_bits(2.0));
    }

    #[test]
    fn fma_is_fused() {
        // a*b + c with one rounding, against f64 mul_add (exact here)
        // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24: the 2^-24 is lost if a*b is rounded first
        let a = 1.0f32 + 2f32.powi(-12);
        let c = -(1.0f32 + 2f32.powi(-11));
        assert_eq!(a * a + c, 0.0);
        assert_eq!(round_sum(a as f64 * a as f64, c as f64, Rnd::Rn), 2f32.powi(-24));
    }
}
