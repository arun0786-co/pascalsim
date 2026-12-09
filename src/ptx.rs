//! A parser for the PTX that clang's NVPTX backend emits for the kernels in
//! cuda/kernels.cu. It covers that subset and stops with an error on
//! anything else, so a new instruction can't be skipped silently.
//!
//! Each kernel becomes a flat list of decoded instructions. Registers are
//! numbered, labels become instruction indices, and symbols become offsets:
//! parameters into the parameter buffer, shared variables into the block's
//! shared memory, the local depot into each thread's local memory.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Pred,
    B8,
    B16,
    B32,
    B64,
    U32,
    U64,
    S32,
    S64,
    F32,
}

impl Ty {
    pub fn bytes(self) -> usize {
        match self {
            Ty::Pred => 1,
            Ty::B8 => 1,
            Ty::B16 => 2,
            Ty::B32 | Ty::U32 | Ty::S32 | Ty::F32 => 4,
            Ty::B64 | Ty::U64 | Ty::S64 => 8,
        }
    }
    fn parse(s: &str) -> Option<Ty> {
        Some(match s {
            "pred" => Ty::Pred,
            // signed narrow types would need sign extension on load; none of
            // these kernels use them, so they are rejected rather than half done
            "b8" | "u8" => Ty::B8,
            "b16" | "u16" => Ty::B16,
            "b32" => Ty::B32,
            "b64" => Ty::B64,
            "u32" => Ty::U32,
            "u64" => Ty::U64,
            "s32" => Ty::S32,
            "s64" => Ty::S64,
            "f32" => Ty::F32,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Global,
    Shared,
    Local,
    Param,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sreg {
    TidX,
    TidY,
    TidZ,
    NtidX,
    NtidY,
    NtidZ,
    CtaidX,
    CtaidY,
    CtaidZ,
    NctaidX,
    NctaidY,
    NctaidZ,
}

/// "_" in a vector operand: the value is thrown away
pub const SINK: u32 = u32::MAX;

#[derive(Clone, Debug, PartialEq)]
pub enum Operand {
    Reg(u32),
    Imm(u64),
    Sreg(Sreg),
    /// [base + offset]; base is a register or a constant address
    Addr(Box<Operand>, i64),
    Vec(Vec<u32>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    // unordered: also true if either input is NaN
    Ltu,
    Leu,
    Gtu,
    Geu,
    Equ,
    Neu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rnd {
    Rn,
    Rz,
    Rm,
    Rp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Mov,
    Ld(Space),
    St(Space),
    Cvta,
    Add,
    Sub,
    MulLo,
    MulWide,
    MadLo,
    Shl,
    Shr,
    And,
    Or,
    Xor,
    Not,
    Neg,
    Abs,
    Min,
    Max,
    Setp(Cmp),
    Selp,
    /// conversion; the source type is in Inst::ty2
    Cvt { sat: bool, rnd: Option<Rnd>, int_rnd: bool },
    Fma(Rnd),
    Div,
    /// integer division and remainder (Div is f32 only)
    IDiv,
    Rem,
    Rcp { approx: bool },
    /// sqrt.rn.f32, correctly rounded
    Sqrt,
    Ex2,
    ShflDown,
    ShflBfly,
    ShflUp,
    Bar,
    AtomAdd(Space),
    Bra,
    Ret,
}

#[derive(Clone, Debug)]
pub struct Inst {
    pub guard: Option<(u32, bool)>, // (predicate register, negated)
    pub op: Op,
    pub ty: Ty,
    pub ty2: Ty,
    pub vec: u8, // 1, 2 or 4 for ld/st
    pub ops: Vec<Operand>,
    pub target: usize, // branch target
    pub text: String,
}

#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<(String, usize, usize)>, // name, offset, size
    pub param_bytes: usize,
    pub shared_bytes: usize,
    pub local_bytes: usize,
    pub nregs: usize,
    pub reg_names: Vec<String>,
    pub insts: Vec<Inst>,
    /// reconvergence pc of each branch (see cfg.rs)
    pub reconv: Vec<usize>,
    pub maxntid: Option<u32>,
    pub minnctapersm: Option<u32>,
}

#[derive(Debug)]
pub struct Module {
    pub kernels: Vec<Kernel>,
}

impl Module {
    pub fn kernel(&self, name_part: &str) -> &Kernel {
        let found: Vec<&Kernel> = self.kernels.iter().filter(|k| k.name.contains(name_part)).collect();
        assert!(found.len() == 1, "{} kernels match {name_part:?}", found.len());
        found[0]
    }
}

// ------------------------------------------------------------------ lexer

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Id(String),
    Num(String),
    P(char),
}

fn lex(src: &str) -> Vec<Tok> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let is_id = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'%' || c == b'$';
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
        } else if c.is_ascii_digit() {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.') {
                i += 1;
            }
            out.push(Tok::Num(src[s..i].to_string()));
        } else if is_id(c) {
            let s = i;
            while i < b.len() && is_id(b[i]) {
                i += 1;
            }
            out.push(Tok::Id(src[s..i].to_string()));
        } else {
            out.push(Tok::P(c as char));
            i += 1;
        }
    }
    out
}

fn parse_num(s: &str) -> u64 {
    if let Some(h) = s.strip_prefix("0f").or_else(|| s.strip_prefix("0F")) {
        u32::from_str_radix(h, 16).expect("f32 literal") as u64
    } else if let Some(h) = s.strip_prefix("0d").or_else(|| s.strip_prefix("0D")) {
        u64::from_str_radix(h, 16).expect("f64 literal")
    } else if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(h.trim_end_matches('U'), 16).expect("hex literal")
    } else {
        let t = s.trim_end_matches('U');
        if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
            u64::from_str_radix(b, 2).expect("binary literal")
        } else if t.len() > 1 && t.starts_with('0') {
            u64::from_str_radix(&t[1..], 8).expect("octal literal") // PTX: a leading 0 means octal
        } else {
            t.parse::<u64>().unwrap_or_else(|_| panic!("number {s}"))
        }
    }
}

// ----------------------------------------------------------------- parser

struct P {
    t: Vec<Tok>,
    i: usize,
}

impl P {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn next(&mut self) -> Tok {
        let t = self.t[self.i].clone();
        self.i += 1;
        t
    }
    fn id(&mut self) -> String {
        match self.next() {
            Tok::Id(s) => s,
            t => panic!("expected identifier, got {t:?}"),
        }
    }
    fn num(&mut self) -> u64 {
        match self.next() {
            Tok::Num(s) => parse_num(&s),
            t => panic!("expected number, got {t:?}"),
        }
    }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(&Tok::P(c)) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, c: char) {
        assert!(self.eat(c), "expected {c:?}, got {:?}", self.peek());
    }
    fn is_id(&self, s: &str) -> bool {
        matches!(self.peek(), Some(Tok::Id(x)) if x == s)
    }
    fn skip_to(&mut self, c: char) {
        while !self.eat(c) {
            self.i += 1;
        }
    }
    /// skip a {...} block, nested
    fn skip_block(&mut self) {
        self.expect('{');
        let mut depth = 1;
        while depth > 0 {
            match self.next() {
                Tok::P('{') => depth += 1,
                Tok::P('}') => depth -= 1,
                _ => {}
            }
        }
    }
}

/// .shared/.local declaration: [.align N] .type name[size]  -> (align, name, bytes)
fn var_decl(p: &mut P) -> (usize, String, usize) {
    let mut align = 1;
    if p.is_id(".align") {
        p.next();
        align = p.num() as usize;
    }
    let ty = p.id();
    let elem = Ty::parse(ty.trim_start_matches('.')).unwrap_or_else(|| panic!("type {ty}")).bytes();
    let name = p.id();
    let mut n = 1;
    if p.eat('[') {
        n = p.num() as usize;
        p.expect(']');
    }
    p.expect(';');
    (align.max(elem), name, elem * n)
}

pub fn parse(src: &str) -> Module {
    let mut p = P { t: lex(src), i: 0 };
    let mut module_shared: Vec<(usize, String, usize)> = Vec::new();
    let mut kernels = Vec::new();
    while let Some(t) = p.peek().cloned() {
        match t {
            Tok::Id(s) if s == ".version" || s == ".address_size" => {
                p.next();
                p.next();
            }
            Tok::Id(s) if s == ".target" => {
                p.next();
                p.id();
            }
            Tok::Id(s) if s == ".shared" => {
                p.next();
                module_shared.push(var_decl(&mut p));
            }
            Tok::Id(s) if s == ".visible" || s == ".weak" || s == ".extern" => {
                p.next();
            }
            Tok::Id(s) if s == ".func" => {
                // device functions are all inlined into the kernels; their own copies
                // are never called, so they are skipped
                p.next();
                while !matches!(p.peek(), Some(Tok::P('{')) | Some(Tok::P(';'))) {
                    p.next();
                }
                if p.peek() == Some(&Tok::P('{')) {
                    p.skip_block();
                } else {
                    p.next();
                }
            }
            Tok::Id(s) if s == ".entry" => {
                p.next();
                kernels.push(entry(&mut p, &module_shared));
            }
            t => panic!("unexpected {t:?} at module level"),
        }
    }
    Module { kernels }
}

fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

fn entry(p: &mut P, module_shared: &[(usize, String, usize)]) -> Kernel {
    let name = p.id();
    let mut params = Vec::new();
    let mut off = 0;
    p.expect('(');
    while !p.eat(')') {
        assert!(p.is_id(".param"), "param list: {:?}", p.peek());
        p.next();
        // a struct passed by value: .param .align N .b8 name[size]
        let mut lead_align = None;
        if p.is_id(".align") {
            p.next();
            lead_align = Some(p.num() as usize);
        }
        let ty = p.id();
        let mut size = Ty::parse(ty.trim_start_matches('.')).unwrap_or_else(|| panic!("param type {ty}")).bytes();
        let mut align = lead_align.unwrap_or(size);
        if p.is_id(".ptr") {
            p.next();
        }
        if p.is_id(".align") {
            p.next();
            let a = p.num() as usize;
            if !ty.starts_with(".u64") && !ty.starts_with(".u32") {
                align = a;
            }
        }
        let pname = p.id();
        if p.eat('[') {
            size *= p.num() as usize;
            p.expect(']');
        }
        off = align_up(off, align);
        params.push((pname, off, size));
        off += size;
        p.eat(',');
    }
    let mut maxntid = None;
    let mut minnctapersm = None;
    while !matches!(p.peek(), Some(Tok::P('{'))) {
        let d = p.id();
        match d.as_str() {
            ".maxntid" => {
                maxntid = Some(p.num() as u32);
                while p.eat(',') {
                    p.num();
                }
            }
            ".minnctapersm" => minnctapersm = Some(p.num() as u32),
            _ => panic!("kernel directive {d}"),
        }
    }
    p.expect('{');

    let mut regs: HashMap<String, u32> = HashMap::new();
    let mut reg_names = Vec::new();
    let mut syms: HashMap<String, (Space, usize)> = HashMap::new();
    for (pn, po, _) in &params {
        syms.insert(pn.clone(), (Space::Param, *po));
    }
    let mut shared_bytes = 0;
    let mut local_bytes = 0;
    let add_shared = |syms: &mut HashMap<String, (Space, usize)>, align: usize, n: &str, size: usize, sb: &mut usize| {
        *sb = align_up(*sb, align);
        syms.insert(n.to_string(), (Space::Shared, *sb));
        *sb += size;
    };
    // statements: labels, declarations, instructions (raw until labels are known)
    let mut raw: Vec<(Option<(String, bool)>, String, Vec<Vec<Tok>>)> = Vec::new();
    let mut labels: HashMap<String, usize> = HashMap::new();
    let mut used_syms: Vec<String> = Vec::new();
    loop {
        match p.peek().cloned().expect("eof in kernel") {
            Tok::P('}') => {
                p.next();
                break;
            }
            Tok::Id(s) if s == ".reg" => {
                p.next();
                let _ty = p.id();
                loop {
                    let rn = p.id();
                    if p.eat('<') {
                        let n = p.num();
                        p.expect('>');
                        for k in 0..n {
                            let full = format!("{rn}{k}");
                            regs.insert(full.clone(), reg_names.len() as u32);
                            reg_names.push(full);
                        }
                    } else {
                        regs.insert(rn.clone(), reg_names.len() as u32);
                        reg_names.push(rn);
                    }
                    if !p.eat(',') {
                        break;
                    }
                }
                p.expect(';');
            }
            Tok::Id(s) if s == ".pragma" => {
                // e.g. .pragma "nounroll"; a hint to ptxas, no effect here
                p.skip_to(';');
            }
            Tok::Id(s) if s == ".shared" => {
                p.next();
                let (a, n, sz) = var_decl(p);
                add_shared(&mut syms, a, &n, sz, &mut shared_bytes);
            }
            Tok::Id(s) if s == ".local" => {
                p.next();
                let (a, n, sz) = var_decl(p);
                local_bytes = align_up(local_bytes, a);
                syms.insert(n, (Space::Local, local_bytes));
                local_bytes += sz;
            }
            Tok::Id(s) if matches!(p.t.get(p.i + 1), Some(Tok::P(':'))) => {
                p.next();
                p.next();
                labels.insert(s, raw.len());
            }
            _ => {
                let mut guard = None;
                if p.eat('@') {
                    let neg = p.eat('!');
                    guard = Some((p.id(), neg));
                }
                let opc = p.id();
                let mut operands: Vec<Vec<Tok>> = Vec::new();
                let mut cur = Vec::new();
                let mut depth = 0;
                loop {
                    let t = p.next();
                    match t {
                        Tok::P(';') if depth == 0 => break,
                        Tok::P(',') if depth == 0 => operands.push(std::mem::take(&mut cur)),
                        Tok::P('[') | Tok::P('{') => {
                            depth += 1;
                            cur.push(t)
                        }
                        Tok::P(']') | Tok::P('}') => {
                            depth -= 1;
                            cur.push(t)
                        }
                        Tok::Id(ref s) => {
                            if !s.starts_with('%') && !s.starts_with('$') {
                                used_syms.push(s.clone());
                            }
                            cur.push(t)
                        }
                        _ => cur.push(t),
                    }
                }
                if !cur.is_empty() {
                    operands.push(cur);
                }
                raw.push((guard, opc, operands));
            }
        }
    }
    // module-level shared variables, only those this kernel uses
    for (a, n, sz) in module_shared {
        if used_syms.contains(n) && !syms.contains_key(n) {
            add_shared(&mut syms, *a, n, *sz, &mut shared_bytes);
        }
    }
    let mut insts: Vec<Inst> = raw
        .into_iter()
        .map(|(g, opc, ops)| decode(g, &opc, ops, &regs, &syms, &labels))
        .collect();
    // reorder within basic blocks as ptxas would (schedule.rs);
    // PASCALSIM_NO_SCHED=1 keeps clang's order, to measure the difference
    if std::env::var("PASCALSIM_NO_MERGE").is_err() {
        insts = crate::schedule::merge_shared_loads(insts);
    }
    if std::env::var("PASCALSIM_NO_SCHED").is_err() {
        crate::schedule::schedule(&mut insts);
    }
    let reconv = crate::cfg::reconvergence(&insts);
    Kernel {
        name,
        param_bytes: off,
        params,
        shared_bytes,
        local_bytes,
        nregs: reg_names.len(),
        reg_names,
        insts,
        reconv,
        maxntid,
        minnctapersm,
    }
}

fn sreg(s: &str) -> Option<Sreg> {
    Some(match s {
        "%tid.x" => Sreg::TidX,
        "%tid.y" => Sreg::TidY,
        "%tid.z" => Sreg::TidZ,
        "%ntid.x" => Sreg::NtidX,
        "%ntid.y" => Sreg::NtidY,
        "%ntid.z" => Sreg::NtidZ,
        "%ctaid.x" => Sreg::CtaidX,
        "%ctaid.y" => Sreg::CtaidY,
        "%ctaid.z" => Sreg::CtaidZ,
        "%nctaid.x" => Sreg::NctaidX,
        "%nctaid.y" => Sreg::NctaidY,
        "%nctaid.z" => Sreg::NctaidZ,
        _ => return None,
    })
}

fn operand(toks: &[Tok], regs: &HashMap<String, u32>, syms: &HashMap<String, (Space, usize)>) -> Operand {
    let reg = |s: &str| *regs.get(s).unwrap_or_else(|| panic!("register {s}"));
    match toks {
        [Tok::Id(s)] if s.starts_with('%') => match sreg(s) {
            Some(r) => Operand::Sreg(r),
            None => Operand::Reg(reg(s)),
        },
        [Tok::Id(s)] => {
            let (_, off) = syms.get(s).unwrap_or_else(|| panic!("symbol {s}"));
            Operand::Imm(*off as u64)
        }
        [Tok::Num(n)] => Operand::Imm(parse_num(n)),
        [Tok::P('-'), Tok::Num(n)] => Operand::Imm((parse_num(n) as i64).wrapping_neg() as u64),
        [Tok::P('['), inner @ .., Tok::P(']')] => {
            let base = operand(&inner[..1], regs, syms);
            let off = match &inner[1..] {
                [] => 0,
                [Tok::P('+'), Tok::Num(n)] => parse_num(n) as i64,
                [Tok::P('+'), Tok::P('-'), Tok::Num(n)] | [Tok::P('-'), Tok::Num(n)] => -(parse_num(n) as i64),
                t => panic!("address {t:?}"),
            };
            Operand::Addr(Box::new(base), off)
        }
        [Tok::P('{'), inner @ .., Tok::P('}')] => Operand::Vec(
            inner
                .iter()
                .filter_map(|t| match t {
                    Tok::Id(s) if s == "_" => Some(SINK),
                    Tok::Id(s) => Some(reg(s)),
                    _ => None,
                })
                .collect(),
        ),
        t => panic!("operand {t:?}"),
    }
}

fn cmp(s: &str) -> Cmp {
    match s {
        "eq" => Cmp::Eq,
        "ne" => Cmp::Ne,
        "lt" => Cmp::Lt,
        "le" => Cmp::Le,
        "gt" => Cmp::Gt,
        "ge" => Cmp::Ge,
        "ltu" => Cmp::Ltu,
        "leu" => Cmp::Leu,
        "gtu" => Cmp::Gtu,
        "geu" => Cmp::Geu,
        "equ" => Cmp::Equ,
        "neu" => Cmp::Neu,
        _ => panic!("comparison {s}"),
    }
}

fn space(s: &str) -> Option<Space> {
    Some(match s {
        "global" => Space::Global,
        "shared" => Space::Shared,
        "local" => Space::Local,
        "param" => Space::Param,
        _ => return None,
    })
}

fn rnd(s: &str) -> Option<Rnd> {
    Some(match s {
        "rn" => Rnd::Rn,
        "rz" => Rnd::Rz,
        "rm" => Rnd::Rm,
        "rp" => Rnd::Rp,
        _ => return None,
    })
}

fn decode(
    guard: Option<(String, bool)>,
    opc: &str,
    toks: Vec<Vec<Tok>>,
    regs: &HashMap<String, u32>,
    syms: &HashMap<String, (Space, usize)>,
    labels: &HashMap<String, usize>,
) -> Inst {
    let parts: Vec<&str> = opc.split('.').collect();
    let base = parts[0];
    let mods = &parts[1..];
    let tys: Vec<Ty> = mods.iter().filter_map(|m| Ty::parse(m)).collect();
    let ty = tys.first().copied().unwrap_or(Ty::B32);
    let ty2 = tys.get(1).copied().unwrap_or(ty);
    let has = |m: &str| mods.contains(&m);
    let sp = mods.iter().find_map(|m| space(m));
    let vec = if has("v4") {
        4
    } else if has("v2") {
        2
    } else {
        1
    };
    let r = mods.iter().find_map(|m| rnd(m));
    let op = match base {
        "mov" => Op::Mov,
        "ld" => Op::Ld(sp.expect("ld space")),
        "st" => Op::St(sp.expect("st space")),
        "cvta" => Op::Cvta,
        "add" => Op::Add,
        "sub" => Op::Sub,
        "mul" if has("wide") => Op::MulWide,
        "mul" if has("lo") || ty == Ty::F32 => Op::MulLo,
        "mad" if has("lo") => Op::MadLo,
        "shl" => Op::Shl,
        "shr" => Op::Shr,
        "and" => Op::And,
        "or" => Op::Or,
        "xor" => Op::Xor,
        "not" => Op::Not,
        "neg" => Op::Neg,
        "abs" => Op::Abs,
        "min" => Op::Min,
        "max" => Op::Max,
        "setp" => Op::Setp(cmp(mods[0])),
        "selp" => Op::Selp,
        "cvt" => Op::Cvt { sat: has("sat"), rnd: r, int_rnd: mods.iter().any(|m| matches!(*m, "rni" | "rzi" | "rmi" | "rpi")) },
        "fma" => Op::Fma(r.expect("fma rounding")),
        "div" if ty == Ty::F32 => Op::Div,
        "div" => Op::IDiv,
        "rem" => Op::Rem,
        "rcp" => Op::Rcp { approx: has("approx") },
        "sqrt" if has("rn") => Op::Sqrt,
        "ex2" => Op::Ex2,
        "shfl" if has("down") => Op::ShflDown,
        "shfl" if has("bfly") => Op::ShflBfly,
        "shfl" if has("up") => Op::ShflUp,
        "bar" => Op::Bar,
        "atom" if has("add") => Op::AtomAdd(sp.unwrap_or(Space::Global)),
        "bra" => Op::Bra,
        "ret" | "exit" => Op::Ret,
        _ => panic!("unsupported instruction {opc}"),
    };
    if let Op::Cvt { int_rnd: true, .. } = op {
        panic!("unsupported conversion {opc}");
    }
    let mut target = 0;
    let ops = if op == Op::Bra {
        match &toks[0][..] {
            [Tok::Id(l)] => target = *labels.get(l).unwrap_or_else(|| panic!("label {l}")),
            t => panic!("branch target {t:?}"),
        }
        Vec::new()
    } else {
        toks.iter().map(|t| operand(t, regs, syms)).collect()
    };
    let guard = guard.map(|(g, neg)| (*regs.get(&g).unwrap_or_else(|| panic!("predicate {g}")), neg));
    Inst { guard, op, ty, ty2, vec, ops, target, text: opc.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_committed_ptx() {
        let m = parse(include_str!("../ptx/clang/kernels.ptx"));
        assert_eq!(m.kernels.len(), 42);
        let adam = m.kernel("adamw_step");
        // w, grad, m, v pointers, then AdamConsts (9 floats) and size_t n
        assert_eq!(adam.params.iter().map(|p| (p.1, p.2)).collect::<Vec<_>>(), vec![(0, 8), (8, 8), (16, 8), (24, 8), (32, 36), (72, 8)]);
        let va = m.kernel("vector_add");
        assert_eq!(va.params.len(), 4);
        assert_eq!(va.param_bytes, 28);
        let sh = m.kernel("sum_shuffle");
        assert_eq!(sh.shared_bytes, 128);
        let t32 = m.kernel("matmul_tiledILi32");
        assert_eq!(t32.shared_bytes, 2 * 32 * 32 * 4);
        let d2 = m.kernel("matmul_2dILi128");
        assert_eq!(d2.local_bytes, 0); // unrolled, so acc[8][8] stays in registers
        assert_eq!(d2.shared_bytes, 2 * 128 * 8 * 4);
    }

    #[test]
    fn negative_offsets_and_vectors() {
        let src = ".version 8.4\n.target sm_61\n.address_size 64\n.visible .entry k(\n.param .u64 k_p\n)\n{\n.reg .b32 %r<4>;\n.reg .b64 %rd<2>;\nld.shared.v4.b32 {%r0, %r1, %r2, %r3}, [%rd1+-28];\nret;\n}\n";
        let m = parse(src);
        let i = &m.kernels[0].insts[0];
        assert_eq!(i.vec, 4);
        assert_eq!(i.ops[0], Operand::Vec(vec![0, 1, 2, 3]));
        assert_eq!(i.ops[1], Operand::Addr(Box::new(Operand::Reg(5)), -28));
    }
}
