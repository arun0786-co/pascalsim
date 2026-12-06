//! The memory system below the SMs: coalescing, the L2 cache, DRAM and
//! atomics. Time is in core clock cycles (f64, so bandwidths below one
//! sector per cycle work).
//!
//! L2 and DRAM are bandwidth servers: each has a time when it is next free,
//! and a request starts at the later of its arrival and that time. Requests
//! reach them roughly in time order, because the SMs are stepped together
//! cycle by cycle. This leaves out bank and channel conflicts inside L2 and
//! DRAM; the fitted bandwidths absorb their average effect.

use crate::config::Config;
use crate::func::{MemAccess, WARP};
use std::collections::HashMap;

pub const SECTOR: u64 = 32;
pub const LINE: u64 = 128;

/// The distinct 32-byte sectors a warp access touches, grouped by 128-byte
/// line. Returns (lines, sectors).
pub fn coalesce(acc: &MemAccess, exec: u32) -> (Vec<u64>, Vec<u64>) {
    let mut sectors: Vec<u64> = Vec::with_capacity(WARP);
    for l in 0..WARP {
        if exec >> l & 1 == 1 {
            let a = acc.addr[l];
            let first = a / SECTOR;
            let last = (a + acc.bytes as u64 - 1) / SECTOR;
            for s in first..=last {
                sectors.push(s);
            }
        }
    }
    sectors.sort_unstable();
    sectors.dedup();
    let mut lines: Vec<u64> = sectors.iter().map(|s| s * SECTOR / LINE).collect();
    lines.dedup();
    (lines, sectors)
}

/// Shared memory: 32 banks of 4 bytes. A warp access takes as many passes
/// as the largest number of distinct 4-byte words that fall in one bank;
/// lanes reading the same word share it. Vector accesses (8 or 16 bytes per
/// lane) are split into passes of 16 or 8 lanes first, as on Kepler and
/// later (each half or quarter warp moves 128 bytes).
pub fn bank_passes(acc: &MemAccess, exec: u32) -> u32 {
    let per_lane = acc.bytes.max(4) as usize;
    let group = (128 / per_lane).clamp(1, WARP);
    let mut total = 0;
    for g0 in (0..WARP).step_by(group) {
        let mut words: Vec<u64> = Vec::new();
        for l in g0..g0 + group {
            if exec >> l & 1 == 1 {
                for w in 0..(per_lane / 4) as u64 {
                    words.push(acc.addr[l] / 4 + w);
                }
            }
        }
        if words.is_empty() {
            continue;
        }
        words.sort_unstable();
        words.dedup();
        let mut per_bank = [0u32; 32];
        for w in words {
            per_bank[(w % 32) as usize] += 1;
        }
        total += per_bank.iter().copied().max().unwrap_or(0).max(1);
    }
    total.max(1)
}

#[derive(Clone, Copy, Default)]
struct Line {
    tag: u64,
    valid: u8, // one bit per sector
    dirty: u8,
    used: u64, // for LRU
}

/// Which set a line goes to. GPUs hash the address bits so that strided
/// accesses (rows of a matrix a power of two apart) spread over every slice
/// and set; NVIDIA does not publish the hash, so this uses a strong mixing
/// function, which spreads lines as evenly as a good hash would. Plain
/// `line % sets` put the rows of a 4096-wide matrix into 11 of 1408 sets.
fn set_hash(line: u64) -> u64 {
    let mut x = line.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 32)
}

/// A sectored, set-associative, write-back L2 with LRU replacement.
pub struct L2 {
    sets: usize,
    ways: usize,
    lines: Vec<Line>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
    pub writebacks: u64, // sectors
}

impl L2 {
    pub fn new(bytes: usize, ways: usize) -> L2 {
        let sets = bytes / LINE as usize / ways;
        L2 { sets, ways, lines: vec![Line::default(); sets * ways], clock: 0, hits: 0, misses: 0, writebacks: 0 }
    }

    /// Look up one sector. Returns (hit, dirty sectors written back to DRAM
    /// by an eviction, sectors read from DRAM). A read miss fills the
    /// aligned group of `fill` sectors around it (those not already held).
    pub fn access(&mut self, sector: u64, write: bool, fill: u64) -> (bool, u32, u32) {
        self.clock += 1;
        let line = sector * SECTOR / LINE;
        let bit = 1u8 << (sector % (LINE / SECTOR));
        let group = {
            let f = fill.clamp(1, LINE / SECTOR);
            let first = (sector % (LINE / SECTOR)) / f * f;
            (((1u16 << f) - 1) << first) as u8
        };
        let set = (set_hash(line) % self.sets as u64) as usize;
        let ways = &mut self.lines[set * self.ways..(set + 1) * self.ways];
        if let Some(w) = ways.iter_mut().find(|w| w.valid != 0 && w.tag == line) {
            w.used = self.clock;
            let hit = w.valid & bit != 0;
            let fetched = if hit || write { 0 } else { (group & !w.valid).count_ones() };
            w.valid |= if write { bit } else if hit { 0 } else { group };
            if write {
                w.dirty |= bit;
            }
            if hit {
                self.hits += 1;
            } else {
                self.misses += 1;
            }
            return (hit || write, 0, fetched);
        }
        // miss on the whole line: replace the least recently used way
        let victim = ways.iter_mut().min_by_key(|w| if w.valid == 0 { 0 } else { w.used }).unwrap();
        let wb = victim.dirty.count_ones();
        self.writebacks += wb as u64;
        let valid = if write { bit } else { group };
        *victim = Line { tag: line, valid, dirty: if write { bit } else { 0 }, used: self.clock };
        self.misses += !write as u64;
        // a full-sector write needs no read from DRAM
        (write, wb, if write { 0 } else { valid.count_ones() })
    }
}

/// Everything shared by the SMs.
pub struct MemSys {
    pub l2: L2,
    l2_free: f64,
    dram_free: f64,
    l2_cycles_per_sector: f64,
    dram_cycles_per_sector: f64,
    atom_free: HashMap<u64, f64>,
    cfg: Config,
    pub dram_sectors: u64,
    pub l2_sectors: u64,
    /// when the last store or atomic of this launch is done; the launch
    /// is not over before then
    pub drain: f64,
}

impl MemSys {
    pub fn new(cfg: &Config) -> MemSys {
        let per_cycle = |gbs: f64| gbs * 1e9 / (cfg.clock_mhz * 1e6); // bytes per core cycle
        MemSys {
            l2: L2::new(cfg.l2_bytes, cfg.l2_ways),
            l2_free: 0.0,
            dram_free: 0.0,
            l2_cycles_per_sector: SECTOR as f64 / per_cycle(cfg.l2_gbs),
            dram_cycles_per_sector: SECTOR as f64 / per_cycle(cfg.dram_gbs),
            atom_free: HashMap::new(),
            cfg: cfg.clone(),
            dram_sectors: 0,
            l2_sectors: 0,
            drain: 0.0,
        }
    }

    /// A new launch starts with idle servers but keeps what is in L2.
    pub fn new_launch(&mut self) {
        self.l2_free = 0.0;
        self.dram_free = 0.0;
        self.atom_free.clear();
        self.drain = 0.0;
    }

    fn dram(&mut self, t: f64, sectors: u32) -> f64 {
        let start = t.max(self.dram_free);
        self.dram_free = start + sectors as f64 * self.dram_cycles_per_sector;
        self.dram_sectors += sectors as u64;
        self.dram_free
    }

    /// A sector request reaching L2 at time t. Returns when its data is back
    /// at the SM (loads) or when L2 has taken it (stores).
    pub fn sector(&mut self, t: f64, sector: u64, write: bool) -> f64 {
        let start = t.max(self.l2_free);
        self.l2_free = start + self.l2_cycles_per_sector;
        self.l2_sectors += 1;
        let (hit, wb, fetched) = self.l2.access(sector, write, self.cfg.dram_fill);
        if wb > 0 {
            // write-backs use DRAM bandwidth but nobody waits for them
            self.dram(start, wb);
        }
        if write {
            self.drain = self.drain.max(start + self.l2_cycles_per_sector);
        }
        if hit {
            start + self.cfg.lat_l2
        } else {
            let done = self.dram(start + self.cfg.lat_l2_tag, fetched);
            done + self.cfg.lat_dram
        }
    }

    /// An atomic add at L2: operations on one address are done one at a time.
    pub fn atomic(&mut self, t: f64, addr: u64) -> f64 {
        let ready = self.sector(t, addr / SECTOR, true);
        let f = self.atom_free.entry(addr).or_insert(0.0);
        let start = ready.max(*f);
        *f = start + self.cfg.atom_cycles;
        self.drain = self.drain.max(*f);
        start + self.cfg.atom_cycles
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn acc(addr: impl Fn(usize) -> u64, bytes: u32) -> MemAccess {
        let mut a = MemAccess { bytes, ..Default::default() };
        for l in 0..WARP {
            a.addr[l] = addr(l);
        }
        a
    }

    #[test]
    fn coalescing() {
        // 32 consecutive floats, 128-byte aligned: 1 line, 4 sectors
        let (l, s) = coalesce(&acc(|l| 1024 + 4 * l as u64, 4), u32::MAX);
        assert_eq!((l.len(), s.len()), (1, 4));
        // all lanes on one float: 1 sector
        let (_, s) = coalesce(&acc(|_| 1024, 4), u32::MAX);
        assert_eq!(s.len(), 1);
        // a row apart: 32 lines, 32 sectors
        let (l, s) = coalesce(&acc(|l| 4096 * l as u64, 4), u32::MAX);
        assert_eq!((l.len(), s.len()), (32, 32));
        // float4 per lane: 512 bytes, 4 lines, 16 sectors
        let (l, s) = coalesce(&acc(|l| 16 * l as u64, 16), u32::MAX);
        assert_eq!((l.len(), s.len()), (4, 16));
    }

    #[test]
    fn bank_conflicts() {
        // consecutive words: no conflict
        assert_eq!(bank_passes(&acc(|l| 4 * l as u64, 4), u32::MAX), 1);
        // everyone on one word: broadcast
        assert_eq!(bank_passes(&acc(|_| 64, 4), u32::MAX), 1);
        // stride of 2 words: 2 lanes per bank
        assert_eq!(bank_passes(&acc(|l| 8 * l as u64, 4), u32::MAX), 2);
        // stride 32 words: all in bank 0
        assert_eq!(bank_passes(&acc(|l| 128 * l as u64, 4), u32::MAX), 32);
        // 2d matmul b[] reads: stride 8 words, lanes 0-15 then 16-31 repeat the
        // same 16 columns: 4 distinct words per bank
        assert_eq!(bank_passes(&acc(|l| 4 * ((l % 16) * 8) as u64, 4), u32::MAX), 4);
        // float4, consecutive: 4 passes of 8 lanes, no conflicts within each
        assert_eq!(bank_passes(&acc(|l| 16 * l as u64, 16), u32::MAX), 4);
    }

    #[test]
    fn strided_rows_fit() {
        // 4096 rows 16 KB apart, one line each: 512 KB, well under 2.75 MB
        let mut c = L2::new(2816 * 1024, 16);
        for r in 0..4096u64 {
            c.access(r * 16384 / SECTOR, false, 1);
        }
        let before = c.misses;
        for r in 0..4096u64 {
            c.access(r * 16384 / SECTOR, false, 1);
        }
        assert!(c.misses - before < 41, "{} of 4096 missed again", c.misses - before);
    }

    #[test]
    fn l2_hits_after_fill() {
        let mut c = L2::new(1 << 20, 16);
        assert!(!c.access(10, false, 1).0);
        assert!(c.access(10, false, 1).0);
        assert!(!c.access(11, false, 1).0); // other sector of the same line
        assert!(c.access(12, true, 1).0); // a write never waits for DRAM
    }

    #[test]
    fn fill_of_two_sectors() {
        let mut c = L2::new(1 << 20, 16);
        assert_eq!(c.access(10, false, 2), (false, 0, 2)); // fetches sectors 10 and 11
        assert!(c.access(11, false, 2).0);
        assert_eq!(c.access(9, false, 2), (false, 0, 2)); // 8 and 9, another line
        assert_eq!(c.access(13, false, 2), (false, 0, 2)); // 12 and 13, same line as 8..11
        assert_eq!(c.access(13, false, 1).0, true);
    }
}
