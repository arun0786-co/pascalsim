//! The modelled GPU: an NVIDIA GeForce GTX 1080 Ti (GP102, compute 6.1).
//!
//! Each value says where it comes from. "fitted" values are set from one
//! named README row each (docs/method.md) and frozen before scoring.
//! "unverified" values come from microbenchmark papers or simulator configs
//! for similar chips and could not be checked against a primary source for
//! this exact GPU; docs/unverified.md lists them.

#[derive(Clone, Debug)]
pub struct Config {
    /// core clock. 1582 MHz is the rated boost clock (NVIDIA spec); GPU
    /// Boost 3.0 can run higher, which is a known source of error.
    pub clock_mhz: f64,
    /// 28 SMs (NVIDIA spec: 3584 CUDA cores / 128 per SM)
    pub sms: usize,
    /// 4 warp schedulers per SM, one partition each (Pascal tuning guide)
    pub partitions: usize,
    /// per SM limits (CUDA occupancy calculator, compute 6.1)
    pub max_warps: u32,
    pub max_blocks: u32,
    pub regs: u32,
    pub reg_unit: u32, // registers are given to a warp in units of 256
    pub shared: u32,
    pub shared_unit: u32,

    /// dependent-issue latency of FP32/INT arithmetic (unverified: 6 cycles
    /// is the usual figure for Maxwell/Pascal; Accel-Sim's TITAN X config uses 4)
    pub lat_alu: f64,
    /// special function unit (ex2, rcp): 8 lanes per partition, so a warp
    /// takes 4 cycles to go through (unverified latency)
    pub lat_sfu: f64,
    pub sfu_cycles: f64,
    /// reading a special register such as %tid.x (S2R; unverified)
    pub lat_s2r: f64,
    /// shared memory load-to-use (Accel-Sim TITAN X config: 24; unverified for GP102)
    pub lat_shared: f64,
    /// shuffle (unverified)
    pub lat_shfl: f64,
    /// local memory, cached in L1 (Accel-Sim L1 latency 82; unverified)
    pub lat_local: f64,
    /// barrier release (unverified)
    pub lat_bar: f64,

    /// L2: 2816 KB (11 slices of 256 KB), 16-way, 128-byte lines, 32-byte
    /// sectors. Size from reviews (secondary sources); ways and sectoring
    /// follow Accel-Sim's TITAN X config.
    pub l2_bytes: usize,
    pub l2_ways: usize,
    /// load latency on an L2 hit, from the SM (unverified)
    pub lat_l2: f64,
    /// on a miss: time before the request reaches DRAM, and DRAM latency
    /// after it is served (unverified)
    pub lat_l2_tag: f64,
    pub lat_dram: f64,
    /// sectors fetched from DRAM on a read miss, aligned (1 = only the
    /// missing 32-byte sector; 2 = the 64-byte GDDR5X access; unverified)
    pub dram_fill: u64,
    /// fitted: sustained DRAM bandwidth (relu forward)
    pub dram_gbs: f64,
    /// fitted: L2 bandwidth for sector requests (naive matmul cols, 2048)
    pub l2_gbs: f64,
    /// fitted: cycles per same-address atomic add at L2 (atomic reduction)
    pub atom_cycles: f64,
    /// fitted: time from one launch to the next with no work (cross entropy, batch 64)
    pub launch_us: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            clock_mhz: 1582.0,
            sms: 28,
            partitions: 4,
            max_warps: 64,
            max_blocks: 32,
            regs: 65536,
            reg_unit: 256,
            shared: 96 * 1024,
            shared_unit: 256,
            lat_alu: 6.0,
            lat_sfu: 20.0,
            sfu_cycles: 4.0,
            lat_s2r: 20.0,
            lat_shared: 24.0,
            lat_shfl: 30.0,
            lat_local: 82.0,
            lat_bar: 20.0,
            l2_bytes: 2816 * 1024,
            l2_ways: 16,
            lat_l2: 230.0,
            lat_l2_tag: 100.0,
            lat_dram: 350.0,
            dram_fill: 1,
            dram_gbs: 365.448,   // fitted (results/fit.txt)
            l2_gbs: 1221.5715,   // fitted
            atom_cycles: 2.5833, // fitted
            launch_us: 0.9113,   // fitted
        }
    }
}

impl Config {
    /// Blocks of one kernel that fit on an SM at once.
    pub fn blocks_per_sm(&self, threads: u32, regs_per_thread: u32, shared_bytes: u32) -> u32 {
        let warps = threads.div_ceil(32);
        let regs_per_warp = (regs_per_thread * 32).div_ceil(self.reg_unit) * self.reg_unit;
        let by_regs = if regs_per_thread == 0 { u32::MAX } else { self.regs / (regs_per_warp * warps) };
        let shared = shared_bytes.div_ceil(self.shared_unit) * self.shared_unit;
        let by_shared = if shared == 0 { u32::MAX } else { self.shared / shared };
        self.max_blocks.min(self.max_warps / warps).min(by_regs).min(by_shared)
    }

    pub fn cycles_to_ms(&self, c: f64) -> f64 {
        c / (self.clock_mhz * 1e3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The occupancy column of the README's resources table (truth/occupancy.csv)
    #[test]
    fn occupancy_matches_readme() {
        let c = Config::default();
        assert_eq!(c.blocks_per_sm(1024, 32, 0), 2); // naive rows and cols
        assert_eq!(c.blocks_per_sm(256, 27, 2048), 8); // tiled 16
        assert_eq!(c.blocks_per_sm(1024, 28, 8192), 2); // tiled 32
        assert_eq!(c.blocks_per_sm(512, 64, 4096), 2); // 1d
        assert_eq!(c.blocks_per_sm(256, 120, 8192), 2); // 2d
        assert_eq!(c.blocks_per_sm(512, 68, 4096), 1); // 1d without __launch_bounds__
    }
}
