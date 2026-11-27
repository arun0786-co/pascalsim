//! Registers per thread for every kernel (README count or estimate), and
//! the blocks per SM that gives at 256 threads.
use pascalsim::bench::regs_for;
use pascalsim::config::Config;
use pascalsim::ptx::parse;

fn main() {
    let m = parse(include_str!("../ptx/clang/kernels.ptx"));
    let c = Config::default();
    for k in &m.kernels {
        let r = regs_for(k);
        let blocks = c.blocks_per_sm(256, r, k.shared_bytes as u32);
        println!("{r:4} regs {:6} B shared {blocks:2} blocks/SM at 256 threads  {}", k.shared_bytes, k.name);
    }
}
