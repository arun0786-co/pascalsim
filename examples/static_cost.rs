//! Static machine-instruction estimate per kernel (sum of timing::cost over
//! the PTX), to compare with the SASS ptxas produced.
use pascalsim::ptx::parse;
use pascalsim::timing::static_cost;

fn main() {
    let m = parse(include_str!("../ptx/clang/kernels.ptx"));
    for k in &m.kernels {
        println!("{} {} {}", static_cost(k), k.insts.len(), k.name);
    }
}
