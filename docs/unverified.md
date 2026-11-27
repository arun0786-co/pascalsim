# What is not verified

Everything here could change a prediction and has not been checked against a primary source for the GTX 1080 Ti. The constants are in `src/config.rs` and `src/timing.rs`.

## Clock

The model runs at 1582 MHz, the rated boost clock. GPU Boost 3.0 runs a 1080 Ti above that when power and temperature allow, often near 1.8 to 1.9 GHz, and the clock during the README runs was not logged. Compute-bound rows scale with the clock; rows limited by DRAM do not.

## Latencies

| what | value (core cycles) | source |
|---|---:|---|
| FP32 and integer arithmetic | 6 | usual figure for Maxwell and Pascal; Accel-Sim's TITAN X config uses 4 |
| special function unit (ex2, rcp) | 20, 4 cycles per warp | 8 lanes per partition is from NVIDIA's Pascal material; the latency is a guess |
| special registers (%tid etc.) | 20 | guess |
| shared memory load | 24 | Accel-Sim TITAN X config |
| shuffle | 30 | guess |
| local memory (L1) | 82 | Accel-Sim L1 latency |
| barrier release | 20 | guess |
| L2 hit | 230 | microbenchmark papers report about 200 to 240 for Pascal; not measured on GP102 |
| L2 miss, before DRAM | 100 | guess |
| DRAM, after it is served | 350 | guess; with the 100 above and the L2 path gives a miss of about 450 to 700 |

## Machine instructions per PTX instruction

`src/timing.rs` (`cost`) says how many machine instructions each PTX instruction becomes: 3 XMADs for a 32-bit integer multiply, 2 instructions for 64-bit adds and shifts, about 9 for `div.rn.f32`, 8 for `sqrt.rn.f32`, 20 for 32-bit integer division, 70 for 64-bit, nothing for parameter loads and register moves. These follow how ptxas usually lowers code for sm_61, but they were not checked against the SASS of these kernels: ptxas could not be run here (it is a Linux program and running it in a container was not allowed in this session).

## Register counts

Six kernels use the counts ptxas gave for the measured build (README resources table). The rest use an estimate from a liveness analysis of the PTX, mapped onto ptxas's counts with a straight line fitted to those six (within 8% on them). Kernels under 32 registers are limited by threads, not registers, so the estimate only matters for the linear layer's matmuls. The 64 x 64 tile kernel is estimated at 77 to 81 registers, which gives 2 or 3 blocks per SM; with a 4 x 4 tile per thread, ptxas may well use fewer.

## Memory system

- L2: 2816 KB, 16 ways, 128-byte lines, 32-byte sectors, LRU, write-back. The size is from reviews (secondary sources); ways and sectors follow Accel-Sim's TITAN X config. The set index is a mixing hash, since NVIDIA's hash is not published.
- L2 and DRAM are bandwidth servers with one fitted rate each. Bank and channel conflicts, DRAM row-buffer misses and GDDR5X burst size are not modelled. This is why the naive softmax on 65536 x 256, whose 4-byte loads each pull a separate 32-byte sector from DRAM, is predicted 3.7 times too fast.
- Global loads skip L1, as the Pascal tuning guide says for default builds; none of these kernels uses `__ldg` or `__restrict__`.
- Atomics: each lane's add is a separate operation at L2, done one at a time per address. Whether Pascal merges same-address float atomics within a warp is not known; the fitted rate (27.4 ms for 16.7 million adds) suggests it does not.

## Code differences from the measured build

The README's times come from nvcc. This simulator runs clang's PTX (LLVM 23), with NVIDIA's libdevice for math, PTX 8.4, a higher unroll threshold so the blocked matmuls unroll as they do with nvcc, a correctly rounded `sqrtf` as with nvcc's defaults, and a list scheduler standing in for ptxas's reordering. Unrolling, scheduling and instruction choice still differ from nvcc and ptxas in ways that were not measured.
