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

`src/timing.rs` (`cost`) says how many machine instructions each PTX instruction becomes: 3 XMADs for a 32-bit integer multiply, 2 instructions for 64-bit adds and shifts, about 9 for `div.rn.f32`, 8 for `sqrt.rn.f32`, 20 for 32-bit integer division, 70 for 64-bit, nothing for parameter loads and register moves. Against the SASS ptxas made from this PTX (`ptx/clang/sass/kernels.sass`, `examples/static_cost.rs`), the static count per kernel is within about 20% for most kernels and within 2% to 5% for the large matmuls. It is lower for kernels with IEEE division, square root or 64-bit integer division, whose slow-path subroutines are in the SASS but rarely run; a static count cannot say how often they run.

## Register counts

Six kernels use the counts ptxas gave for the measured nvcc build (README resources table). The others use the counts CUDA 12.4 ptxas gives for this PTX (`ptx/clang/registers.csv`). For the six with both, the two agree within 4 registers except the 2d matmul (nvcc 120, this PTX 103), which gives 2 blocks per SM either way.

## Memory system

- L2: 2816 KB, 16 ways, 128-byte lines, 32-byte sectors, LRU, write-back. The size is from reviews (secondary sources); ways and sectors follow Accel-Sim's TITAN X config. The set index is a mixing hash, since NVIDIA's hash is not published.
- L2 and DRAM are bandwidth servers with one fitted rate each. Bank and channel conflicts, DRAM row-buffer misses and GDDR5X burst size are not modelled. This is why the naive softmax on 65536 x 256, whose 4-byte loads each pull a separate 32-byte sector from DRAM, is predicted 3.7 times too fast.
- DRAM is read one 32-byte sector at a time. GDDR5X moves 64 bytes per access (secondary sources), and whether GP102 fills both sectors of L2 on a miss is not known; `dram_fill = 2` tries it and made rows faster (`docs/experiments.md` entry 12).
- Global loads skip L1, as the Pascal tuning guide says for default builds; none of these kernels uses `__ldg` or `__restrict__`.
- Atomics: each lane's add is a separate operation at L2, done one at a time per address. Whether Pascal merges same-address float atomics within a warp is not known; the fitted rate (27.4 ms for 16.7 million adds) suggests it does not.

## Code differences from the measured build

The README's times come from nvcc. This simulator runs clang's PTX (LLVM 23), with NVIDIA's libdevice for math, PTX 8.4, a higher unroll threshold so the blocked matmuls unroll as they do with nvcc, a correctly rounded `sqrtf` as with nvcc's defaults, and a list scheduler standing in for ptxas's reordering. Shared loads are merged into 64- and 128-bit loads by a rule that reproduces the counts in ptxas's SASS for 19 of the 21 kernels with shared loads (the 1d matmul has one 128-bit load fewer than ptxas). Scheduling is a list scheduler, not ptxas's, and the model still times PTX instructions with a cost table rather than the SASS itself.
