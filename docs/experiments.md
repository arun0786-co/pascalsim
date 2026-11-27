# Experiments

Every model change made after looking at measured rows, with the numbers before and after. Development runs use the phase1 rows (docs/method.md).

## 1. First run, default constants (2026-11-27)

Defaults from `src/config.rs`, nothing fitted yet. DRAM 360 GB/s, L2 1300 GB/s, 2.6 cycles per atomic, 2.8 us per launch.

| row | measured ms | predicted ms | error |
|---|---:|---:|---:|
| vector add | 0.555 | 0.562 | +1.3% |
| relu forward (calibration) | 0.371 | 0.376 | +1.2% |
| relu backward | 0.741 | 0.749 | +1.1% |
| memcpy (copy kernel) | 0.378 | 0.376 | -0.7% |
| atomic reduction (calibration) | 27.4 | 0.467 | -98.3% |
| shared tree reduction | 0.520 | 0.376 | -27.6% |
| shuffle reduction | 0.191 | 0.193 | +1.1% |
| naive softmax, 65536 x 256 | 20.7 | 5.97 | -71.2% |

The other elementwise rows were within 0.8% to 1.2%.

## 2. Launches wait for their stores and atomics

The atomic reduction finished in 0.47 ms because nothing waited for the atomics: their results are never read, so no warp stalled, and the launch ended while 16.7 million same-address adds were still queued at L2. A launch now ends when its last store or atomic has been taken by L2 (`MemSys::drain`). Atomic reduction: 0.467 -> 27.58 ms (+0.6%, before fitting its constant). No other row changed.

## 3. Review fixes and nvcc-like unrolling

An adversarial review of the functional model (3 reviewers, each finding checked by an agent told to refute it) confirmed 9 defects, none of which changed a test result: subnormal flushing in global `atom.add.f32`, `fma.rn` at the overflow midpoint, the sign of exact zeros under `fma.rm`, signed zeros in `max/min.f32`, octal literals, signed 8/16-bit types, unbounded growth of the reconvergence stack in divergent loops, and clang keeping the 2d matmul's 8 x 8 accumulators in local memory. The last is fixed by compiling with `-mllvm -unroll-threshold=1000`, which makes clang fully unroll the fixed-size loops of the three register-blocked matmuls, as nvcc does (the README's build keeps them in 120 registers with no spills). No other kernel's PTX changed.

## 4. L2 set hashing

The naive softmax showed every L2 access missing (DRAM sectors = L2 sectors) even at 4096 x 4096, whose working set is 512 KB. The set index was `line % sets`, which put the rows of a 4096-wide matrix (16 KB apart) into 11 of 1408 sets. GPUs hash address bits across slices and sets; NVIDIA does not publish the hash, so a mixing hash is used now.

| row | measured ms | before | after |
|---|---:|---:|---:|
| naive softmax 65536 x 256 | 20.7 | -71.2% | -73.1% |
| naive softmax 4096 x 4096 | 3.15 | +99.4% | +13.5% |
| naive softmax 256 x 65536 | 49.0 | +40.3% | -0.1% |

65536 x 256 is still far off. There 57k threads each walk their own row, the working set (7.3 MB) does not fit in L2, and nearly every 4-byte load fetches a new 32-byte sector from DRAM. The model charges those at the streaming DRAM rate. Real GDDR5X is slower for scattered sectors (burst size, row-buffer misses), which a DRAM bank model would capture; there is none here, so this row is a known miss.

## 5. The sampler

Launches longer than 6 waves are simulated until 3 consecutive one-wave windows finish blocks at rates within 1% of each other; the middle blocks are then skipped and charged at that rate, and the last full wave and the partial wave are simulated with their real block ids. Sampled against full simulation:

| row | full ms | sampled ms | difference | wall time, full / sampled |
|---|---:|---:|---:|---:|
| vector add | 0.5622 | 0.5605 | -0.29% | 4.8 s / 0.2 s |
| relu forward | 0.3757 | 0.3784 | +0.73% | 3.8 s / 0.1 s |
| shared tree reduction | 0.3763 | 0.3729 | -0.92% | 17.4 s / 0.9 s |
| block softmax, 65536 x 256 | 0.5518 | 0.5548 | +0.54% | 38.7 s / 1.5 s |

The 512 matmuls have too few waves to sample and run in full.

## 6. ptxas-like scheduling

The launch-overhead calibration row (cross entropy forward, batch 64, 2.8 us measured including the launch) came out at 4.0 us for the kernel alone, so the launch gap would have had to be negative. The kernel's loop, as clang emits it, alternates each load with the `max` that uses it; issued in that order, every load waits for the one before. ptxas reorders machine code so the loads go first. `src/schedule.rs` now does the same to the PTX within each basic block (dependencies kept, so every kernel test still passes). The row went from 6.8 us to 4.7 us with the 2.8 us default gap, leaving about 0.9 us for the gap itself. `PASCALSIM_NO_SCHED=1` turns the pass off.

## 7. Sampling an atomic-bound launch

With the sampler on, the atomic reduction fell to 4.9 ms. Its blocks finish fast, since nothing waits for the atomics, and the time is spent draining 16.7 million adds at L2 at the end; the sampler measured how fast blocks finished, skipped most of them, and their atomics were never charged. Block completions are now timed at the later of the cycle and the memory drain time, so the measured rate is the rate the real bottleneck allows. Sampled and full simulation of the atomic row: 27.5763 and 27.5765 ms.

## 8. Register counts

Occupancy needs registers per thread. ptxas could not be run (see docs/unverified.md), so kernels without a count in the README use an estimate from a liveness analysis of the scheduled PTX, mapped onto ptxas's counts with a straight line fitted to the six README kernels. On those six, the raw estimate was 2% to 37% high and the corrected one is within 8% (in sample). No timing row was used for this.

## 9. Fitted constants

`pascalsim --fit` (results/fit.txt), two rounds, unchanged in the second:

| constant | value | row it was fitted on | that row after |
|---|---:|---|---:|
| launch gap | 0.911 us | cross entropy forward, batch 64 (2.8 us) | +0.0% |
| DRAM bandwidth | 365.4 GB/s | relu forward (0.371 ms) | -0.01% |
| L2 bandwidth | 1221.6 GB/s | naive matmul, cols, 2048 (35.22 ms) | +0.04% |
| cycles per same-address atomic | 2.58 | atomic reduction (27.4 ms) | +0.03% |

365 GB/s is 75.5% of the rated 484 GB/s, the same as the README's own "about 75%".

## 10. Development set with the fitted constants (freeze-1)

`results/dev.txt`, scored by `report/score.py`. Five of six groups meet their targets; the shared tree reduction (-30.5%) does not. 7 of 11 ordering claims come out as measured, short of the 80% target. The misses:

- Tiled T = 32 at 2048 and 4096 (+27% to +32%) and 2d at 4096 (+51%) are too slow. In the model the shared memory unit is busy 89% of the time for tiled T = 32, so they are limited by shared memory passes at one per cycle. At the rated 1582 MHz that limit alone gives about 97 ms for tiled T = 32 at 4096; the GPU took 84 ms. Either the GPU ran faster than its rated clock (GPU Boost), or ptxas merged the uniform `As[ty][k..k+3]` reads into 128-bit loads, or both. Telling these apart needs the real SASS. This is also why T = 32 is predicted slower than T = 16 from 1024 and 2d slower than 1d at 2048, two of the four missed claims.
- Small matmuls (256 to 1024) are 10% to 40% too fast. The README notes that runs at these sizes differed by up to 27%.
- The naive softmax on 65536 x 256 (-82%) and naive rows at 4096 (-29%) miss for the same reason: scattered sectors that do not fit in L2 go to DRAM at the streaming rate (experiment 4).
- The shared tree reduction is 30% too fast for a reason not found yet.

The model was frozen here, as `freeze-1`, before the phase 2 rows were run.
