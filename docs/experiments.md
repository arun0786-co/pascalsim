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

## 11. ptxas registers and shared load merging (freeze-2, after the held-out run)

Made after the held-out rows had been seen, so these numbers are not a held-out result. The held-out result is the one in experiment 10's run (`results/phase2.*`, tag `freeze-1`).

CUDA 12.4 ptxas was run on the committed PTX, in a Linux container, to get register counts (`ptx/clang/registers.csv`) and SASS (`ptx/clang/sass/`). Two changes followed, tagged `freeze-2`:

- Register counts come from ptxas for every kernel the README's resources table does not cover. The estimate had been high for the Small tile linear kernels (77 to 81 against 64 to 72), which cost them a block per SM.
- Shared loads are merged into 128- and then 64-bit loads, by a rule that gives ptxas's count of LDS.128 and LDS.64 for 19 of the 21 kernels with shared loads. In the SASS, tiled T = 32 has 8 LDS.128 and 32 LDS.32 per tile and the 2d kernel 2 LDS.128 and 8 LDS.32, so ptxas does merge the uniform reads. This answers the question left open in experiment 10.

The four fitted constants were refitted and did not change.

| | rows | median error | within 10% | within 25% |
|---|---:|---:|---:|---:|
| development, freeze-1 | 69 | 7.3% | 41 | 54 |
| development, freeze-2 | 69 | 6.9% | 41 | 59 |
| held-out rows, freeze-1 | 142 | 18.0% | 44 | 85 |
| same rows, freeze-2 | 142 | 14.8% | 42 | 102 |

- 2d matmul at 4096: +49.8% to +11.4%. The 4096 linear layers: +48% to +9% forward, +49% to +12% backward.
- Split K: mean error 28.2% to 18.8%, largest 94% to 43%. The predicted fastest layout is the measured fastest for 9 of 12 shapes (was 6); following it costs 0.0% at the median and 9.5% at worst (was 2.8% and 53%).
- Linear layer group: mean 22.1% to 16.6%. Float4 table: 20.2% to 18.2%. Cross entropy and optimizers are unchanged.
- Rows within 10% went from 44 to 42. Large shapes moved from too slow to within 10%, and many small and medium ones (64x128x784, 1024x128x784, 128x128x8192, the 64-row linear layers) moved from within 10% to 13% to 35% too fast. Those rows had been close partly because two errors cancelled: the missing load merging made them slower, and something not yet found makes them faster.
- On the development set the ordering claims stay at 7 of 11, and the shared tree reduction still misses by 30.5%.

Most of the large matmul gap was load merging, not the clock. Tiled T = 32 at 4096 is still +24%, which leaves room for a clock above 1582 MHz but does not show it.

## 12. Why small matmuls are too fast at freeze-2 (no model change)

After freeze-2, many small and medium matmul rows were 13% to 35% too fast (experiment 11). Two causes were tried with `examples/sens.rs`, which reruns chosen rows with one setting changed:

- A longer L2 hit latency. With one or two blocks per SM, each 8-float step along K waits for 4 (64 x 64 tiles) or 8 (128 x 128) global loads in turn, since the kernel loads a tile, waits at a barrier and only then computes. The gap per step was about 140 cycles per load for both tile sizes. Adding 140 cycles to the L2 latency brings the 64 x 128 x 784 split K rows to within 12%. The 1024 x 128 x 784 rows stay 19% to 27% too fast.
- DRAM reads of 64 bytes, as GDDR5X's 16n prefetch on a 32-bit channel would give (from secondary sources; Micron's note could not be fetched). A read miss then fills two sectors of L2. This made almost every row faster, not slower (`dram_fill` in `src/config.rs`, left at 1).

Full output: `results/sens_small_matmuls.txt`.

The longer L2 latency also moves the blocked forward at 64 x 784 -> 128 from +2.9% to +26%, while it moves the fixed forward on the same shape, the same kernel on the same launch, from -21% to -4%. The README times this launch three times: 0.255 ms (linear layer table, line 226), 0.321 ms (split K table, line 304) and 0.332 ms (layer table after split K, line 324). The README says that the first run of the linear layer table "was 10% to 28% slower at the three smaller sizes for both versions, cuBLAS included", and the table holds the second. The later tables match that slower run:

| shape | blocked forward, later / first | blocked backward | cuBLAS forward | cuBLAS backward | model against first (forward, backward) | model against later |
|---|---:|---:|---:|---:|---:|---:|
| 64 x 784 -> 128 | 1.30 | 1.29 | 1.29 | 1.21 | +2.9%, -1.1% | -20.9%, -23.6% |
| 1024 x 784 -> 128 | 1.22 | 1.19 | 1.12 | 1.10 | -9.7%, +1.1% | -26.3%, -14.9% |
| 1024 x 1024 -> 1024 | 1.06 | 1.04 | 1.00 | 1.00 | -13.4%, -6.9% | -18.1%, -10.4% |
| 4096 x 4096 -> 4096 | 1.03 | 1.02 | 1.00 | 0.99 | +11.8%, +14.4% | +9.0%, +12.2% |

cuBLAS did not change between the tables and slowed down by about as much as the blocked kernel, so the difference is in how the GPU ran (most likely its clock in short runs), not in the code. For launches under about 1 ms the README's own repeated times differ by up to 30%, which is more than the model's error against the first table. The model was left as it is: an L2 latency that fits the later tables would make the first table 25% too slow, which only moves the error from one set of measurements to the other.

## 13. Phase 3, batch A (run once, no changes after)

53 rows of kernels added to macrograd-cuda after the phase 1 and 2 snapshot (`docs/method.md`), run once at tag `phase3-run`: the `pre-phase3` model, plus `__shfl_up_sync`, the launch sequences, and ptxas register counts for the new PTX (`ptx/clang/registers3.csv`; the layer norm parameter kernel uses 38, which leaves 6 blocks per SM instead of 8). Targets were committed while the run was going, before any output was read. Output: `results/phase3.txt`, `results/phase3.csv`, `results/phase3_score.md`.

| | rows | median error | within 10% | within 25% |
|---|---:|---:|---:|---:|
| phase 3, batch A | 53 | 9.1% | 31 | 43 |

| group | rows | mean error | median | largest | target |
|---|---:|---:|---:|---:|---|
| silu | 2 | 0.8% | 0.8% | 1.6% | each within 10%: hit |
| transpose | 12 | 21.1% | 11.0% | 55.2% | mean within 20%: miss |
| layer norm and rms norm | 24 | 13.2% | 6.6% | 55.1% | mean within 20%: hit |
| prefix sum | 15 | 12.8% | 9.8% | 47.0% | mean within 25%: hit |

Rank correlation of predicted and measured times: transpose 0.82, layer norm 0.90, rms norm 0.89, prefix sum 0.84, all over the 0.8 target.

The 10 rows off by more than 25%, all too fast:

- Naive transpose, all 4 shapes (-44% to -55%). Each warp writes 32 floats a whole row apart, one 4-byte value into each of 32 sectors. The model counts such a write as a full sector that needs no read from DRAM. A real L2 has to merge a partial sector with what DRAM holds when it writes it back, so these writes cost more DRAM traffic than the model charges. This is the same family of miss as the naive softmax in experiment 10 (scattered 4-byte accesses); not checked.
- Layer norm and rms norm forward and `dx` at 65536 x 256 (-35% to -55%), the only shape where a warp handles a whole row of 256 floats (8 per lane). The same kernels at 16384 x 1024 are within 6%. Not diagnosed.
- Prefix sum, one block per row, on 1 and 16 rows (-47%, -40%). With 1 or 16 blocks on 28 SMs the time is the latency of one block's chain of loads, scans and barriers, 16384 or 1024 tiles in turn, the same kind of launch as the small matmuls in experiment 12. With 64 rows and more the same kernel is within 13%.

Nothing was changed after this run.
