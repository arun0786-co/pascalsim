# Method

pascalsim runs the PTX of real CUDA kernels on a model of a GTX 1080 Ti and predicts how long each launch takes. The predictions are compared with times measured on a real 1080 Ti in [macrograd-cuda](https://github.com/arun0786-co/macrograd-cuda). This file fixes the rules of that comparison before any result exists.

## Ground truth

`truth/rows.csv` holds 255 measured numbers parsed from a frozen copy of the macrograd-cuda README (`truth/extract.py`, checked by sha256). Each row keeps its README line, so every number can be traced. Times were measured with CUDA 12.4 (12.9 for register blocking), `nvcc -O3 -arch=native`, as the mean of 100 back-to-back launches after a warmup.

Roles:

- calibration (4 rows): each fits exactly one constant, and is shown but not scored.
  - DRAM bandwidth: relu forward, 2^24 + 7 floats (0.371 ms).
  - L2 bandwidth: naive matmul, columns across the warp, 2048 (487.8 GFLOPS).
  - launch overhead: cross entropy forward, batch 64 (2.8 us).
  - same-address atomic rate: atomic reduction (27.4 ms).
- phase1 (69 rows): vector add, elementwise, reductions, softmax, naive, tiled and register-blocked matmul, the second timing of each matmul at 4096. These were planned as a held-out set, but they were run while the model was being built (the first runs found missing mechanisms, such as launches not waiting for their atomics to finish). So they are a development set: the model was changed after seeing them, and their errors are not an unbiased test. Every change made after seeing them is listed in `docs/experiments.md`.
- phase2 (142 rows): cross entropy, optimizers, linear layer, float4 matmul, split K. These are the test set. They are run once, after the model is frozen under a git tag, with no changes in between, and reported as they come out.
- not_simulated (40 rows): cuBLAS and CUB, which are closed or too large to compile here.

- phase3 (`truth/rows3.csv`, 53 rows so far): kernels added to macrograd-cuda after the phase 1 and 2 snapshot, from a copy of its README at commit b6a8d59 (`truth/extract3.py`, checked by sha256). Batch A is transpose (3 versions, 4 shapes), layer norm and rms norm (forward, `dx`, parameter gradients, 4 shapes each), prefix sum (rows, tiles, backward, 5 shapes) and silu (forward, backward). The model is the one tagged `pre-phase3`, which is the freeze-2 model; the tag was made before any phase 3 row was looked at. Only code that makes the new kernels run is added before the run (`__shfl_up_sync`, the launch sequences), nothing that changes how existing instructions are timed. The times were not read before the run: the extractor prints only ids, and the README prose was read with numbers before a unit masked. The masking let through the low ends of four ranges (tiled transpose "2.1 to" some factor faster than naive, the layer norm parameter gradients at "83 to" some percent of copy speed, rms norm forward "8 to" some percent faster than layer norm's, prefix sum rows at "270 to" some GB/s). The rows are run once, scored, and reported as they come out.

`truth/occupancy.csv` holds the blocks per SM of 6 matmul kernels. The simulator's occupancy must match them exactly.

## Kernels

`cuda/vendor.py` copies the device code of each kernel out of macrograd-cuda byte for byte and records a sha256 per snippet. `cuda/kernels.cu` instantiates the templates with the arguments the host code launches with. The PTX comes from clang's NVPTX backend with NVIDIA's libdevice for math functions. nvcc was used for the measurements, and clang's PTX differs from nvcc's machine code; that difference is a known source of error and is measured where possible.

## Scoring

- Per row: signed error (predicted - measured) / measured.
- Per kernel group: mean and largest absolute error.
- Per table: rank correlation between predicted and measured times.
- Ordering claims from the README, each a hit or a miss: rows slower than cols at every size; T = 16 faster up to 512 and T = 32 from 1024; 2d slowest at 512 or below and faster than 1d from 2048; 1d with 68 registers slower than with 64; online softmax slower than block at 256 columns and faster at 4096 and 65536; shuffle reduction about 2.7 times faster than the shared tree.

Targets, set before any result:

| group | target |
|---|---|
| streaming kernels (vector add, elementwise, memcpy) | within 10% each |
| shuffle reduction | within 10% |
| shared-memory tree reduction | within 25% |
| naive matmul, softmax | mean error 25% or less |
| tiled and register-blocked matmul, 1024 and up | mean error 30% or less |
| ordering claims | at least 80% hit |
| occupancy | exact |

Phase 3 targets, set while the phase 3 run was going and before any of its output was read:

| group | target |
|---|---|
| silu forward and backward (streaming) | within 10% each |
| transpose | mean error 20% or less |
| layer norm and rms norm | mean error 20% or less |
| prefix sum | mean error 25% or less |
| per table, rank correlation of predicted and measured times | 0.8 or more |

Every miss stays in the results with a diagnosis, and every configuration tried goes into `docs/experiments.md` with its numbers.

## Known limits

- The clock the GPU really ran at is unknown. GPU Boost can run a 1080 Ti well above its 1582 MHz rated boost clock. Results are given at 1582 MHz with a band.
- The streaming rows are all within 2% of each other, so holding out several of them is close to holding out one number.
- Small working sets stay in the 2.75 MB L2 between the 100 timed launches, so each launch is simulated after one warm-up launch.
