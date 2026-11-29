| group | rows | mean abs error | median | largest | target | |
|---|---:|---:|---:|---:|---|---|
| cross entropy | 28 | 16.6% | 7.0% | 73.1% |  |  |
| optimizers | 4 | 12.6% | 12.1% | 21.1% |  |  |
| linear layer | 28 | 16.6% | 14.7% | 33.7% |  |  |
| split K sweep | 72 | 18.8% | 16.0% | 43.3% |  |  |
| float4 matmul table | 10 | 18.2% | 20.8% | 28.9% |  |  |

| M x N x K | fastest measured | fastest predicted | measured cost of the predicted choice |
|---|---|---|---:|
| 64x128x784 | 16 parts | 16 parts | +0.0% |
| 64x784x128 | 4 parts | 4 parts | +0.0% |
| 128x128x8192 | 16 parts | 16 parts | +0.0% |
| 256x256x4096 | 4 parts | 4 parts | +0.0% |
| 512x512x512 | 64 x 64 | 64 x 64 | +0.0% |
| 784x128x64 | 64 x 64 | 64 x 64 2 parts | +5.9% |
| 1024x128x784 | 64 x 64 2 parts | 64 x 64 2 parts | +0.0% |
| 1024x784x128 | 64 x 64 | 64 x 64 | +0.0% |
| 1024x1024x1024 | 4 parts | 4 parts | +0.0% |
| 1024x4096x1024 | 128 x 128 | 64 x 64 | +9.5% |
| 2048x2048x2048 | 128 x 128 | 64 x 64 | +6.2% |
| 4096x4096x4096 | 128 x 128 | 128 x 128 | +0.0% |

Same choice for 9 of 12 shapes; following the model costs 0.0% at the median, 9.5% at worst.
