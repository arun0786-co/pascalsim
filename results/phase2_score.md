| group | rows | mean abs error | median | largest | target | |
|---|---:|---:|---:|---:|---|---|
| cross entropy | 28 | 16.7% | 7.0% | 73.1% |  |  |
| optimizers | 4 | 12.6% | 12.1% | 21.1% |  |  |
| linear layer | 28 | 22.1% | 16.3% | 51.9% |  |  |
| split K sweep | 72 | 28.2% | 26.6% | 94.0% |  |  |
| float4 matmul table | 10 | 20.2% | 17.1% | 50.2% |  |  |

| M x N x K | fastest measured | fastest predicted | measured cost of the predicted choice |
|---|---|---|---:|
| 64x128x784 | 16 parts | 16 parts | +0.0% |
| 64x784x128 | 4 parts | 4 parts | +0.0% |
| 128x128x8192 | 16 parts | 16 parts | +0.0% |
| 256x256x4096 | 4 parts | 16 parts | +11.5% |
| 512x512x512 | 64 x 64 | 4 parts | +14.4% |
| 784x128x64 | 64 x 64 | 64 x 64 2 parts | +5.9% |
| 1024x128x784 | 64 x 64 2 parts | 8 parts | +5.7% |
| 1024x784x128 | 64 x 64 | 128 x 128 | +53.1% |
| 1024x1024x1024 | 4 parts | 64 x 64 | +10.0% |
| 1024x4096x1024 | 128 x 128 | 128 x 128 | +0.0% |
| 2048x2048x2048 | 128 x 128 | 128 x 128 | +0.0% |
| 4096x4096x4096 | 128 x 128 | 128 x 128 | +0.0% |

Same choice for 6 of 12 shapes; following the model costs 2.8% at the median, 53.1% at worst.
