| group | rows | mean abs error | median | largest | target | |
|---|---:|---:|---:|---:|---|---|
| streaming (vector add, elementwise, memcpy) | 9 | 1.3% | 0.8% | 3.6% | each within 10% | hit |
| shuffle reduction | 1 | 2.3% | 2.3% | 2.3% | each within 10% | hit |
| shared tree reduction | 1 | 30.5% | 30.5% | 30.5% | each within 25% | miss |
| naive matmul | 14 | 18.6% | 16.7% | 39.4% | mean within 25% | hit |
| softmax | 12 | 15.4% | 8.5% | 82.3% | mean within 25% | hit |
| tiled and blocked matmul, 1024 and up | 16 | 15.6% | 9.3% | 51.1% | mean within 30% | hit |
| matmuls at 4096, second timing (resources table) | 6 | 20.8% | 17.2% | 49.8% |  |  |

| ordering claim | predicted | measured |
|---|---|---|
| naive: rows slower than cols at every size | yes | yes |
| naive rows: lower GFLOPS at 4096 than at 2048 | no | yes |
| tiled: T=16 faster up to 512 | yes | yes |
| tiled: T=32 faster from 1024 | no | yes |
| blocked: 2d slowest at 512 and below | yes | yes |
| blocked: 2d faster than 1d from 2048 | no | yes |
| 1d: 68 registers over 1.5 times slower than 64 | yes | yes |
| softmax: online slower than block at 256 columns | yes | yes |
| softmax: online faster than block on longer rows | yes | yes |
| reduction: shuffle 2.2 to 3.2 times faster than the shared tree | no | yes |
| softmax backward at 256 columns near copy speed (16 vs 8 bytes per value) | yes | yes |

7 of 11 claims come out the same way as the measurements.
