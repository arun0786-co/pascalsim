| group | rows | mean abs error | median | largest | target | |
|---|---:|---:|---:|---:|---|---|
| streaming (vector add, elementwise, memcpy) | 2 | 0.8% | 0.8% | 1.6% | each within 10% | hit |
| silu | 2 | 0.8% | 0.8% | 1.6% | each within 10% | hit |
| transpose | 12 | 21.1% | 11.0% | 55.2% | mean within 20% | miss |
| layer norm and rms norm | 24 | 13.2% | 6.6% | 55.1% | mean within 20% | hit |
| prefix sum | 15 | 12.8% | 9.8% | 47.0% | mean within 25% | hit |

| table | rows | rank correlation | target 0.8 |
|---|---:|---:|---|
| transpose | 12 | 0.82 | hit |
| layer norm | 12 | 0.90 | hit |
| rms norm | 12 | 0.89 | hit |
| prefix sum | 15 | 0.84 | hit |
