| Row | Episodes | Held 20 s, no goal | Dropped | Reached a goal, no drop |
|---|---:|---:|---:|---:|
| A packaged reward, iteration 100 (1 training seed, 64 ep.) | 64 | 27 | 8 | 29 |
| A packaged reward, iteration 299 (5 training seeds, 320 ep.) | 320 | 29 | 118 | 173 |
| B + progress reward, iteration 299 (5 training seeds, 320 ep.) | 320 | 19 | 205 | 96 |
| C + asymmetric critic, iteration 299 (5 training seeds, 320 ep.) | 320 | 10 | 226 | 84 |
| Round 2 control C, 39M samples | 320 | 11 | 203 | 106 |
| Round 2 'all' = cylinder v1, 39M | 320 | 5 | 113 | 202 |
| cylinder v2, 147M (GPU) | 320 | 7 | 162 | 151 |
| cylinder v3 = v2 + CPU fine-tune | 320 | 7 | 80 | 233 |
| ball v3 | 320 | 4 | 11 | 305 |
| cube v2 | 320 | 7 | 80 | 233 |
| cylinder v3 | 320 | 1 | 66 | 253 |
