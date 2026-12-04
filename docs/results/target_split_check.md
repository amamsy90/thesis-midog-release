# Target-domain case split check

Domain: neuroendocrine_tumor. Seed: 42. Produced by `scripts/make_target_split.py` with its default arguments (not edited).

min_mitoses_first default: 0 (0 means the option is off).

Test cases: 30. Pool cases: 25. Test mitoses: 308. Pool mitoses: 331.

Test and pool are disjoint. Every neuroendocrine case is in exactly one of them. Budgets K = 1, 2, 5, 10 are nested inside each draw. No test case is in a budget subset.

| draw | K | cases | mitoses | imposters |
|---|---|---|---|---|
| 0 | 1 | 1 | 4 | 57 |
| 0 | 2 | 2 | 8 | 106 |
| 0 | 5 | 5 | 18 | 226 |
| 0 | 10 | 10 | 69 | 335 |
| 1 | 1 | 1 | 5 | 39 |
| 1 | 2 | 2 | 5 | 57 |
| 1 | 5 | 5 | 27 | 127 |
| 1 | 10 | 10 | 151 | 323 |
| 2 | 1 | 1 | 1 | 6 |
| 2 | 2 | 2 | 5 | 63 |
| 2 | 5 | 5 | 22 | 113 |
| 2 | 10 | 10 | 54 | 255 |
| 3 | 1 | 1 | 0 | 18 |
| 3 | 2 | 2 | 0 | 30 |
| 3 | 5 | 5 | 29 | 91 |
| 3 | 10 | 10 | 207 | 282 |
| 4 | 1 | 1 | 4 | 64 |
| 4 | 2 | 2 | 19 | 82 |
| 4 | 5 | 5 | 87 | 162 |
| 4 | 10 | 10 | 208 | 326 |

Draws where K=1 contains zero mitoses: 3.
Draws where K=2 contains zero mitoses: 3.
