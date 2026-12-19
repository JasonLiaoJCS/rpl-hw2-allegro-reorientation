# hands2d detection rates

Frames after the first 4 s of each clip. 'raw' = MediaPipe returned a hand; 'ok' = the chosen
hand also passes the palm-span plausibility check; 'ball visible' = the ball colour blob was found.
Hand takes = A*, B*, D*, E*, F*, C3, C4 (calibration clips C0a/C0b/C1/C2 excluded).

| camera | frames | raw | ok | ok (ball visible) |
|---|---:|---:|---:|---:|
| cam1 | 97192 | 24.0% | 23.9% | 21.6% |
| cam2 | 98219 | 99.9% | 99.9% | 100.0% |
| cam3 | 96061 | 99.2% | 99.2% | 99.4% |

| take type | cam1 | cam2 | cam3 |
|---|---:|---:|---:|
| A1 | 7.1% | 100.0% | 100.0% |
| A2 | 5.1% | 100.0% | 99.7% |
| A3 | 53.4% | 100.0% | 96.9% |
| A4 | 6.6% | 100.0% | 98.8% |
| A5 | 0.0% | 100.0% | 100.0% |
| B1 | 10.0% | 100.0% | 99.2% |
| B2 | 48.8% | 100.0% | 99.8% |
| C0a | 63.0% | 71.0% | 50.6% |
| C0b | 86.8% | 97.7% | 100.0% |
| C1 | 0.7% | 100.0% | 100.0% |
| C2 | 75.5% | 68.5% | 90.3% |
| C3 | 100.0% | 100.0% | 100.0% |
| C4 | 0.0% | 100.0% | 100.0% |
| D1 | 1.3% | 100.0% | 98.0% |
| D2 | 3.2% | 100.0% | 100.0% |
| D3 | 7.8% | 100.0% | 100.0% |
| D4 | 0.4% | 100.0% | 100.0% |
| E1 | 13.3% | 100.0% | 99.7% |
| E2 | 33.4% | 99.6% | 99.7% |
| E3 | 35.3% | 98.9% | 96.6% |
| E4 | 63.9% | 99.7% | 99.2% |
| F1 | 40.3% | 99.9% | 100.0% |
