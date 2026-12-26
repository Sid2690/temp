# Real datasets: results

Chart: realdata_results.png. Two hidden layers, 10 epochs, average of 3 runs, one CPU core, one input at a time.
(Forest cover: 1 run, 20 epochs, from the previous round.)

| Dataset | Our accuracy | Same network, all neurons | Our time | Speedup | Proofs used in |
|---|---|---|---|---|---|
| Forest cover | 95.00% | 129 us | 10.0 us | 13x | layer 2 |
| CIFAR-10 | 50.29% | 491 us | 33.7 us | 14.6x | layer 1 (one run: both) |
| Fashion-MNIST | 89.16% | 215 us | 34.1 us | 6.3x | layer 1 |
| KMNIST | 92.14% | 217 us | 38.1 us | 5.7x | none (skipping zeros was faster) |
| MNIST | 98.20% | 219 us | 18.0 us | 12.1x | none (skipping zeros was faster) |

## Normal networks (accuracy / time in us; the faster of full computation or skipping zero inputs)

| Width | CIFAR-10 | Fashion-MNIST | KMNIST | MNIST | Forest cover |
|---|---|---|---|---|---|
| 64 | 48.33 / 10.9 | 87.38 / 2.6 | 86.95 / 2.7 | 97.19 / 2.3 | - |
| 128 | 49.98 / 25.9 | 88.39 / 5.2 | 89.69 / 5.2 | 97.82 / 4.3 | - |
| 256 | 50.70 / 89.0 | 88.99 / 8.8 | 91.09 / 8.5 | 98.20 / 7.0 | 92.28 / 3.1 |
| 512 | 51.25 / 208 | 89.47 / 20.2 | 92.07 / 20.9 | 98.42 / 15.0 | 94.42 / 6.3 |
| 1024 | 51.42 / 440 | 89.51 / 59.8 | 92.72 / 61.9 | 98.58 / 56.9 | 95.34 / 41.4 |

Batched normal 1024 (Intel MKL, 256 at once): CIFAR-10 63.5, Fashion 28.2, KMNIST 28.6, MNIST 27.5 us per input.

## Exactness (float64, all 10,000 test images, 3 networks per dataset)
111,306,406 neurons proven off with proofs on in both layers: 0 wrong, 0 predictions changed. Largest output gap in the C engine 6.4e-14.

## How settings were chosen
- Proof strength: strongest of 0.01 / 0.03 / 0.1 / 0.3 / 1 within 0.5 points of the normal 1024 network on VALIDATION data (first run).
  Picked: MNIST 0.03, the rest 0.01. On CIFAR-10 none met the rule, so the weakest was used.
- 0.01 and 0.03 were added after the first MNIST validation run showed the original range (0.1 to 1) was too strong.
- Which layers use proofs: whichever ran fastest on TRAINING images.

## Rerun
Data in /home/user/.cache/data, engines /home/user/.cache/e32 and e64 (neither is saved between sessions). Then:
realdata.py, realdata_bench.py, realdata_auto.py (each: mnist fashion kmnist cifar10), realdata_chart.py
