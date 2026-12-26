# v2: read the most important part first (23 Dec 2026)

**Principle.** Order the calculation from most important to least important. Stop as soon as the unread part cannot change the outcome.
What was read early is the beginning of the real answer, so nothing is thrown away.

## Problems in v1 and what v2 does about them

| Problem in v1 (measured) | v2 |
|---|---|
| Accuracy fell 0.35 to 1.1 points | Only the first layer is priced, and gently. Accuracy is back at the normal network's level |
| Needed special training: on a normal Fashion-MNIST network, 81% of first-layer neurons still had to be computed | The 8-bit check leaves 13% (10.7% are really on). Works on normal networks |
| 83% of its multiplications on CIFAR-10 were guard work or false alarms | The check is the first part of the answer and is reused |
| About 3x the memory (three copies of the weights) | One copy: 0.77x to 1.01x of the normal network |
| Hand-chosen rounding allowances | The check on raw bytes uses exact integers. Only a few float steps remain, with allowances larger than their rounding error |
| No batching | Batches supported |

## The three pieces

**1. Leading digits first** (forms P and D in engine2.c). Each weight is stored as w = s (q + r/65536): q has 8 bits, r has 16 bits, s is one number per neuron.
Together that is 3 bytes instead of 4, precise to 1/2^24 of the neuron's largest weight.

    ceiling = s (q.x) + b + |s r/65536| |x|        first read: q only
    value   = s (q.x + r.x/65536) + b              second read: r, only if ceiling > 0; q.x is reused

**2. Coarse picture first** (form C). A 32x32 cosine transform, as in JPEG, needs no stored matrix and loses nothing. Weights are stored in the same coordinates, sorted by energy.
64 of 3,072 numbers carry 86% of the energy. After each group of coefficients: ceiling = partial sum + sum over unread groups of |weights| |input|.
Normal CIFAR-10 network, first layer: 3,138k multiplications down to 224k, same answer.

**3. Gentle training on the new ceiling** (train2.py, kind "ceil" / "coarse"). Price = positive part of the ceiling, first layer only.
Pricing the plain activation is not enough: it parks neurons just below zero, where the check cannot rule them out (MNIST: 70 on, 223 to finish).
Strength rule: strongest setting whose validation accuracy is at least the mean of three normal networks.

## Results (width 1,024; one core; one input at a time; same session; 3 runs, forest cover 1 run)

| Dataset | Normal: accuracy, time | v1 | v2 on the normal network | v2 with gentle training |
|---|---|---|---|---|
| CIFAR-10 | 51.42%, 363 us | 50.29%, 42 us | 51.42%, 42 us | 51.30%, 22 us |
| Forest cover | 95.34%, 46 us | 95.00%, 13 us | no gain | 95.63%, 7.3 us |
| Fashion-MNIST | 89.51%, 64 us | 89.16%, 41 us | 89.51%, 38 us | 89.52%, 26 us |
| KMNIST | 92.72%, 68 us | 92.14%, 43 us | about the same | 92.81%, 35 us |
| MNIST | 98.58%, 60 us | 98.20%, 23 us | no gain | 98.60%, 46 us |

"Normal" time = skipping zero inputs (faster than computing everything in all five cases).
v2 running v1's own networks: CIFAR-10 42 -> 21, Fashion 41 -> 18, KMNIST 43 -> 22, MNIST 23 -> 12 us. Forest cover 13 -> 16 us (slower).
Batches of 32: CIFAR-10 23 us, Fashion 20, KMNIST 31, MNIST 39, forest cover 7.1. Intel MKL, batches of 256, normal networks: 69, 33, 33, 35, 20 us.
All widths: summary.json. Chart: v2_results.png.

**Exactness** (exact_check.py): 307,200,000 first-layer neurons on all test images, 0 wrongly skipped, 0 predictions changed. Largest output error 1.4e-5 on outputs up to about 50 (float32 rounding).
621 combinations of size, form and batch pass. This test found two real bugs during development (leftover values in padding; batch ranges for widths that are not a multiple of 128).

## Limits
- **Forest cover's gain comes from training plus skipping zeros.** The new checks are not used there: they do not pay in hidden layers whose inputs are mostly zero.
- **MNIST:** small normal networks remain the better choice (512 wide: 98.42% at 18 us).
- **Plain 8-bit rounding is a strong rival when exact answers are not needed:** same accuracy within 0.02 points and a quarter of the memory, but 0 to 46 of 10,000 predictions change. Speed not measured.
- 32-bit only. v1 also had a 64-bit version.
- Two hidden layers, one CPU type (AVX-512 VNNI). Timings on this shared machine drift by 30-50% between sessions, so compare within a session only.
- Forest cover: one run. The first strength rule allowed a 0.1-point drop; it was tightened after it cost about 0.3 test points on MNIST and KMNIST.

## Related work
See prior_art_v2.md. In short: "leading digits first with a guarantee" was published by Suresh et al. (Intel Labs) in 2021, and the coarse-first bound is known in image matching.
Training on the per-input ceiling was not found.

## Files
engine2.c, engine2.py (engine), train2.py, train_all.py, train_cov.py (training), bench2.py (timing), exact_check.py (exactness), chart2.py.
networks/ holds the chosen seed-0 networks. Data and other networks live in /home/user/.cache, which is not kept between sessions.
