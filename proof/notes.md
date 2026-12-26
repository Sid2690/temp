# Round 3: proof-guarded networks (fast AND machine-precise)

**Idea.** Rotate the input so most of its energy sits in r numbers (z). For each neuron:

    value <= (r-number part) + |weights left over| * |input left over|      <- a guaranteed ceiling
    |input left over|^2 = |input|^2 - |z|^2                                 <- Pythagoras, so nothing extra to compute

Ceiling <= 0 means the ReLU output is exactly 0: skip the neuron. Otherwise compute it from the full original weights.
The rotation is only used to prove; it never produces the answer. Training adds a penalty on the ceiling, so neurons become easy to prove off.

## Forest cover type (581,012 real records, 54 inputs, two hidden layers). Test accuracy; one CPU core; one input at a time; one seed

| Network | Accuracy | Mults | Dense, float32 | Skip zero inputs only | Proof-guarded |
|---|---|---|---|---|---|
| Normal 256 | 92.28% | 81k | 4.8 us | 3.1 us | - |
| Normal 512 | 94.42% | 293k | 13.3 us | 6.3 us | - |
| Normal 1024 | 95.34% | 1,111k | 153 us | 41 us | 66 us (proofs fail) |
| Normal 2048 | 95.23% | 4,319k | 551 us | 183 us | 242 us (proofs fail) |
| **Guarded 1024** | 95.00% | 67k used | 118-137 us | 11.5-12.6 us | **9.3-11.0 us** |
| **Guarded 2048** | 94.64% | 186k used | 566 us | 129 us | **42 us** |

"Dense" on the guarded rows = the same trained network computed in full. 1024 and smaller: 20 epochs. 2048: 12 epochs.

float64: guarded 1024 262-287 -> 22-26 us; guarded 2048 1,179 -> 82 us. Largest output gap to dense: 5.7e-14 on outputs up to 111.
Batched dense (Intel MKL, 256 at once, float32): 512 4.7 us, 1024 15.6 us, 2048 58-61 us per input. The guarded engine is not batched yet.

## Proof check (strict_check.py, float64, all 58,000 test inputs)
Guarded 1024: 47,022,202 neurons proven off, 0 wrong. Guarded 2048: 108,378,107 proven off, 0 wrong. Outputs identical, no prediction changed.

## What did not work
- Guard on a normally trained network: 97-98% of neurons cannot be proven off.
- Ordinary sparse (L1) training: few neurons are on, but the proof still fails for most (Fashion-MNIST: 83%/99.6% still computed at guard size 32).
- Smooth "count" penalty: worse than the block penalty.
- Fashion-MNIST: about 2x fewer mults than the smallest normal network near 89% accuracy, about a tie below that. That task does not need wide networks.

## Limits
ReLU only. Needs its own training (511 s against 330 s for width 1024). One seed. CPU only. Transformers and GPUs not tested.

## Files
net.py (network, ceiling, penalties), train.py, engine.c (C inference), bench.py (speed), traditional.py (MKL baseline), strict_check.py (proof check).
G1024.pt is the trained guarded network. Scripts read models from /tmp/<name>.pt and data from /tmp/cov.npz (built from the UCI covtype file).
Build: gcc -O3 -march=native engine.c -o /tmp/e32 -lm ; add -DF64 and output /tmp/e64 for float64. Needs AVX-512.
Train the main network: python3 train.py --w 1024 1024 --kind block --pen .3 .3 --ep 20 --name G1024
