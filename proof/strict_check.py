"""Every proof, every test input, float64: is any neuron the guard called 'off' actually on (h > 0)? Also: same final answers?"""
import sys, torch, torch.nn.functional as F
from bench import load
for nm in sys.argv[1:]:
    n, D = load(nm); X = D[4]; del D; n = n.double(); bad = off = tot = diff = 0; gap = 0.
    n.G = [None if g is None else (torch.linalg.qr(g[0].double().T)[0].T, g[1].double()) for g in n.G]
    with torch.inference_mode():
        for i in range(0, len(X), 1000):
            x = z = X[i:i+1000].double()
            for l, L in enumerate(n.L):
                h = L(x)
                if n.r[l]: u = n.ceiling(l, x); keep = u > 0; bad += (~keep & (h > 0)).sum().item(); off += (~keep).sum().item(); tot += h.numel(); x = F.relu(h)*keep
                else: x = F.relu(h)
            a, b = n.out(x), n(z); gap = max(gap, (a-b).abs().max().item()); diff += (a.argmax(1) != b.argmax(1)).sum().item()
    print(f"[{nm}] {len(X)} test inputs, {tot:,} neurons checked, {off:,} proven off, WRONG PROOFS {bad}, changed predictions {diff}, output gap {gap:.1e}", flush=True)
