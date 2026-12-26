"""Strongest ordinary baseline available here: PyTorch + Intel MKL, one thread, one-at-a-time and batched, float32 and float64."""
import sys, time, torch, torch.nn.functional as F
from bench import load
def run(n, X, bs):
    n(X[:bs]); best = 1e9
    with torch.inference_mode():
        for _ in range(5):
            t = time.perf_counter(); k = max(1, min(len(X), 2048)//bs) if bs > 1 else 400
            for i in range(k): h = F.relu(F.linear(X[i*bs:(i+1)*bs], n.L[0].weight, n.L[0].bias)); h = F.relu(F.linear(h, n.L[1].weight, n.L[1].bias)); F.linear(h, n.out.weight, n.out.bias)
            best = min(best, (time.perf_counter()-t)/(k*bs))
    return best*1e6
torch.set_num_threads(1)
for nm in sys.argv[1:]:
    n, D = load(nm); X = D[4][:2048]; r = [run(n, X, b) for b in (1, 256)]; n = n.double(); r += [run(n, X.double(), b) for b in (1, 256)]
    print(f"[{nm}] MKL us per input: float32 one-at-a-time {r[0]:.1f}, batch 256 {r[1]:.1f} | float64 one-at-a-time {r[2]:.1f}, batch 256 {r[3]:.1f}", flush=True)
