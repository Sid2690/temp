"""
Exactness test of the v2 engine. Reference: the same network in float64.
1. Random networks with awkward sizes: every storage form, one at a time and in batches.
2. Trained networks: every first-layer neuron on ALL test inputs. "wrongly skipped" = the engine returned 0 although the true value is above rounding size (1e-5).
"""
import sys, json, torch; sys.path[:0] = ["/home/user/routing/v2", "/home/user/routing/proof"]
from bench2 import *
DATA = {}
def small():
    g = np.random.default_rng(0); worst = 0; k = 0
    for d in (20, 52, 54, 100, 784, 1000):
        for n1, n2 in ((128, 256), (320, 64), (1024, 512)):
            W = [(g.standard_normal((a, b)).astype(np.float32)/b**.5, (g.standard_normal(a)*.3-.3).astype(np.float32)) for a, b in ((n1, d), (n2, n1), (9, n2))]; B = (g.integers(0, 256, (77, d))*(g.random((77, d)) < .5)).astype(np.uint8); X = B.astype(np.float32)/255; refs = [X, np.maximum(X@W[0][0].T+W[0][1], 0)]; T = truth(W, B/255.)
            for a in ["Z", "D", "D8"]+(["P"] if d % 4 == 0 else []):
                for b in ("Z", "D", "D16"):
                    n = Net(W, [a, b], refs)
                    for bs in (1, 5, 32): O = n.run(X, B, bs=bs, reps=2)[1]; e = np.abs(O-T).max()/np.abs(T).max(); worst = max(worst, e); k += 1; assert e < 2e-5, (d, n1, n2, a, b, bs, e)
    print(f"random networks: {k} combinations of size, form and batch pass; largest relative error {worst:.1e}", flush=True)
def trained(nm, tag, form, img):
    W = ws(f"{OUT}/{tag}.pt"); B, Xr = DATA[nm]; I = np.eye(len(W[0][1]), dtype=np.float32); n = Net([W[0], (I, np.zeros(len(I), np.float32))], [form], [Xr], img); bad = off = tot = 0; err = big = 0.
    for i in range(0, len(B), 1000):
        b = B[i:i+1000]; O = n.run(b.astype(np.float32)/255, b, bs=32 if i % 2000 else 1, reps=1)[1]; T = np.maximum(b/255.@W[0][0].T.astype(np.float64)+W[0][1], 0); z = O == 0; bad += int((z & (T > 1e-5)).sum()); off += int(z.sum()); tot += O.size; err = max(err, np.abs(O-T).max()); big = max(big, T[z].max())
    del n; f = Net(W, [form, "Z"], [Xr, None], img); O = np.concatenate([f.run(B[i:i+1000].astype(np.float32)/255, B[i:i+1000], reps=1)[1] for i in range(0, len(B), 1000)]); T = np.concatenate([truth(W, B[i:i+1000]/255.) for i in range(0, len(B), 1000)]); r = dict(tag=tag, form=form, neurons=tot, zero=off, wrongly_skipped=bad, largest_true_value_among_zeros=float(big), neuron_err=float(err), out_err=float(np.abs(O-T).max()), out_max=float(np.abs(T).max()), changed=int((O.argmax(1) != T.argmax(1)).sum())); print(r, flush=True); return r
if __name__ == "__main__":
    small(); p = json.load(open(f"{OUT}/v2_pick.json")); A = []
    for nm in ("cifar10", "fashion", "kmnist", "mnist"):
        R = RD.load(nm); DATA.clear(); DATA[nm] = (np.ascontiguousarray(R["Xt"].numpy()).copy(), R["X"][:2000].numpy().astype(np.float32)/255); del R
        for s in range(3):
            for tag in (f"{nm}_n_1024_{s}", f"{nm}_v2{'coarse' if nm == 'cifar10' else 'ceil'}{p[nm]:g}_1024_{s}"):
                for form in (["C", "P"] if nm == "cifar10" else ["P"]): A.append(trained(nm, tag, form, (32, 3) if form == "C" else None))
    print(f"TOTAL neurons checked {sum(a['neurons'] for a in A):,}; returned as zero {sum(a['zero'] for a in A):,}; wrongly skipped {sum(a['wrongly_skipped'] for a in A)}; changed predictions {sum(a['changed'] for a in A)}; largest output error {max(a['out_err'] for a in A):.1e}")
