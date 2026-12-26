"""
Same recipe on every dataset. Two hidden layers, 10 epochs, 3 seeds.
Proof strength is picked on validation data (seed 0): the strongest of 0.01 / 0.03 / 0.1 / 0.3 / 1 that stays within 0.5 points of the normal 1024 network.
"""
import sys, os, json, time, gzip, numpy as np, torch, torch.nn.functional as F
from net import Net, pca, show
R = "/home/user/.cache/data"; OUT = "/home/user/.cache/models"; os.makedirs(OUT, exist_ok=True); torch.set_num_threads(2)
def load(nm):
    if nm == "cifar10":
        rd = lambda f: np.fromfile(f"{R}/cifar-10-batches-bin/{f}.bin", np.uint8).reshape(-1, 3073); A = np.concatenate([rd(f"data_batch_{i}") for i in range(1, 6)]); B = rd("test_batch")
        X, y, Xt, yt = A[:, 1:].copy(), A[:, 0].astype(np.int64), B[:, 1:].copy(), B[:, 0].astype(np.int64)
    else:
        rd = lambda f, o: np.frombuffer(gzip.open(f"{R}/{nm}/{f}.gz").read(), np.uint8, offset=o)
        X, Xt = [rd(f"{p}-images-idx3-ubyte", 16).reshape(-1, 784).copy() for p in ("train", "t10k")]; y, yt = [rd(f"{p}-labels-idx1-ubyte", 8).astype(np.int64) for p in ("train", "t10k")]
    X, y, Xt, yt = map(torch.tensor, (X, y, Xt, yt)); n = len(X)-5000
    return dict(X=X[:n], y=y[:n], Xv=X[n:], yv=y[n:], Xt=Xt, yt=yt)
fl = lambda X: X.float()/255
class GNet(Net):
    first = None                                        # the input never changes, so its rotation is computed once
    @torch.no_grad()
    def set_guards(s, X, r=None):
        s.G = []
        for l, L in enumerate(s.L):
            if l == 0 and s.r[0]:
                if s.first is None: s.first = pca(X, s.r[0])
                s.G.append(s.first)
            else: s.G.append(pca(X, s.r[l]) if s.r[l] else None)
            X = torch.relu(L(X))
@torch.no_grad()
def evaluate(net, X, y):
    K = len(net.L); on, sv, nz = [0]*K, [0]*K, [0]*(K+1); ok = wrong = 0; n = len(X); N = [L.out_features for L in net.L]
    for i in range(0, n, 1000):
        x = fl(X[i:i+1000])
        for l, L in enumerate(net.L):
            h = L(x); nz[l] += (x != 0).sum().item(); on[l] += (h > 0).sum().item()
            if net.r[l]: u = net.ceiling(l, x); sv[l] += (u > 0).sum().item(); wrong += ((u <= 0) & (h > 1e-4)).sum().item()
            else: sv[l] += h.numel()
            x = F.relu(h)
        nz[K] += (x != 0).sum().item(); ok += (net.out(x).argmax(1) == y[i:i+1000]).sum().item()
    dense = sum(L.weight.numel() for L in net.L)+net.out.weight.numel(); nz = [v/n for v in nz]
    cost = sum(net.r[l]*nz[l]+N[l]*net.r[l]+sv[l]/n*nz[l] for l in range(K))+net.out.out_features*nz[K]
    return dict(acc=100*ok/n, on=[100*v/n/m for v, m in zip(on, N)], computed=[100*v/n/m for v, m in zip(sv, N)], mults=cost, dense=dense, wrong=wrong)
def train(D, w, lam, seed, ep=10, B=256, lr=2e-3):
    torch.manual_seed(seed); d = D["X"].shape[1]; net = GNet([d, w, w, 10], [32, 32] if lam else [0, 0]); ref = fl(D["X"][:6000]); n = len(D["X"])//B; T = ep*n; it = 0
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01); sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=T, pct_start=.15)
    if lam: net.set_guards(ref)
    for e in range(ep):
        pm = torch.randperm(len(D["X"]))
        for i in range(n):
            j = pm[i*B:(i+1)*B]; x = fl(D["X"][j])
            if lam:
                if it % 100 == 0: net.set_guards(fl(D["X"][torch.randint(len(D["X"]), (3000,))]))
                q, p = net(x, [lam, lam], "block"); l = F.cross_entropy(q, D["y"][j])+min(1, it/(.3*T))*p
            else: l = F.cross_entropy(net(x), D["y"][j])
            o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sc.step(); it += 1
    net.set_guards(ref); return net
if __name__ == "__main__":
    for nm in sys.argv[1:]:
        D = load(nm); log = []
        def go(w, lam, s):
            t = time.time(); net = train(D, w, lam, s); v = evaluate(net, D["Xv"], D["yv"]); e = evaluate(net, D["Xt"], D["yt"]); tag = f"{nm}_{'g%g' % lam if lam else 'n'}_{w}_{s}"
            torch.save(dict(w=w, r=net.r, sd=net.state_dict(), nm=nm), f"{OUT}/{tag}.pt"); r = dict(tag=tag, ds=nm, w=w, lam=lam, seed=s, val=v["acc"], test=e, sec=time.time()-t); log.append(r)
            print(f"{tag:22s} val {v['acc']:.2f} test {e['acc']:.2f} | on {e['on'][0]:.1f}/{e['on'][1]:.1f}% computed {e['computed'][0]:.1f}/{e['computed'][1]:.1f}% | mults {e['mults']/1e3:.0f}k of {e['dense']/1e3:.0f}k | wrong {e['wrong']} | {r['sec']:.0f}s", flush=True); return r
        base = go(1024, 0, 0); c = [go(1024, l, 0) for l in (.01, .03, .1, .3, 1.)]; good = [r for r in c if r["val"] >= base["val"]-.5]; pick = max(good, key=lambda r: r["lam"])["lam"] if good else .01
        print(f"--> {nm}: proof strength {pick} chosen on validation" + ("" if good else " (none met the 0.5 rule; weakest used)"), flush=True)
        for s in (1, 2): go(1024, pick, s); go(1024, 0, s)
        for w in (64, 128, 256, 512):
            for s in range(3): go(w, 0, s)
        json.dump(dict(pick=pick, met=bool(good), runs=log), open(f"{OUT}/{nm}.json", "w"))
    print("ALLDONE", flush=True)
