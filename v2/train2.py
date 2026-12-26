"""
Gentle training for v2. Only the FIRST hidden layer is priced: it is where the time goes, and its active neurons are the second layer's input.
kind "act":    price = positive part of the neuron value itself (the 8-bit check is so tight that value and ceiling almost coincide)
kind "ceil":   price = ceiling of the 8-bit check: value + |input| * (largest weight/127) * sqrt(d/12). Pushes a neuron just far enough below zero to be ruled out
kind "coarse": price = ceiling after the 64 strongest cosine coefficients (for photos, where the coarse-first form is used)
teacher:       optional; also match the output of an ordinary network of the same width
"""
import sys, json, time, numpy as np, torch, torch.nn.functional as F; sys.path.insert(0, "/home/user/routing/proof")
from realdata import load, fl, GNet, evaluate, OUT
from scipy.fft import dct
def dct_rows(X, S, ch, r):
    D1 = dct(np.eye(S), norm="ortho", axis=0); M = np.eye(1) if ch == 1 else np.array([[1, 1, 1], [1, 0, -1], [.5, -1, .5]])/np.sqrt(np.array([[3], [2], [1.5]])); T = torch.tensor(np.kron(M, np.kron(D1, D1))).float()
    m = X.mean(0); return T[(((X-m)@T.T)**2).mean(0).argsort(descending=True)[:r]], m
def train(D, w, lam, kind, seed, teacher=None, ep=10, B=256, lr=2e-3):
    torch.manual_seed(seed); d = D["X"].shape[1]; net = GNet([d, w, w, 10], [0, 0]); n = len(D["X"])//B; T = ep*n; it = 0
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01); sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=T, pct_start=.15); P, m = dct_rows(fl(D["X"][:6000]), 32, 3, 64) if kind == "coarse" else (None, None)
    for e in range(ep):
        pm = torch.randperm(len(D["X"]))
        for i in range(n):
            j = pm[i*B:(i+1)*B]; x = fl(D["X"][j]); L = net.L[0]; h = L(x); q = net.out(F.relu(net.L[1](F.relu(h)))); l = F.cross_entropy(q, D["y"][j])
            if teacher is not None:
                with torch.no_grad(): t = teacher(x)
                l = .5*l+.5*4*F.kl_div(F.log_softmax(q/2, 1), F.softmax(t/2, 1), reduction="batchmean")
            if lam:
                u = h
                if kind == "coarse": W = L.weight; c = x-m; z = c@P.T; A = W@P.T; u = z@A.T+W@m+L.bias+((c**2).sum(1)-(z**2).sum(1)).clamp_min(1e-4).sqrt()[:, None]*((W**2).sum(1)-(A**2).sum(1)).clamp_min(1e-6).sqrt()
                if kind == "ceil": u = h+x.norm(dim=1, keepdim=True)*(L.weight.abs().max(1)[0]/127*(d/12)**.5)
                l = l+lam*min(1, it/(.3*T))*F.relu(u/L.weight.norm(dim=1).clamp_min(1e-2)).mean()
            o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sc.step(); it += 1
    return net
def job(D, nm, w, lam, kind, seed, kd=False):
    t = time.time(); te = None
    if kd: te = GNet([D["X"].shape[1], w, w, 10], [0, 0]); te.load_state_dict(torch.load(f"{OUT}/{nm}_n_{w}_{seed}.pt")["sd"])
    net = train(D, w, lam, kind, seed, te); v, e = evaluate(net, D["Xv"], D["yv"]), evaluate(net, D["Xt"], D["yt"]); tag = f"{nm}_v2{kind}{lam:g}{'kd' if kd else ''}_{w}_{seed}"
    torch.save(dict(w=w, sd=net.state_dict()), f"{OUT}/{tag}.pt"); r = dict(tag=tag, ds=nm, w=w, lam=lam, kind=kind, seed=seed, kd=kd, val=v["acc"], test=e["acc"], on=e["on"], sec=time.time()-t)
    print(f"{tag:32s} val {v['acc']:.2f} test {e['acc']:.2f} | on {e['on'][0]:.1f}/{e['on'][1]:.1f}% | {r['sec']:.0f}s", flush=True); open(f"{OUT}/v2_runs.jsonl", "a").write(json.dumps(r)+"\n"); return r
if __name__ == "__main__":
    for nm in sys.argv[1:]:
        D = load(nm); kind = "coarse" if nm == "cifar10" else "act"
        for lam, kd in ((.003, 0), (.01, 0), (.03, 0), (.01, 1), (.03, 1)): job(D, nm, 1024, lam, kind, 0, bool(kd))
    print("ALLDONE", flush=True)
