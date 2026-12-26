"""Forest cover, width 1024, 20 epochs (as in v1). Price only on the first layer's activity."""
import sys, time, json, torch, torch.nn.functional as F; sys.path.insert(0, "/home/user/routing/proof")
from net import *
OUT = "/home/user/.cache/models"; D = covtype(); X, y, Xv, yv, Xt, yt = D
def acc(n, X, y):
    with torch.no_grad(): h = torch.cat([F.relu(n.L[0](X[i:i+2000])).gt(0).float().mean(1) for i in range(0, 20000, 2000)]).mean().item(); return 100*sum((n(X[i:i+2000]).argmax(1) == y[i:i+2000]).sum().item() for i in range(0, len(X), 2000))/len(X), 100*h
for lam in [float(v) for v in sys.argv[1:]]:
    torch.manual_seed(0); B, ep, lr = 512, 20, 2e-3; net = Net([54, 1024, 1024, 7], [0, 0]); n = len(X)//B; T = ep*n; it = 0; t0 = time.time(); o = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01); sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=T, pct_start=.15)
    for e in range(ep):
        pm = torch.randperm(len(X))
        for i in range(n):
            j = pm[i*B:(i+1)*B]; L = net.L[0]; h = L(X[j]); l = F.cross_entropy(net.out(F.relu(net.L[1](F.relu(h)))), y[j])
            if lam: l = l+lam*min(1, it/(.3*T))*F.relu(h/L.weight.norm(dim=1).clamp_min(1e-2)).mean()
            o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sc.step(); it += 1
    (v, on), (t, _) = acc(net, Xv, yv), acc(net, Xt, yt); torch.save(dict(w=[1024, 1024], sd=net.state_dict()), f"{OUT}/cov_{lam:g}.pt"); print(f"cov lam {lam:g}: val {v:.2f} test {t:.2f} | layer-1 on {on:.1f}% | {time.time()-t0:.0f}s", flush=True); open(f"{OUT}/cov_runs.jsonl", "a").write(json.dumps(dict(lam=lam, val=v, test=t, on=on))+"\n")
print("COVDONE", flush=True)
