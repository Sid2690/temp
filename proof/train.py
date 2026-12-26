import time, argparse, torch, torch.nn.functional as F
from net import *
A = argparse.ArgumentParser(); A.add_argument("--data", default="cov"); A.add_argument("--w", type=int, nargs="+", default=[1024, 1024]); A.add_argument("--pen", type=float, nargs="+"); A.add_argument("--kind", default="ceiling")
A.add_argument("--r", type=int, nargs="+", default=[0, 16]); A.add_argument("--ep", type=int, default=10); A.add_argument("--seed", type=int, default=0); A.add_argument("--name", default="x"); A.add_argument("--B", type=int, default=512); A.add_argument("--tau", type=float, default=.1); A.add_argument("--lr", type=float, default=2e-3); A.add_argument("--wd", type=float, default=.01)
a = A.parse_args(); D = covtype() if a.data == "cov" else data(); X, y, Xv, yv, Xt, yt = D; torch.manual_seed(a.seed); r = a.r; ref = X[:6000]
net = Net([X.shape[1], *a.w, int(y.max())+1], r); net.tau = a.tau; n = len(X)//a.B; T = a.ep*n; o = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd); sc = torch.optim.lr_scheduler.OneCycleLR(o, a.lr, total_steps=T, pct_start=.15); it = 0; t0 = time.time()
for e in range(a.ep):
    pm = torch.randperm(len(X))
    for i in range(n):
        if a.pen and it % 100 == 0: net.set_guards(X[torch.randint(len(X), (3000,))])
        j = pm[i*a.B:(i+1)*a.B]
        if a.pen: q, p = net(X[j], a.pen, a.kind); l = F.cross_entropy(q, y[j])+min(1, it/(.3*T))*p
        else: l = F.cross_entropy(net(X[j]), y[j])
        o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sc.step(); it += 1
    if e == a.ep//2: show(f"  [{a.name}] epoch {e+1} {time.time()-t0:.0f}s", stats(net, Xv[:20000], yv[:20000], r, ref))
torch.save(dict(w=a.w, r=r, sd=net.state_dict(), data=a.data), f"/tmp/{a.name}.pt")
show(f"[{a.name}] {time.time()-t0:.0f}s VAL r={r}", stats(net, Xv, yv, r, ref))
if a.pen:
    for k in (8, 32): q = [k if v else 0 for v in r]; show(f"[{a.name}] VAL r={q}", stats(net, Xv, yv, q, ref))
