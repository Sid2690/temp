"""
Proof-guarded ReLU network.
Guard for one layer h = W x + b, with orthonormal rows P (r x d), z = P(x-m):
    h_i  <=  (W P')_i z + (W m + b)_i + |w_i left-over| * |x left-over|          (Cauchy-Schwarz on the part P cannot see)
    |x left-over|^2 = |x-m|^2 - |z|^2                                            (Pythagoras: no need to compute the left-over)
Ceiling <= 0  ->  relu(h_i) is exactly 0: skip.   Otherwise compute h_i in full with the ORIGINAL weights. Nothing is approximated.
"""
import gzip, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
def data(root="/tmp/fm"):
    rd = lambda f, o: np.frombuffer(gzip.open(f"{root}/{f}.gz").read(), np.uint8, offset=o)
    X = torch.tensor(rd("train-images-idx3-ubyte", 16).reshape(-1, 784).copy()).float()/255; y = torch.tensor(rd("train-labels-idx1-ubyte", 8).copy()).long()
    Xt = torch.tensor(rd("t10k-images-idx3-ubyte", 16).reshape(-1, 784).copy()).float()/255; yt = torch.tensor(rd("t10k-labels-idx1-ubyte", 8).copy()).long()
    return X[:55000], y[:55000], X[55000:], y[55000:], Xt, yt
def pca(X, r):
    m = X.mean(0); C = (X-m).T@(X-m)/len(X); return torch.linalg.eigh(C.double()+1e-9*torch.eye(len(C)))[1][:, -r:].flip(1).T.float(), m
def covtype():
    Z = np.load("/tmp/cov.npz"); X, y = Z["X"], Z["y"]; g = np.random.default_rng(0).permutation(len(X)); tr, va, te = g[116000:], g[:58000], g[58000:116000]
    m, sd = X[tr, :10].mean(0), X[tr, :10].std(0); X[:, :10] = (X[:, :10]-m)/sd; T = lambda i: (torch.tensor(X[i]), torch.tensor(y[i]))
    return (*T(tr), *T(va), *T(te))
class Net(nn.Module):
    tau = .1
    """widths = [d, h1, h2, ..., classes]; r[l] = guard size of hidden layer l, 0 = no guard (compute the layer normally)."""
    def __init__(s, widths, r):
        super().__init__(); s.L = nn.ModuleList([nn.Linear(a, b) for a, b in zip(widths[:-2], widths[1:-1])]); s.out = nn.Linear(widths[-2], widths[-1]); s.r = list(r); s.G = None
    @torch.no_grad()
    def set_guards(s, X, r=None):
        if r: s.r = list(r)
        s.G = []
        for l, L in enumerate(s.L): s.G.append(pca(X, s.r[l]) if s.r[l] else None); X = torch.relu(L(X))
    def ceiling(s, l, x):
        P, m = s.G[l]; W, b = s.L[l].weight, s.L[l].bias; q = x-m; z = q@P.T; Wp = W@P.T; n2 = (W**2).sum(1)
        rw = (n2-(Wp**2).sum(1)).clamp_min(1e-6).sqrt(); rx = ((q**2).sum(1)-(z**2).sum(1)).clamp_min(1e-4).sqrt()
        return z@Wp.T+(W@m+b)+rx[:, None]*rw
    def forward(s, x, pen=None, kind="ceiling"):
        p = 0.
        for l, L in enumerate(s.L):
            h = L(x)
            if pen:
                u = F.relu((s.ceiling(l, x) if s.r[l] and kind != "l1" else h)/L.weight.norm(dim=1).clamp_min(1e-2))
                # block: one price per block of 16 neurons, so the cheapest way to save is to silence the whole block
                # count: smooth count of what will actually be touched (blocks that survive; nonzero outputs of unguarded layers)
                if kind == "count": g = ((u.view(len(u), -1, 16)**2).mean(2)+1e-8).sqrt() if s.r[l] else u; p = p+pen[l]*(g/(g+s.tau)).mean()
                else: p = p+pen[l]*((u.view(len(u), -1, 16)**2).mean(2)+1e-6).sqrt().mean() if s.r[l] and kind == "block" else p+pen[l]*u.mean()
            x = F.relu(h)
        return (s.out(x), p) if pen else s.out(x)
@torch.no_grad()
def stats(net, X, y, r=None, ref=None):
    if ref is not None: net.set_guards(ref, r)
    K = len(net.L); bk = 0; a, sv, nz = [0]*K, [0]*K, [0]*(K+1); wrong = ok = 0; n = len(X)
    for i in range(0, n, 1000):
        x = X[i:i+1000]
        for l, L in enumerate(net.L):
            h = L(x); a[l] += (h > 0).sum().item(); nz[l] += (x != 0).sum().item()
            if net.r[l]: u = net.ceiling(l, x); sv[l] += (u > 0).sum().item(); wrong += ((u <= 0) & (h > 1e-4)).sum().item(); bk += (u > 0).view(len(u), -1, 16).any(2).float().mean().item()/(n/1000)
            else: sv[l] += h.numel()
            x = F.relu(h)
        nz[K] += (x != 0).sum().item(); ok += (net.out(x).argmax(1) == y[i:i+1000]).sum().item()
    N = [L.out_features for L in net.L]; nz = [v/n for v in nz]; S = [v/n for v in sv]; c = net.out.out_features
    dense = sum(L.weight.numel() for L in net.L)+net.out.weight.numel(); cost = sum(net.r[l]*nz[l]+N[l]*net.r[l]+S[l]*nz[l] for l in range(K))+c*nz[K]
    return dict(acc=ok/n, active=[v/n/m for v, m in zip(a, N)], computed=[v/m for v, m in zip(S, N)], nz=nz, dense=dense, cost=cost, gain=dense/cost, wrong=wrong, blocks=bk)
def show(t, s):
    f = lambda v: "/".join(f"{100*q:.1f}" for q in v)
    print(f"{t} | acc {s['acc']*100:.2f}% | on {f(s['active'])}% | computed {f(s['computed'])}% | mults {s['cost']/1e3:.0f}k of {s['dense']/1e3:.0f}k = {s['gain']:.1f}x fewer | blocks computed {s['blocks']*100:.1f}% | wrong skips {s['wrong']}", flush=True)
