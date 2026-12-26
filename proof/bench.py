"""Export a trained network, run the C engine in float32 and float64 on TEST inputs, compare with the dense network's outputs."""
import sys, json, subprocess, numpy as np, torch
from net import *
def reorder(net, X):
    """Put neurons that tend to survive together next to each other (pure renaming: the function is unchanged)."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    with torch.no_grad():
        for l in range(len(net.L)):
            x = X
            for q in net.L[:l]: x = F.relu(q(x))
            u = ((net.ceiling(l, x) if net.r[l] else net.L[l](x)) > 0).float().numpy(); C = np.nan_to_num(np.corrcoef(u.T+1e-6*np.random.default_rng(0).standard_normal(u.T.shape))); D = np.clip(1-C, 0, 2); i = np.triu_indices(len(D), 1)
            o = torch.tensor(leaves_list(linkage(D[i], "average")).copy()); L = net.L[l]; nx = net.L[l+1] if l+1 < len(net.L) else net.out; L.weight.data = L.weight.data[o]; L.bias.data = L.bias.data[o]; nx.weight.data = nx.weight.data[:, o]; net.set_guards(X)
def export(path, net, X, fn="/tmp/net.bin"):
    f = open(fn, "wb"); np.array([len(net.L)+1, len(X)], np.int32).tofile(f); w64 = lambda t: t.detach().double().numpy()
    for l, L in enumerate([*net.L, net.out]):
        r = net.r[l] if l < len(net.L) else 0; W, b = w64(L.weight), w64(L.bias); np.array([W.shape[1], W.shape[0], r], np.int32).tofile(f); W.tofile(f); b.tofile(f)
        if r:
            P = np.linalg.qr(w64(net.G[l][0]).T)[0].T; m = w64(net.G[l][1])                    # re-orthonormalise in double: the proof needs exact orthonormality
            Wp = W@P.T; rw = np.sqrt(np.maximum((W**2).sum(1)-(Wp**2).sum(1), 0)+1e-12*(W**2).sum(1)); nw = np.linalg.norm(W, axis=1); eps = 3e-6*nw+1e-6*np.abs(b)
            P.tofile(f); m.tofile(f); (P@m).tofile(f); np.concatenate([Wp, (rw*(1+1e-6)+eps)[:, None]], 1).T.copy().tofile(f); (W@m+b+eps).tofile(f)
    X.double().numpy().tofile(f); f.close()
def load(name):
    c = torch.load(f"/tmp/{name}.pt"); D = covtype() if c["data"] == "cov" else data(); n = Net([D[0].shape[1], *c["w"], int(D[1].max())+1], c["r"]); n.load_state_dict(c["sd"]); n.set_guards(D[0][:6000]); return n, D
if __name__ == "__main__":
    for nm in sys.argv[1:]:
        n, D = load(nm); reorder(n, D[0][:3000]); s = stats(n, D[4], D[5]); show(f"[{nm}] TEST", s); export(None, n, D[4][:4000])
        for e in ("/tmp/e32", "/tmp/e64"): print("   ", subprocess.check_output([e, "/tmp/net.bin"]).decode().strip(), flush=True)
