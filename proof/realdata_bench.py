"""Time every saved network on real TEST images: one core, one image at a time (C engine), plus Intel MKL in batches of 256. Also a strict float64 proof check."""
import sys, json, subprocess, time, numpy as np, torch, torch.nn.functional as F
from realdata import *
import bench
def reorder(net, X):                                    # rename hidden neurons so ones that work together sit together; function unchanged
    from scipy.cluster.hierarchy import linkage, leaves_list
    with torch.no_grad():
        for l in range(len(net.L)):
            x = X
            for q in net.L[:l]: x = F.relu(q(x))
            u = ((net.ceiling(l, x) if net.r[l] else net.L[l](x)) > 0).float().numpy(); C = np.nan_to_num(np.corrcoef(u.T+1e-6*np.random.default_rng(0).standard_normal(u.T.shape))); d = np.clip(1-C, 0, 2)
            o = torch.tensor(leaves_list(linkage(d[np.triu_indices(len(d), 1)], "average")).copy()); L = net.L[l]; nx = net.L[l+1] if l+1 < len(net.L) else net.out
            L.weight.data = L.weight.data[o]; L.bias.data = L.bias.data[o]; nx.weight.data = nx.weight.data[:, o]; net.set_guards(X)
def strict(net, X):
    n = net.double(); n.G = [None if g is None else (torch.linalg.qr(g[0].double().T)[0].T, g[1].double()) for g in n.G]; bad = off = diff = 0; gap = 0.
    with torch.inference_mode():
        for i in range(0, len(X), 1000):
            z = x = X[i:i+1000].double()/255
            for l, L in enumerate(n.L):
                h = L(x); k = n.ceiling(l, x) > 0; bad += (~k & (h > 0)).sum().item(); off += (~k).sum().item(); x = F.relu(h)*k
            a, b = n.out(x), n(z); gap = max(gap, (a-b).abs().max().item()); diff += (a.argmax(1) != b.argmax(1)).sum().item()
    return dict(off=off, bad=bad, changed=diff, gap=gap)
def mkl(net, X, bs=256):
    torch.set_num_threads(1); best = 1e9
    with torch.inference_mode():
        for _ in range(5):
            t = time.perf_counter()
            for i in range(0, 2048, bs):
                h = X[i:i+bs]
                for L in net.L: h = F.relu(F.linear(h, L.weight, L.bias))
                net.out(h)
            best = min(best, time.perf_counter()-t)
    torch.set_num_threads(2); return best/2048*1e6
for nm in (sys.argv[1:] if __name__ == '__main__' else []):
    J = json.load(open(f"{OUT}/{nm}.json")); D = load(nm); ref = fl(D["X"][:3000]); Xt = D["Xt"]; del D; res = []
    for r in J["runs"]:
        if r["lam"] and r["lam"] != J["pick"]: continue
        c = torch.load(f"{OUT}/{r['tag']}.pt"); n = GNet([Xt.shape[1], c["w"], c["w"], 10], c["r"]); n.load_state_dict(c["sd"]); n.set_guards(ref); reorder(n, ref); X = fl(Xt[:3000]); b = mkl(n, X)
        bench.export(None, n, X, "/home/user/.cache/net.bin"); del X; q = {k: json.loads(subprocess.check_output([f"/home/user/.cache/{k}", "/home/user/.cache/net.bin"])) for k in ("e32", "e64")}
        o = dict(r, mkl256=b, f32=q["e32"], f64=q["e64"]); s = ""
        if r["lam"]: o["strict"] = strict(n, Xt); s = f" | proofs {o['strict']}"
        res.append(o); a = q["e32"]; print(f"{r['tag']:20s} test {r['test']['acc']:.2f} | f32 dense {a['dense_us']:.1f} zero-skip {a['zeroskip_us']:.1f} proof {a['guarded_us']:.1f} us | f64 {q['e64']['dense_us']:.1f} / {q['e64']['guarded_us']:.1f} gap {q['e64']['gap_guarded']:.0e} of {q['e64']['max_out']} | MKL batch {b:.1f}{s}", flush=True)
    json.dump(dict(J, bench=res), open(f"{OUT}/{nm}_bench.json", "w"))
