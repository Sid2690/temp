"""Final comparison, all in one session: ordinary networks (skip-zeros), v1, v2 on the SAME ordinary networks, v2 after gentle training. One core. Forms are chosen on training inputs, timed on test inputs."""
import sys, json, subprocess, itertools, time, torch, torch.nn.functional as F; sys.path[:0] = ["/home/user/routing/v2", "/home/user/routing/proof"]
from engine2 import Net, truth; import numpy as np, realdata as RD, bench
E = "/home/user/.cache"; OUT = RD.OUT
def ws(path): c = torch.load(path)["sd"]; return [(c[k+".weight"].numpy(), c[k+".bias"].numpy()) for k in ("L.0", "L.1", "out")]
def pick(W, Xtr, Btr, refs, img, bs):
    r = {}
    for a in (["Z"] if Btr is None else ["Z", "P"])+(["C"] if img else []): n = Net(W, [a, "Z"], refs, img); n.run(Xtr, Btr, bs=bs, reps=3); r[a] = n.lt[0]
    a = min(r, key=r.get); q = {}
    for b in ("Z", "D", "D16"): n = Net(W, [a, b], refs, img); q[b] = n.run(Xtr, Btr, bs=bs, reps=3)[0]
    return [a, min(q, key=q.get)]
def mkl(W, X, bs=256):
    torch.set_num_threads(1); W = [(torch.tensor(a), torch.tensor(b)) for a, b in W]; X = torch.tensor(X); best = 1e9; k = len(X)//bs*bs
    with torch.inference_mode():
        for _ in range(5):
            t = time.perf_counter()
            for i in range(0, k, bs): h = X[i:i+bs]; h = F.relu(F.linear(h, *W[0])); h = F.relu(F.linear(h, *W[1])); F.linear(h, *W[2])
            best = min(best, time.perf_counter()-t)
    return best/k*1e6
def one(W, D, img, v2=True):
    X, B, Xtr, Btr, Xr, T = D["X"], D["B"], D["Xtr"], D["Btr"], D["Xr"], truth(W, D["X64"]); refs = [Xr, np.maximum(Xr@W[0][0].T+W[0][1], 0)]; z = Net(W, ["Z", "Z"]); o = dict(skip=z.run(X, B, reps=7)[0], skip_batch=z.run(X, B, bs=32)[0], mkl256=mkl(W, X), bytes=z.bytes, layers_skip=None)
    if v2:
        s = pick(W, Xtr, Btr, refs, img, 1); n = Net(W, s, refs, img); t, O = n.run(X, B, reps=7); sb = pick(W, Xtr, Btr, refs, img, 32); m = Net(W, sb, refs, img); tb, O2 = m.run(X, B, bs=32)
        o.update(v2=t, form="+".join(s), layers=n.lt, v2_batch=tb, form_batch="+".join(sb), v2_bytes=n.bytes, err=float(max(np.abs(O-T).max(), np.abs(O2-T).max())), out=float(np.abs(T).max()), changed=int((O.argmax(1) != T.argmax(1)).sum()), finished=n.stat[1])
    if W[0][0].shape[0] < 1024: return o
    d = Net(W, "", dense=True); td, Od = d.run(X[:500], dense=True, reps=3); o.update(dense=td, err_dense=float(np.abs(Od-T[:500]).max())); return o
def v1(net, X, mode="4"): bench.export(None, net, torch.tensor(X), f"{E}/net.bin"); return json.loads(subprocess.check_output([f"{E}/e32", f"{E}/net.bin", mode]))["guarded_us"]
def show(nm, r): print(f"{nm:8s} {r['kind']:7s} w{r['w']:<5d}s{r['seed']} acc {r['acc']:.2f} | dense {r.get('dense', 0):6.1f} skip {r['skip']:6.1f} v1 {r.get('v1', 0):5.1f} v2 {r['v2']:5.1f} {r['form']} | batch: MKL {r.get('mkl256', 0):5.1f} v2 {r.get('v2_batch', 0):5.1f} | memory {r['v2_bytes']/r['bytes'] if 'v2_bytes' in r else 0:.2f}x | err {r.get('err', 0):.1e} (dense {r.get('err_dense', 0):.1e})", flush=True)
if __name__ == "__main__":
    for nm in sys.argv[1:]:
        res = []
        if nm == "cov":
            import net as V1; Xa, ya, _, _, Xt, yt = V1.covtype(); D = dict(X=Xt[:4000].numpy(), B=None, Xtr=Xa[20000:22000].numpy(), Btr=None, Xr=Xa[:4000].numpy()); D["X64"] = D["X"].astype(np.float64); acc = {json.loads(l)["lam"]: json.loads(l) for l in open(f"{OUT}/cov_runs.jsonl")}
            for lam in (0, 10, 30): r = one(ws(f"{OUT}/cov_{lam:g}.pt"), D, None); r.update(kind="normal" if lam == 0 else "gentle", lam=lam, w=1024, seed=0, acc=acc[lam]["test"], val=acc[lam]["val"]); res.append(r); show(nm, r)
            c = torch.load("/home/user/routing/proof/G1024.pt"); n = V1.Net([54, 1024, 1024, 7], c["r"]); n.load_state_dict(c["sd"]); n.set_guards(Xa[:6000]); bench.reorder(n, Xa[:3000]); r = dict(kind="v1", w=1024, seed=0, acc=95.00, v1=v1(n, D["X"])); W = ws("/home/user/routing/proof/G1024.pt"); q = one(W, D, None); r.update(v2=q["v2"], skip=q["skip"], form=q["form"]); res.append(r); show(nm, r)
        else:
            R = RD.load(nm); B = np.ascontiguousarray(R["Xt"][:3000].numpy()); D = dict(B=B, X=B.astype(np.float32)/255, X64=B/255., Btr=np.ascontiguousarray(R["X"][10000:11500].numpy()), Xr=R["X"][:4000].numpy().astype(np.float32)/255); D["Xtr"] = D["Btr"].astype(np.float32)/255; img = (32, 3) if nm == "cifar10" else None
            J = json.load(open(f"{OUT}/{nm}.json")); G = [json.loads(l) for l in open(f"{OUT}/v2_runs.jsonl")]; p = json.load(open(f"{OUT}/v2_pick.json"))[nm]; kd = "coarse" if nm == "cifar10" else "ceil"; fin = json.load(open(f"{OUT}/{nm}_final.json")); ref = RD.fl(R["X"][:3000])
            for w in (128, 256, 512, 1024):
                for s in range(3):
                    q = [r for r in J["runs"] if r["tag"] == f"{nm}_n_{w}_{s}"][0]; r = one(ws(f"{OUT}/{q['tag']}.pt"), D, img); r.update(kind="normal", w=w, seed=s, acc=q["test"]["acc"]); res.append(r)
                    if s == 0: show(nm, r)
            for q in G:
                if q["ds"] == nm and q["lam"] == p and q["kind"] == kd and not q["kd"]: r = one(ws(f"{OUT}/{q['tag']}.pt"), D, img); r.update(kind="gentle", lam=p, w=q["w"], seed=q["seed"], acc=q["test"]); res.append(r); show(nm, r)
            for a in fin["auto"]:
                c = torch.load(f"{OUT}/{a['tag']}.pt"); n = RD.GNet([D["X"].shape[1], 1024, 1024, 10], [32, 32]); n.load_state_dict(c["sd"]); n.set_guards(ref); import realdata_bench as RB; RB.reorder(n, ref); n.r = list(a["choice"]); n.set_guards(ref); r = dict(kind="v1", w=1024, seed=int(a["tag"][-1]), acc=a["acc"], v1=v1(n, D["X"])); q = one(ws(f"{OUT}/{a['tag']}.pt"), D, img); r.update(v2=q["v2"], form=q["form"], skip=q["skip"]); res.append(r); show(nm, r)
        json.dump(res, open(f"{OUT}/v2_bench_{nm}.json", "w"))
