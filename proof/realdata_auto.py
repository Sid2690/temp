"""Auto mode: for each layer, use the proof only if it saves time. Decided on TRAINING images, then timed on TEST images."""
import sys, json, subprocess, itertools, torch
from realdata import *
from realdata_bench import reorder
import bench
E = "/home/user/.cache"
def t(net, X, exe="e32", mode="4"): bench.export(None, net, X, f"{E}/net.bin"); return json.loads(subprocess.check_output([f"{E}/{exe}", f"{E}/net.bin", mode]))
if __name__ == "__main__":
    for nm in sys.argv[1:]:
        J = json.load(open(f"{OUT}/{nm}_bench.json")); D = load(nm); ref = fl(D["X"][:3000]); tr = fl(D["X"][10000:12000]); Xt = fl(D["Xt"][:3000]); del D; J["auto"] = []
        for r in J["bench"]:
            if not r["lam"]: continue
            c = torch.load(f"{OUT}/{r['tag']}.pt"); n = GNet([Xt.shape[1], 1024, 1024, 10], [32, 32]); n.load_state_dict(c["sd"]); n.set_guards(ref); reorder(n, ref); S = {}
            for q in itertools.product((32, 0), repeat=2): n.r = list(q); n.set_guards(ref); S[q] = t(n, tr)["guarded_us"]
            q = min(S, key=S.get); n.r = list(q); n.set_guards(ref); a, b = t(n, Xt, "e32", "5"), t(n, Xt, "e64", "5"); J["auto"].append(dict(tag=r["tag"], acc=r["test"]["acc"], choice=q, f32=a, f64=b))
            print(f"{r['tag']:20s} proofs in layers {[l+1 for l in (0, 1) if q[l]]} | test: full {a['dense_us']:.1f} -> {a['guarded_us']:.1f} us ({a['dense_us']/a['guarded_us']:.1f}x) | f64 {b['dense_us']:.0f} -> {b['guarded_us']:.1f} us ({b['dense_us']/b['guarded_us']:.1f}x) gap {b['gap_guarded']:.0e} | train-image times {({str(k): round(v, 1) for k, v in S.items()})}", flush=True)
        json.dump(J, open(f"{OUT}/{nm}_final.json", "w"))
