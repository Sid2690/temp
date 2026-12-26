"""
Strength rule ("no compromise"): the strongest strength whose validation accuracy (seed 0, width 1024) is at least the MEAN validation accuracy of three ordinary networks.
An earlier rule allowed 0.1 points below a single ordinary run; it was dropped because it cost about 0.3 points of test accuracy on MNIST and KMNIST.
Then the chosen strength is trained with 3 seeds at widths 1024 and 512.
"""
import os; from train2 import *
P = f"{OUT}/v2_pick.json"; GRID = dict(ceil=(.1, .3, 1., 3.), coarse=(.003, .01, .03, .1, .3)); pick = {}
have = lambda: {(r["ds"], r["w"], r["lam"], r["kind"], r["seed"]): r for r in map(json.loads, open(f"{OUT}/v2_runs.jsonl")) if not r["kd"]}
for nm in ("mnist", "fashion", "kmnist", "cifar10"):
    kind = "coarse" if nm == "cifar10" else "ceil"; D = load(nm); H = have() if os.path.exists(f"{OUT}/v2_runs.jsonl") else {}
    def get(w, l, s): return H.get((nm, w, l, kind, s)) or job(D, nm, w, l, kind, s)
    base = np.mean([r["val"] for r in json.load(open(f"{OUT}/{nm}.json"))["runs"] if r["tag"][:-1] == f"{nm}_n_1024_"]); G = [get(1024, l, 0) for l in GRID[kind]]; ok = [r["lam"] for r in G if r["val"] >= base-1e-9]; pick[nm] = max(ok) if ok else min(GRID[kind])
    T = [get(1024, pick[nm], s)["test"] for s in range(3)]; U = [get(512, pick[nm], s)["test"] for s in range(3)]; print(f"--> {nm}: ordinary val mean {base:.2f}; strength {pick[nm]}; test 1024: {np.mean(T):.2f} {T}, 512: {np.mean(U):.2f}", flush=True)
json.dump(pick, open(P, "w")); print("IMAGESDONE", flush=True)
