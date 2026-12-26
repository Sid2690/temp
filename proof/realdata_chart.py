import os; os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/home/user/.cache/models"; T = dict(mnist="MNIST (digits)", fashion="Fashion-MNIST (clothes)", kmnist="KMNIST (Japanese letters)", cifar10="CIFAR-10 (colour photos)")
S = {}; mean = lambda v: float(np.mean(v))
for k, t in T.items():
    J = json.load(open(f"{O}/{k}_final.json")); B = J["bench"]; N = []
    for w in (64, 128, 256, 512, 1024):
        q = [b for b in B if b["w"] == w and not b["lam"]]; d, z = mean([b["f32"]["dense_us"] for b in q]), mean([b["f32"]["zeroskip_us"] for b in q]); d6, z6 = mean([b["f64"]["dense_us"] for b in q]), mean([b["f64"]["zeroskip_us"] for b in q])
        N.append(dict(w=w, acc=mean([b["test"]["acc"] for b in q]), us=min(d, z), us64=min(d6, z6), full=d, batch=mean([b["mkl256"] for b in q])))
    A = J["auto"]; g = [b for b in B if b["lam"]]
    S[k] = dict(title=t, normal=N, pick=J["pick"], met=J["met"], acc=mean([a["acc"] for a in A]), us=mean([a["f32"]["guarded_us"] for a in A]), full=mean([a["f32"]["dense_us"] for a in A]), us64=mean([a["f64"]["guarded_us"] for a in A]), full64=mean([a["f64"]["dense_us"] for a in A]),
        gap=max(a["f64"]["gap_guarded"] for a in A), out=max(a["f64"]["max_out"] for a in A), layers=[[l+1 for l in (0, 1) if a["choice"][l]] for a in A], off=sum(b["strict"]["off"] for b in g), bad=sum(b["strict"]["bad"] for b in g), changed=sum(b["strict"]["changed"] for b in g), zeroskip=mean([b["f32"]["zeroskip_us"] for b in g]))
S["cover"] = dict(title="Forest cover (table data, 1 run)", normal=[dict(w=256, acc=92.28, us=3.07), dict(w=512, acc=94.42, us=6.30), dict(w=1024, acc=95.34, us=41.43)], acc=95.00, us=10.0, full=129.4)
json.dump(S, open("realdata_summary.json", "w"), indent=1)
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"}); f, ax = plt.subplots(2, 3, figsize=(14, 8.4)); ax = ax.ravel()
for a, k in zip(ax, ("cover", "cifar10", "fashion", "kmnist", "mnist")):
    s = S[k]; x, y = [n["us"] for n in s["normal"]], [n["acc"] for n in s["normal"]]; a.plot(x, y, "-o", color="#8a8f98", lw=2, ms=7, zorder=2)
    for n in s["normal"]: a.annotate(str(n["w"]), (n["us"], n["acc"]), textcoords="offset points", xytext=(-7, 7), ha="right", color="#5b6068", fontsize=10)
    a.annotate("", (s["us"]*1.12, s["acc"]), (s["full"], s["acc"]), arrowprops=dict(arrowstyle="->", color="#e07a1f", lw=1.6, ls="--")); a.plot(s["full"], s["acc"], "o", mfc="white", mec="#e07a1f", mew=2, ms=9, zorder=3); a.plot(s["us"], s["acc"], "*", color="#e07a1f", ms=21, zorder=4)
    lo, hi = min(y+[s["acc"]]), max(y+[s["acc"]]); a.set_ylim(lo-(hi-lo)*.2, hi+(hi-lo)*.22); a.set_xscale("log"); a.set_xlim(1.2, 900); a.set_xticks([3, 10, 30, 100, 300]); a.set_xticklabels(["3", "10", "30", "100", "300"]); a.minorticks_off(); a.set_title(s["title"], fontsize=12.5, fontweight="bold", loc="left"); a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False); a.set_ylabel("Test accuracy (%)"); a.set_xlabel("Time per input (µs, log scale)")
l = ax[5]; l.axis("off"); l.plot([.06], [.80], "*", color="#e07a1f", ms=21); l.plot([.06], [.60], "o", mfc="white", mec="#e07a1f", mew=2, ms=9); l.plot([.02, .10], [.40, .40], "-o", color="#8a8f98", lw=2, ms=7); l.set_xlim(0, 1); l.set_ylim(0, 1)
for yy, t in ((.80, "Our method (1,024 wide)"), (.60, "Same network, every neuron computed"), (.40, "Normal networks, number = width\n(faster of: full, or skipping zeros)")): l.text(.16, yy, t, va="center", fontsize=11.5)
l.text(.02, .14, "Up and to the left is better.\nA star above the grey line beats normal networks.", fontsize=11.5, va="center", color="#333")
f.suptitle("Large speedup over the same network everywhere, but a clear win over smaller networks only on forest cover data", fontsize=14, fontweight="bold", x=.012, ha="left"); f.tight_layout(rect=(0, 0, 1, .965)); f.savefig("realdata_results.png", dpi=130)
for k, s in S.items(): print(k, {q: (round(v, 2) if isinstance(v, float) and v > 1e-3 else v) for q, v in s.items() if q not in ("normal", "title")}); print("    ", [(n["w"], round(n["acc"], 2), round(n["us"], 1), round(n.get("us64", 0), 1), round(n.get("batch", 0), 1)) for n in s["normal"]])
