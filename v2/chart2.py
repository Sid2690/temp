import os, json; os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = json.load(open("/home/user/routing/v2/summary.json")); T = dict(cifar10="CIFAR-10 (colour photos)", cov="Forest cover (table data, 1 run)", fashion="Fashion-MNIST (clothes)", kmnist="KMNIST (Japanese letters)", mnist="MNIST (digits)")
G, B, O, R = "#8a8f98", "#2f5d8a", "#d9691e", "#b0b5bd"; plt.rcParams.update({"font.size": 11}); f, ax = plt.subplots(2, 3, figsize=(14, 8.4)); ax = ax.ravel()
for a, nm in zip(ax, T):
    s = S[nm]; W = [w for w in (128, 256, 512, 1024) if f"normal_{w}_0" in s]; n = [s[f"normal_{w}_0"] for w in W]; y = [q["acc"] for q in n]; x = [min(q["skip"], q["dense"] or 1e9) for q in n]
    a.plot(x, y, "-o", color=G, lw=2, ms=7, zorder=2)
    if nm != "cov": a.plot([q["v2"] for q in n], y, "-s", color=B, lw=2, ms=6, zorder=3)
    for w, q, xx in zip(W, n, x): a.annotate(str(w), (xx, q["acc"]), textcoords="offset points", xytext=(8, -14), color="#5b6068", fontsize=10)
    g = s["gentle_1024_30"] if nm == "cov" else s["gentle_1024_0"]; v = s["v1_1024_0"]; a.plot(g["v2"], g["acc"], "*", color=O, ms=22, zorder=5); a.plot(v["v1"], v["acc"], "X", color="white", mec=O, mew=2, ms=11, zorder=4); a.annotate("", (g["v2"], g["acc"]), (v["v1"], v["acc"]), arrowprops=dict(arrowstyle="->", color=O, lw=1.6, ls="--", shrinkA=8, shrinkB=11))
    lo, hi = min(y+[g["acc"], v["acc"]]), max(y+[g["acc"], v["acc"]]); a.set_ylim(lo-(hi-lo)*.18, hi+(hi-lo)*.2); a.set_xscale("log"); a.set_xlim(2, 700); a.set_xticks([3, 10, 30, 100, 300]); a.set_xticklabels(["3", "10", "30", "100", "300"]); a.minorticks_off(); a.set_title(T[nm], fontsize=12.5, fontweight="bold", loc="left"); a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False); a.set_ylabel("Test accuracy (%)"); a.set_xlabel("Time per input (µs, log scale)")
l = ax[5]; l.axis("off"); l.set_xlim(0, 1); l.set_ylim(0, 1); l.plot([.06], [.88], "*", color=O, ms=22); l.plot([.06], [.70], "X", color="white", mec=O, mew=2, ms=11); l.plot([.02, .10], [.52, .52], "-s", color=B, lw=2, ms=6); l.plot([.02, .10], [.34, .34], "-o", color=G, lw=2, ms=7)
for yy, t in ((.88, "v2 with gentle training (1,024 wide)"), (.70, "v1, our previous method (1,024 wide)"), (.52, "v2 on normal networks: same answers,\nno retraining"), (.34, "Normal networks, number = width\n(faster of: full, or skipping zeros)")): l.text(.16, yy, t, va="center", fontsize=11.5)
l.text(.02, .10, "Up and to the left is better. One CPU core, one input at a time.", fontsize=10.5, color="#333")
f.suptitle("v2 is more accurate than v1 on all five datasets, and faster on four of them", fontsize=14, fontweight="bold", x=.012, ha="left"); f.tight_layout(rect=(0, 0, 1, .965)); f.savefig("/home/user/routing/v2/v2_results.png", dpi=130)
