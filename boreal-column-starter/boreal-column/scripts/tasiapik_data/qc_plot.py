import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
for ax, s in zip(axes, ["LH", "LLS", "MS", "T"]):
    d = pd.read_csv(f"proc/tasiapik_{s}_daily.csv", index_col=0, parse_dates=True)
    cm = plt.cm.viridis(np.linspace(0, 1, d.shape[1]))
    for c, col in zip(d.columns, cm):
        ax.plot(d.index, d[c].clip(-25, 25), lw=0.8, color=col, label=c)
    ax.axhline(0, color="k", lw=0.5); ax.set_title(s); ax.legend(ncol=10, fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig("proc/qc_profiles.png", dpi=80)
