import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.dpi": 140})

df_results = pd.read_csv("paper5_full_data_results.csv", index_col=0)
r_scarce = np.load("result_scarcity_sweep.npz")
r_clustered = np.load("result_clustered_fedavg.npz")
data = pd.read_csv("wapp_clients_dataset.csv", parse_dates=["timestamp"])

CLIENT_NAMES = ["Ghana","Cote_d_Ivoire","Nigeria","Senegal","Burkina_Faso","Mali","Niger","Togo","Benin","Guinea"]
STRATS = ["local_mape","fedavg_mape","fedprox_mape","central_mape","personal_mape"]
STRAT_LABELS = ["Local-only","FedAvg","FedProx","Centralized","Personalized"]
COLORS = ["C1","C3","C4","C2","C0"]

fig, ax = plt.subplots(figsize=(8, 5.5))
means = df_results[STRATS].mean()
bars = ax.bar(STRAT_LABELS, means.values, color=COLORS)
ax.set_ylabel("Mean MAPE across 10 clients (%)")
ax.set_title("Full-data regime: mean forecast accuracy by training strategy")
for b, v in zip(bars, means.values):
    ax.text(b.get_x()+b.get_width()/2, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig("fig1_strategy_comparison_mean.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(CLIENT_NAMES))
width = 0.15
for i, (strat, label, color) in enumerate(zip(STRATS, STRAT_LABELS, COLORS)):
    vals = df_results.loc[CLIENT_NAMES, strat].values
    ax.bar(x + (i-2)*width, vals, width, label=label, color=color)
ax.set_xticks(x); ax.set_xticklabels(CLIENT_NAMES, rotation=30, ha="right")
ax.set_ylabel("MAPE (%)")
ax.set_title("Per-client forecast accuracy, all five strategies, full-data regime")
ax.legend(fontsize=8, ncol=5)
fig.tight_layout()
fig.savefig("fig2_per_client_comparison.png")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
peaks = data.groupby("client_name")["peak_mw"].first().reindex(CLIENT_NAMES)
axes[0].bar(CLIENT_NAMES, peaks.values, color="C0")
axes[0].set_ylabel("Peak demand (MW)")
axes[0].set_title("Client scale heterogeneity (16x range)")
axes[0].tick_params(axis="x", rotation=45)
axes[0].set_yscale("log")

for name in ["Ghana", "Niger", "Nigeria", "Togo"]:
    sub = data[data["client_name"] == name].iloc[:7*24]
    peak = sub["peak_mw"].iloc[0]
    axes[1].plot(sub["load_mw"].values / peak, label=name, lw=1.3)
axes[1].set_xlabel("Hour (one representative week)")
axes[1].set_ylabel("Load, normalized by own peak")
axes[1].set_title("Diurnal/weekly shape heterogeneity (4 of 10 clients)")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig3_client_heterogeneity.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(CLIENT_NAMES))
width = 0.25
local_vals = [r_scarce[f"local_{n}_mape"] for n in CLIENT_NAMES]
fedavg_vals = [r_scarce[f"fedavg_{n}_mape"] for n in CLIENT_NAMES]
personal_vals = [r_scarce[f"personal_{n}_mape"] for n in CLIENT_NAMES]
ax.bar(x - width, local_vals, width, label="Local-only", color="C1")
ax.bar(x, fedavg_vals, width, label="FedAvg", color="C3")
ax.bar(x + width, personal_vals, width, label="Personalized", color="C0")
ax.set_xticks(x); ax.set_xticklabels(CLIENT_NAMES, rotation=30, ha="right")
ax.set_ylabel("MAPE (%)")
ax.set_title("Data-scarcity sweep (60-day local budget): local-only still wins")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("fig4_scarcity_sweep.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 6))
pooled_vals = [r_scarce[f"fedavg_{n}_mape"] for n in CLIENT_NAMES]
clustered_vals = [r_clustered[f"{n}_mape"] for n in CLIENT_NAMES]
x = np.arange(len(CLIENT_NAMES))
width = 0.35
ax.bar(x - width/2, pooled_vals, width, label="Pooled FedAvg (all 10 clients)", color="C3")
ax.bar(x + width/2, clustered_vals, width, label="Clustered FedAvg (by scale)", color="C5")
for i, v in enumerate(local_vals):
    ax.plot([i-0.4, i+0.4], [v, v], "k--", lw=1)
ax.set_xticks(x); ax.set_xticklabels(CLIENT_NAMES, rotation=30, ha="right")
ax.set_ylabel("MAPE (%)")
ax.set_title("Clustering by scale: helps the large-economy cluster, hurts the small one\n(dashed line = local-only reference)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("fig5_clustered_vs_pooled.png")
plt.close(fig)

from windowing5 import build_all_client_windows
clients_raw = build_all_client_windows(data)
ghana = clients_raw[0]
r_local = np.load("result_local.npz")
r_fedavg = np.load("result_fedavg.npz")
day_idx = 30
fig, ax = plt.subplots(figsize=(9, 5.5))
n_train = int(len(ghana["Y"])*0.70); n_val = int(len(ghana["Y"])*0.15)
actual = ghana["Y"][n_train+n_val+day_idx] * ghana["peak_mw"]
pred_local = r_local["Ghana_pred"][day_idx] * ghana["peak_mw"]
pred_fedavg = r_fedavg["Ghana_pred"][day_idx] * ghana["peak_mw"]
ax.plot(actual, "k-", lw=2, label="Actual")
ax.plot(pred_local, "C1--", lw=1.8, label="Local-only")
ax.plot(pred_fedavg, "C3--", lw=1.8, label="FedAvg")
ax.set_xlabel("Hour of day"); ax.set_ylabel("Load (MW)")
ax.set_title(f"Ghana, test day {day_idx}: local-only vs FedAvg forecast")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("fig6_sample_forecast.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 6))
mat = df_results[STRATS].values
im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(5)); ax.set_xticklabels(STRAT_LABELS, rotation=20)
ax.set_yticks(range(10)); ax.set_yticklabels(CLIENT_NAMES)
for i in range(10):
    for j in range(5):
        ax.text(j, i, f"{mat[i,j]:.1f}", ha="center", va="center", fontsize=8)
ax.set_title("MAPE (%) heatmap: client x strategy, full-data regime")
fig.colorbar(im, ax=ax, label="MAPE (%)")
fig.tight_layout()
fig.savefig("fig7_heatmap.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 7))
angles = np.linspace(0, 2*np.pi, 10, endpoint=False)
xs = np.cos(angles); ys = np.sin(angles)
for i in range(10):
    for j in range(i+1, 10):
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color="lightgray", lw=0.5, zorder=1)
sizes = np.array([peaks[n] for n in CLIENT_NAMES])
sizes_scaled = 200 + 3000 * (sizes / sizes.max())
ax.scatter(xs, ys, s=sizes_scaled, color="C0", edgecolor="k", zorder=2)
ax.scatter([0], [0], s=800, color="C3", marker="s", edgecolor="k", zorder=3)
ax.text(0, 0, "Global\nmodel\n(server)", ha="center", va="center", fontsize=8, zorder=4, color="white")
for i, name in enumerate(CLIENT_NAMES):
    ax.text(xs[i]*1.25, ys[i]*1.25, name.replace("_"," "), ha="center", va="center", fontsize=8)
ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Ten WAPP member-country clients in the federation\n(marker size proportional to peak demand)")
fig.tight_layout()
fig.savefig("fig8_wapp_schematic.png")
plt.close(fig)

print("All 8 figures generated.")
