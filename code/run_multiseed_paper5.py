"""
Multi-seed robustness check for Paper 5's central finding: local-only
training beats FedAvg for Ghana, the case study's largest and most
distinctive client (9.96% vs 15.45% MAPE at the original seed 1).
Retrains the full 10-client FedAvg federation and Ghana's local-only
model under 2 additional independent seeds.
"""
import numpy as np
import pandas as pd
import torch
import sys, os, time

sys.path.insert(0, "/home/claude/paper5")
os.chdir("/home/claude/paper5")
from windowing5 import build_all_client_windows, chronological_split
from fl_strategies import PatchTransformer, fedavg_round, evaluate_client, local_train_steps, make_loader

if len(sys.argv) > 1:
    SEEDS = [int(s) for s in sys.argv[1:]]
else:
    SEEDS = [1, 3, 9]
print("Running seeds:", SEEDS)

df = pd.read_csv("wapp_clients_dataset.csv", parse_dates=["timestamp"])
clients_raw = build_all_client_windows(df)
clients_data = {}
for cid, c in clients_raw.items():
    idx_train, idx_val, idx_test = chronological_split(len(c["Y"]))
    clients_data[cid] = dict(name=c["name"], peak_mw=c["peak_mw"], Xh=c["Xh"], Xf=c["Xf"], Y=c["Y"],
                              idx_train=idx_train, idx_val=idx_val, idx_test=idx_test)
CLIENT_IDS = list(range(10))

results_local_ghana = []
results_fedavg_ghana = []

for seed in SEEDS:
    print(f"\n=== Seed {seed} ===")
    torch.manual_seed(seed); np.random.seed(seed)

    t0 = time.time()
    ghana = clients_data[0]
    local_model = PatchTransformer()
    train_loader = make_loader(ghana["Xh"], ghana["Xf"], ghana["Y"], ghana["idx_train"], batch_size=32, shuffle=True)
    local_model = local_train_steps(local_model, train_loader, epochs=15, lr=1e-3)
    r_local = evaluate_client(local_model, ghana, ghana["idx_test"])
    print(f"  Local-only (Ghana): MAPE={r_local['mape']:.2f}%  ({time.time()-t0:.1f}s)")
    results_local_ghana.append(r_local["mape"])

    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    global_model = PatchTransformer()
    for r in range(15):
        global_model = fedavg_round(global_model, clients_data, CLIENT_IDS, local_epochs=1, lr=1e-3, mu=0.0)
    r_fedavg = evaluate_client(global_model, ghana, ghana["idx_test"])
    print(f"  FedAvg (Ghana):      MAPE={r_fedavg['mape']:.2f}%  ({time.time()-t0:.1f}s)")
    results_fedavg_ghana.append(r_fedavg["mape"])

results_local_arr = np.array(results_local_ghana)
results_fedavg_arr = np.array(results_fedavg_ghana)

out_path = "/home/claude/paper5_multiseed_results.npz"
if os.path.exists(out_path):
    prev = np.load(out_path)
    all_seeds = np.concatenate([prev["seeds"], np.array(SEEDS)])
    all_local = np.concatenate([prev["mape_local"], results_local_arr])
    all_fedavg = np.concatenate([prev["mape_fedavg"], results_fedavg_arr])
else:
    all_seeds, all_local, all_fedavg = np.array(SEEDS), results_local_arr, results_fedavg_arr
_, uidx = np.unique(all_seeds, return_index=True)
all_seeds, all_local, all_fedavg = all_seeds[uidx], all_local[uidx], all_fedavg[uidx]

print(f"\n=== Cumulative summary ({len(all_seeds)} seeds: {list(all_seeds)}) ===")
print(f"Local-only MAPE (Ghana): {all_local.mean():.2f}" + (f" +/- {all_local.std(ddof=1):.2f}" if len(all_seeds)>1 else ""))
print(f"FedAvg MAPE (Ghana):     {all_fedavg.mean():.2f}" + (f" +/- {all_fedavg.std(ddof=1):.2f}" if len(all_seeds)>1 else ""))
wins = (all_local < all_fedavg).sum()
print(f"Local-only beats FedAvg (Ghana) in {wins}/{len(all_seeds)} seeds")

np.savez(out_path, seeds=all_seeds, mape_local=all_local, mape_fedavg=all_fedavg)
print("Saved.")
