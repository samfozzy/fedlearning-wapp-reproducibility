import numpy as np
import torch, torch.nn as nn, time
from torch.utils.data import TensorDataset, DataLoader
from setup5 import clients_data, CLIENT_IDS, CLIENT_NAMES
from fl_strategies import PatchTransformer, local_train_steps, evaluate_client, make_loader

print("Training centralized pooled baseline...")
all_Xh = np.concatenate([clients_data[c]["Xh"][clients_data[c]["idx_train"]] for c in CLIENT_IDS])
all_Xf = np.concatenate([clients_data[c]["Xf"][clients_data[c]["idx_train"]] for c in CLIENT_IDS])
all_Y = np.concatenate([clients_data[c]["Y"][clients_data[c]["idx_train"]] for c in CLIENT_IDS])
ds = TensorDataset(torch.tensor(all_Xh), torch.tensor(all_Xf), torch.tensor(all_Y))
loader = DataLoader(ds, batch_size=128, shuffle=True)

torch.manual_seed(1)
central_model = PatchTransformer()
t0 = time.time()
central_model = local_train_steps(central_model, loader, epochs=15, lr=1e-3)
print(f"  centralized training done in {time.time()-t0:.1f}s")
torch.save(central_model.state_dict(), "centralized_global.pt")

results_c = {}
for cid in CLIENT_IDS:
    c = clients_data[cid]
    r = evaluate_client(central_model, c, c["idx_test"])
    results_c[c["name"]] = r
    print(f"{c['name']:15s} RMSE={r['rmse']:.1f} MAE={r['mae']:.1f} MAPE={r['mape']:.2f}%")

np.savez("result_centralized.npz", **{f"{name}_pred": r["pred"] for name, r in results_c.items()},
         **{f"{name}_rmse": r["rmse"] for name, r in results_c.items()},
         **{f"{name}_mae": r["mae"] for name, r in results_c.items()},
         **{f"{name}_mape": r["mape"] for name, r in results_c.items()})
print("Saved centralized results.\n")

print("Training personalized (FedAvg + local fine-tune) strategy...")
global_model = PatchTransformer()
global_model.load_state_dict(torch.load("fedavg_global.pt"))

results_p = {}
for cid in CLIENT_IDS:
    c = clients_data[cid]
    personal_model = PatchTransformer()
    personal_model.load_state_dict(global_model.state_dict())
    train_loader = make_loader(c["Xh"], c["Xf"], c["Y"], c["idx_train"], batch_size=32, shuffle=True)
    personal_model = local_train_steps(personal_model, train_loader, epochs=5, lr=5e-4)
    r = evaluate_client(personal_model, c, c["idx_test"])
    results_p[c["name"]] = r
    print(f"{c['name']:15s} RMSE={r['rmse']:.1f} MAE={r['mae']:.1f} MAPE={r['mape']:.2f}%")

np.savez("result_personalized.npz", **{f"{name}_pred": r["pred"] for name, r in results_p.items()},
         **{f"{name}_rmse": r["rmse"] for name, r in results_p.items()},
         **{f"{name}_mae": r["mae"] for name, r in results_p.items()},
         **{f"{name}_mape": r["mape"] for name, r in results_p.items()})
print("Saved personalized results.")
