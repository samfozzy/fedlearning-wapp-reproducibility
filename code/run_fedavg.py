import numpy as np
import torch, time
from setup5 import clients_data, CLIENT_IDS, CLIENT_NAMES
from fl_strategies import PatchTransformer, fedavg_round, evaluate_client

N_ROUNDS = 15
LOCAL_EPOCHS = 1
LR = 1e-3

torch.manual_seed(1)
global_model = PatchTransformer()
t0 = time.time()
for r in range(N_ROUNDS):
    global_model = fedavg_round(global_model, clients_data, CLIENT_IDS, LOCAL_EPOCHS, LR, mu=0.0)
    if (r + 1) % 5 == 0:
        print(f"  round {r+1}/{N_ROUNDS}  ({time.time()-t0:.1f}s elapsed)")

torch.save(global_model.state_dict(), "fedavg_global.pt")

results = {}
for cid in CLIENT_IDS:
    c = clients_data[cid]
    r = evaluate_client(global_model, c, c["idx_test"])
    results[c["name"]] = r
    print(f"{c['name']:15s} RMSE={r['rmse']:.1f} MAE={r['mae']:.1f} MAPE={r['mape']:.2f}%")

np.savez("result_fedavg.npz", **{f"{name}_pred": r["pred"] for name, r in results.items()},
         **{f"{name}_rmse": r["rmse"] for name, r in results.items()},
         **{f"{name}_mae": r["mae"] for name, r in results.items()},
         **{f"{name}_mape": r["mape"] for name, r in results.items()})
print("Saved FedAvg results.")
