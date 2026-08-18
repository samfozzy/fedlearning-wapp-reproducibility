"""
Data-scarcity sweep: repeats the local-only, FedAvg, and personalized
comparison under a REDUCED local training budget per client, 60 days
instead of the full 761-day training set, to test directly whether
federated collaboration's value is concentrated in the data-scarce
regime, as Papers 3 and 4 in this pipeline both found for their own
collaborative/prior-based mechanisms under an identical logic.
"""
import numpy as np
import torch, time
from setup5 import clients_data, CLIENT_IDS, CLIENT_NAMES
from fl_strategies import PatchTransformer, local_train_steps, fedavg_round, evaluate_client, make_loader

SCARCE_BUDGET = 60

scarce_clients = {}
for cid in CLIENT_IDS:
    c = clients_data[cid]
    idx_train_full = c["idx_train"]
    idx_train_scarce = idx_train_full[-SCARCE_BUDGET:]
    scarce_clients[cid] = dict(name=c["name"], peak_mw=c["peak_mw"], Xh=c["Xh"], Xf=c["Xf"], Y=c["Y"],
                                idx_train=idx_train_scarce, idx_val=c["idx_val"], idx_test=c["idx_test"])

print(f"Data-scarcity sweep: {SCARCE_BUDGET} days of local training data per client\n")

print("[1/3] Local-only under scarcity...")
results_local_s = {}
t0 = time.time()
for cid in CLIENT_IDS:
    c = scarce_clients[cid]
    torch.manual_seed(1)
    model = PatchTransformer()
    train_loader = make_loader(c["Xh"], c["Xf"], c["Y"], c["idx_train"],
                                batch_size=min(16, len(c["idx_train"])), shuffle=True)
    model = local_train_steps(model, train_loader, epochs=15, lr=1e-3)
    r = evaluate_client(model, c, c["idx_test"])
    results_local_s[c["name"]] = r
    print(f"  {c['name']:15s} RMSE={r['rmse']:.1f} MAPE={r['mape']:.2f}%")
print(f"  done in {time.time()-t0:.1f}s\n")

print("[2/3] FedAvg under scarcity...")
torch.manual_seed(1)
global_model_s = PatchTransformer()
t0 = time.time()
for r in range(15):
    global_model_s = fedavg_round(global_model_s, scarce_clients, CLIENT_IDS, local_epochs=1, lr=1e-3,
                                   mu=0.0, batch_size=16)
print(f"  FedAvg-scarce training done in {time.time()-t0:.1f}s")
results_fedavg_s = {}
for cid in CLIENT_IDS:
    c = scarce_clients[cid]
    r = evaluate_client(global_model_s, c, c["idx_test"])
    results_fedavg_s[c["name"]] = r
    print(f"  {c['name']:15s} RMSE={r['rmse']:.1f} MAPE={r['mape']:.2f}%")
torch.save(global_model_s.state_dict(), "fedavg_scarce_global.pt")
print()

print("[3/3] Personalized under scarcity (FedAvg-scarce + local fine-tune)...")
results_personal_s = {}
for cid in CLIENT_IDS:
    c = scarce_clients[cid]
    pmodel = PatchTransformer()
    pmodel.load_state_dict(global_model_s.state_dict())
    train_loader = make_loader(c["Xh"], c["Xf"], c["Y"], c["idx_train"],
                                batch_size=min(16, len(c["idx_train"])), shuffle=True)
    pmodel = local_train_steps(pmodel, train_loader, epochs=5, lr=5e-4)
    r = evaluate_client(pmodel, c, c["idx_test"])
    results_personal_s[c["name"]] = r
    print(f"  {c['name']:15s} RMSE={r['rmse']:.1f} MAPE={r['mape']:.2f}%")

np.savez("result_scarcity_sweep.npz",
         **{f"local_{name}_rmse": r["rmse"] for name, r in results_local_s.items()},
         **{f"local_{name}_mape": r["mape"] for name, r in results_local_s.items()},
         **{f"fedavg_{name}_rmse": r["rmse"] for name, r in results_fedavg_s.items()},
         **{f"fedavg_{name}_mape": r["mape"] for name, r in results_fedavg_s.items()},
         **{f"personal_{name}_rmse": r["rmse"] for name, r in results_personal_s.items()},
         **{f"personal_{name}_mape": r["mape"] for name, r in results_personal_s.items()})
print("\nSaved data-scarcity sweep results.")
