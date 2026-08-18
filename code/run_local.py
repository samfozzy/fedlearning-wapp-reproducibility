import numpy as np
import torch, time
from setup5 import clients_data, CLIENT_IDS, CLIENT_NAMES
from fl_strategies import PatchTransformer, local_train_steps, evaluate_client, make_loader

t0 = time.time()
results = {}
for cid in CLIENT_IDS:
    c = clients_data[cid]
    torch.manual_seed(1)
    model = PatchTransformer()
    train_loader = make_loader(c["Xh"], c["Xf"], c["Y"], c["idx_train"], batch_size=32, shuffle=True)
    model = local_train_steps(model, train_loader, epochs=15, lr=1e-3)
    r = evaluate_client(model, c, c["idx_test"])
    results[c["name"]] = r
    print(f"{c['name']:15s} RMSE={r['rmse']:.1f} MAE={r['mae']:.1f} MAPE={r['mape']:.2f}%  ({time.time()-t0:.1f}s elapsed)")

np.savez("result_local.npz", **{f"{name}_pred": r["pred"] for name, r in results.items()},
         **{f"{name}_rmse": r["rmse"] for name, r in results.items()},
         **{f"{name}_mae": r["mae"] for name, r in results.items()},
         **{f"{name}_mape": r["mape"] for name, r in results.items()})
print("Saved local-only results.")
