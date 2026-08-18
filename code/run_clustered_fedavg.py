"""
Clustered FedAvg: splits the ten clients into two scale-homogeneous
clusters, large economies (Ghana, Nigeria, Cote d'Ivoire, Senegal) and
smaller economies (Burkina Faso, Mali, Niger, Togo, Benin, Guinea), and
runs FedAvg separately within each cluster, under the same 60-day scarce
budget used in the full-heterogeneity sweep. This directly tests whether
the cross-national heterogeneity identified as the likely cause of
FedAvg's underperformance in the pooled ten-client federation is
responsible: if clustering by scale closes the gap to local-only, that
is direct evidence the pooled federation's heterogeneity, not federated
learning as a mechanism, was the problem.
"""
import numpy as np
import torch, time
from setup5 import clients_data, CLIENT_NAMES
from fl_strategies import PatchTransformer, fedavg_round, evaluate_client, make_loader

SCARCE_BUDGET = 60
LARGE_CLUSTER = [0, 2, 1, 3]
SMALL_CLUSTER = [4, 5, 6, 7, 8, 9]

scarce_clients = {}
for cid in range(10):
    c = clients_data[cid]
    idx_train_scarce = c["idx_train"][-SCARCE_BUDGET:]
    scarce_clients[cid] = dict(name=c["name"], peak_mw=c["peak_mw"], Xh=c["Xh"], Xf=c["Xf"], Y=c["Y"],
                                idx_train=idx_train_scarce, idx_val=c["idx_val"], idx_test=c["idx_test"])

results_clustered = {}
for cluster_name, cluster_ids in [("large", LARGE_CLUSTER), ("small", SMALL_CLUSTER)]:
    print(f"Training clustered FedAvg for the {cluster_name}-economy cluster "
          f"({[scarce_clients[i]['name'] for i in cluster_ids]})...")
    torch.manual_seed(1)
    cluster_model = PatchTransformer()
    t0 = time.time()
    for r in range(15):
        cluster_model = fedavg_round(cluster_model, scarce_clients, cluster_ids, local_epochs=1, lr=1e-3,
                                      mu=0.0, batch_size=16)
    print(f"  done in {time.time()-t0:.1f}s")
    for cid in cluster_ids:
        c = scarce_clients[cid]
        r = evaluate_client(cluster_model, c, c["idx_test"])
        results_clustered[c["name"]] = r
        print(f"  {c['name']:15s} RMSE={r['rmse']:.1f} MAPE={r['mape']:.2f}%")
    print()

np.savez("result_clustered_fedavg.npz",
         **{f"{name}_rmse": r["rmse"] for name, r in results_clustered.items()},
         **{f"{name}_mape": r["mape"] for name, r in results_clustered.items()})
print("Saved clustered FedAvg results.")
