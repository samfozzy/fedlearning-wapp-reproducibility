import numpy as np
import pandas as pd
import torch

from windowing5 import build_all_client_windows, chronological_split

SEED = 1
torch.manual_seed(SEED)
np.random.seed(SEED)

df = pd.read_csv("wapp_clients_dataset.csv", parse_dates=["timestamp"])
clients_raw = build_all_client_windows(df)

clients_data = {}
for cid, c in clients_raw.items():
    idx_train, idx_val, idx_test = chronological_split(len(c["Y"]))
    clients_data[cid] = dict(name=c["name"], peak_mw=c["peak_mw"], Xh=c["Xh"], Xf=c["Xf"], Y=c["Y"],
                              idx_train=idx_train, idx_val=idx_val, idx_test=idx_test)

N_CLIENTS = 10
CLIENT_IDS = list(range(N_CLIENTS))
CLIENT_NAMES = [clients_data[i]["name"] for i in CLIENT_IDS]
