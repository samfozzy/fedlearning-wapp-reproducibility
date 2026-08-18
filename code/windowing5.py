"""
Windowing for the WAPP federated learning case study. Produces per-client
day-ahead samples, normalized by each client's own peak demand, exactly as
in the companion Ghana TSFM paper's windowing so that the same fast
patch-transformer architecture can be reused unmodified.
"""
import numpy as np
import pandas as pd

LOOKBACK = 168
HORIZON = 24
HIST_FEATURES = ["load_mw", "t_amb_c"]
CAL_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]


def add_calendar_features(df):
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def build_windows_single_client(df, peak_mw):
    df = add_calendar_features(df).sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    hist_arr = df[HIST_FEATURES].values.astype(np.float32)
    hist_arr[:, 0] = hist_arr[:, 0] / peak_mw
    hist_arr[:, 1] = hist_arr[:, 1] / 40.0
    cal_arr = df[CAL_FEATURES].values.astype(np.float32)
    y_arr = (df["load_mw"].values / peak_mw).astype(np.float32)

    n_days = n // 24
    day_starts = np.arange(0, n_days * 24, 24)
    Xh, Xf, Y = [], [], []
    for d in day_starts:
        h0 = d - LOOKBACK
        f1 = d + HORIZON
        if h0 < 0 or f1 > n:
            continue
        Xh.append(hist_arr[h0:d])
        Xf.append(cal_arr[d:f1])
        Y.append(y_arr[d:f1])
    return np.stack(Xh), np.stack(Xf), np.stack(Y)


def build_all_client_windows(df):
    clients = {}
    for cid, g in df.groupby("client_id"):
        peak_mw = g["peak_mw"].iloc[0]
        name = g["client_name"].iloc[0]
        Xh, Xf, Y = build_windows_single_client(g, peak_mw)
        clients[cid] = dict(name=name, peak_mw=peak_mw, Xh=Xh, Xf=Xf, Y=Y)
    return clients


def chronological_split(n_samples, train_frac=0.70, val_frac=0.15):
    n_train = int(n_samples * train_frac)
    n_val = int(n_samples * val_frac)
    idx_train = np.arange(0, n_train)
    idx_val = np.arange(n_train, n_train + n_val)
    idx_test = np.arange(n_train + n_val, n_samples)
    return idx_train, idx_val, idx_test


if __name__ == "__main__":
    df = pd.read_csv("wapp_clients_dataset.csv", parse_dates=["timestamp"])
    clients = build_all_client_windows(df)
    for cid, c in clients.items():
        print(c["name"], c["Xh"].shape, c["Y"].shape)
