"""
Federated learning strategies for the WAPP ten-client load forecasting
case study. Reuses the patch-transformer architecture from the companion
Ghana TSFM paper unmodified, so that every comparison in this paper
isolates the collaborative training strategy, not architecture.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

PATCH_LEN = 24


class PatchTransformer(nn.Module):
    def __init__(self, n_hist_features=2, n_cal_features=7, horizon=24,
                 patch_len=PATCH_LEN, d_model=32, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = 168 // patch_len
        self.patch_embed = nn.Linear(patch_len * n_hist_features, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cal_proj = nn.Linear(horizon * n_cal_features, d_model)
        self.head = nn.Linear(d_model * 2, horizon)

    def forward(self, x_hist, x_fut):
        batch = x_hist.shape[0]
        patches = x_hist.reshape(batch, self.n_patches, self.patch_len * x_hist.shape[-1])
        tokens = self.patch_embed(patches) + self.pos_embed
        enc_out = self.encoder(tokens)
        pooled = enc_out.mean(dim=1)
        cal_flat = x_fut.reshape(batch, -1)
        cal_emb = torch.relu(self.cal_proj(cal_flat))
        combined = torch.cat([pooled, cal_emb], dim=-1)
        return self.head(combined)


def make_loader(Xh, Xf, Y, idxs, batch_size=64, shuffle=False):
    ds = TensorDataset(torch.tensor(Xh[idxs]), torch.tensor(Xf[idxs]), torch.tensor(Y[idxs]))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def local_train_steps(model, loader, epochs, lr, mu=0.0, global_params=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    for _ in range(epochs):
        for xh, xf, y in loader:
            opt.zero_grad()
            pred = model(xh, xf)
            loss = mse(pred, y)
            if mu > 0 and global_params is not None:
                prox = 0.0
                for p, gp in zip(model.parameters(), global_params):
                    prox = prox + torch.sum((p - gp) ** 2)
                loss = loss + (mu / 2.0) * prox
            loss.backward()
            opt.step()
    return model


def fedavg_round(global_model, clients_data, client_ids, local_epochs, lr,
                  mu=0.0, batch_size=32):
    global_state = global_model.state_dict()
    global_params = [p.clone().detach() for p in global_model.parameters()]

    client_states = []
    client_weights = []
    for cid in client_ids:
        c = clients_data[cid]
        local_model = PatchTransformer()
        local_model.load_state_dict(global_state)
        train_loader = make_loader(c["Xh"], c["Xf"], c["Y"], c["idx_train"],
                                    batch_size=min(batch_size, len(c["idx_train"])), shuffle=True)
        local_model = local_train_steps(local_model, train_loader, local_epochs, lr,
                                         mu=mu, global_params=global_params)
        client_states.append(local_model.state_dict())
        client_weights.append(len(c["idx_train"]))

    total = sum(client_weights)
    new_state = {k: sum(client_states[i][k] * (client_weights[i] / total) for i in range(len(client_states)))
                 for k in global_state}
    global_model.load_state_dict(new_state)
    return global_model


def evaluate_client(model, c, idxs):
    model.eval()
    loader = make_loader(c["Xh"], c["Xf"], c["Y"], idxs, batch_size=128)
    preds = []
    with torch.no_grad():
        for xh, xf, y in loader:
            preds.append(model(xh, xf).numpy())
    pred = np.concatenate(preds, axis=0)
    y_true = c["Y"][idxs]
    pred_mw = pred * c["peak_mw"]
    y_mw = y_true * c["peak_mw"]
    rmse = np.sqrt(np.mean((pred_mw - y_mw) ** 2))
    mae = np.mean(np.abs(pred_mw - y_mw))
    mape = np.mean(np.abs(pred_mw - y_mw) / np.maximum(np.abs(y_mw), 0.02 * c["peak_mw"])) * 100
    return dict(rmse=rmse, mae=mae, mape=mape, pred=pred)
