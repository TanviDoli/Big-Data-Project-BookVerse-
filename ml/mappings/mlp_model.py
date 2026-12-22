"""Reusable PyTorch MLP factor mapper with early stopping, LayerNorm, GELU, and linear output."""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class FactorMapperMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int] | None = None, dropout: float = 0.2):
        super().__init__()
        hdims = hidden_dims or [256, 128]
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hdims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp_mapper(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    hidden_dims: list[int] | None = None,
    dropout: float = 0.2,
    weight_decay: float = 1e-3,
    lr: float = 1e-3,
    batch_size: int = 256,
    epochs: int = 80,
    patience: int = 10,
    cosine_weight: float = 0.0,
    seed: int = 42,
) -> tuple[FactorMapperMLP, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Standardize inputs strictly on training set
    x_mean = X_train.mean(axis=0).astype(np.float32)
    x_std = X_train.std(axis=0).astype(np.float32)
    x_std = np.where(x_std < 1e-6, 1.0, x_std).astype(np.float32)

    Xtr_n = ((X_train - x_mean) / x_std).astype(np.float32)
    Xva_n = ((X_val - x_mean) / x_std).astype(np.float32)

    ds_tr = TensorDataset(torch.from_numpy(Xtr_n), torch.from_numpy(Y_train.astype(np.float32)))
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    Xva_t = torch.from_numpy(Xva_n).to(device)
    Yva_t = torch.from_numpy(Y_val.astype(np.float32)).to(device)

    model = FactorMapperMLP(
        input_dim=X_train.shape[1],
        output_dim=Y_train.shape[1],
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    mse_fn = nn.MSELoss()
    cos_fn = nn.CosineEmbeddingLoss()

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            opt.zero_grad()
            pred = model(bx)
            loss = mse_fn(pred, by)
            if cosine_weight > 0:
                target_ones = torch.ones(bx.size(0), device=device)
                loss = loss + cosine_weight * cos_fn(pred, by, target_ones)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        model.eval()
        with torch.inference_mode():
            vp = model(Xva_t)
            v_mse = float(mse_fn(vp, Yva_t).item())
            v_loss = v_mse
            if cosine_weight > 0:
                v_cos = float(cos_fn(vp, Yva_t, torch.ones(Xva_t.size(0), device=device)).item())
                v_loss = v_mse + cosine_weight * v_cos
        sched.step(v_loss)
        history.append({"epoch": epoch, "train_loss": round(tr_loss_sum / max(1, n_batches), 5), "val_mse": round(v_mse, 5)})

        if v_loss < best_loss - 1e-6:
            best_loss = v_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    meta = {
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_val_loss": round(best_loss, 5),
        "x_mean": x_mean,
        "x_std": x_std,
        "history_tail": history[-5:],
        "hidden_dims": hidden_dims or [256, 128],
        "dropout": dropout,
        "weight_decay": weight_decay,
        "lr": lr,
        "cosine_weight": cosine_weight,
        "device": str(device),
    }
    return model, meta


def predict_mlp(model: FactorMapperMLP, X: np.ndarray, x_mean: np.ndarray, x_std: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    device = next(model.parameters()).device
    Xn = ((X - x_mean) / x_std).astype(np.float32)
    outs = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(Xn), batch_size):
            bx = torch.from_numpy(Xn[i : i + batch_size]).to(device)
            outs.append(model(bx).cpu().numpy().astype(np.float32))
    return np.vstack(outs) if outs else np.zeros((0, 0), dtype=np.float32)
