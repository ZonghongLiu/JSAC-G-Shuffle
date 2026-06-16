from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gshuffle.functions.sampler import EnergyGraphSampler


class TwoLayerNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def random_walk_sgd_classifier(
    sampler: EnergyGraphSampler,
    max_iter: int,
    test_X: np.ndarray,
    test_y: np.ndarray,
    num_path: int = 5,
    P: Optional[np.ndarray] = None,
    X0: int = 0,
    lr: float = 1e-3,
    hidden: int = 256,
    device: Optional[str] = None,
    ema_alpha: Optional[float] = None,
    eval_every: int = 5,
    optimizer_name: str = "adam",
    weight_decay: float = 1e-4,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Random-walk SGD using the current data placement in ``sampler``."""
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    nodes = list(sampler.nodes)
    n = len(nodes)
    node_index = {v: i for i, v in enumerate(nodes)}
    deg = np.array([len(sampler.adj[v]) for v in nodes], dtype=np.int64)
    if not 0 <= X0 < n:
        raise ValueError(f"X0 must be in [0, {n}).")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    Xtest_t = torch.as_tensor(test_X, dtype=torch.float32, device=device)
    ytest_t = torch.as_tensor(test_y, dtype=torch.long, device=device)

    d = sampler.X.shape[1]
    k = int(np.max(sampler.y_enc)) + 1

    if P is not None:
        P = np.asarray(P, dtype=np.float64)
        row_cum = np.cumsum(P, axis=1)
        row_cum[:, -1] = 1.0

        def sample_next(i, rng):
            r = rng.random()
            return int(np.searchsorted(row_cum[i], r, side="left"))

    else:
        neigh = {i: [node_index[v] for v in sampler.adj[nodes[i]]] for i in range(n)}

        def sample_next(i, rng):
            if len(neigh[i]) == 0:
                return i
            j = int(rng.choice(neigh[i]))
            acc = min(1.0, deg[i] / max(deg[j], 1))
            return j if rng.random() < acc else i

    @torch.no_grad()
    def eval_error(model):
        logits = model(Xtest_t)
        pred = logits.argmax(dim=1)
        return (pred != ytest_t).float().mean().item()

    def get_sample_at(i_node):
        v = nodes[i_node]
        idx_row = sampler.data_at_node[v]
        x = sampler.X[idx_row]
        y = sampler.y_enc[idx_row]
        x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
        y_t = torch.as_tensor(y, dtype=torch.long, device=device)
        return x_t, y_t

    per_path_loss = np.zeros((num_path, max_iter), dtype=np.float64)
    per_path_err = np.zeros((num_path, max_iter), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for pth in range(num_path):
        if seed is not None:
            torch.manual_seed(seed + pth)
        model = TwoLayerNet(d, hidden, k).to(device)
        if optimizer_name.lower() == "sgd":
            optim = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        i = int(X0)
        last_err = eval_error(model)

        for t in range(max_iter):
            model.train()
            x_t, y_t = get_sample_at(i)
            optim.zero_grad()
            logits = model(x_t.view(1, -1))
            loss = loss_fn(logits, y_t.unsqueeze(0))
            loss.backward()
            optim.step()

            per_path_loss[pth, t] = float(loss.item())
            if t % eval_every == 0:
                last_err = eval_error(model)
            per_path_err[pth, t] = last_err
            i = sample_next(i, rng)

    mean_loss = per_path_loss.mean(axis=0)
    mean_err = per_path_err.mean(axis=0)

    if ema_alpha is not None and 0 < ema_alpha < 1:
        mean_loss = _ema(mean_loss, ema_alpha)
        mean_err = _ema(mean_err, ema_alpha)

    return {
        "mean_loss": mean_loss,
        "mean_error": mean_err,
        "per_path_loss": per_path_loss,
        "per_path_error": per_path_err,
    }


def _ema(arr: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(arr)
    state = 0.0
    for t, value in enumerate(arr):
        state = value if t == 0 else alpha * state + (1.0 - alpha) * value
        out[t] = state
    return out

