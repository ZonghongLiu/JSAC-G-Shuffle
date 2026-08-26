from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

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


class SmallCNN(nn.Module):
    """Compact 3-block CNN for 32x32 RGB inputs (e.g. CIFAR-10).

    No batch normalization: random-walk SGD trains with an effective
    batch size of one, under which BatchNorm statistics are degenerate.
    """

    def __init__(self, in_channels: int = 3, hidden: int = 256, out_dim: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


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
    model_factory: Optional[Callable[[int, int, int], nn.Module]] = None,
    input_shape: Optional[Tuple[int, ...]] = None,
) -> Dict[str, np.ndarray]:
    """Random-walk SGD using the current data placement in ``sampler``.

    ``model_factory(d, hidden, k)`` builds the model for each path (defaults to
    ``TwoLayerNet``). ``input_shape`` reshapes each flattened sample (e.g. to
    ``(3, 32, 32)``) before it is passed to the model; leave it ``None`` for
    flat-vector models.
    """
    if seed is not None:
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
    if input_shape is not None:
        Xtest_t = Xtest_t.view(-1, *input_shape)
    ytest_t = torch.as_tensor(test_y, dtype=torch.long, device=device)

    d = sampler.X.shape[1]
    k = sampler.k
    build_model = model_factory or (lambda d_, hidden_, k_: TwoLayerNet(d_, hidden_, k_))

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

    loss_fn = nn.CrossEntropyLoss()

    @torch.no_grad()
    def eval_metrics(model):
        model.eval()
        logits = model(Xtest_t)
        loss = loss_fn(logits, ytest_t).item()
        pred = logits.argmax(dim=1)
        error = (pred != ytest_t).float().mean().item()
        return loss, error

    def get_sample_at(i_node):
        v = nodes[i_node]
        idx_row = sampler.data_at_node[v]
        x = sampler.X[idx_row]
        y = sampler.y_enc[idx_row]
        x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
        x_t = x_t.view(1, *input_shape) if input_shape is not None else x_t.view(1, -1)
        y_t = torch.as_tensor(y, dtype=torch.long, device=device)
        return x_t, y_t

    per_path_train_loss = np.zeros((num_path, max_iter), dtype=np.float64)
    per_path_test_loss = np.zeros((num_path, max_iter + 1), dtype=np.float64)
    per_path_err = np.zeros((num_path, max_iter + 1), dtype=np.float64)
    per_path_visit_counts = np.zeros((num_path, k), dtype=np.int64)

    for pth in range(num_path):
        progress_marks = {
            max(1, int(round(max_iter * 0.4))): "40%",
            max(1, int(round(max_iter * 0.8))): "80%",
        }
        path_seed = None if seed is None else seed + pth
        if path_seed is not None:
            torch.manual_seed(path_seed)
        path_rng = np.random.default_rng(path_seed)
        model = build_model(d, hidden, k).to(device)
        if optimizer_name.lower() == "sgd":
            optim = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        i = int(X0)
        last_test_loss, last_err = eval_metrics(model)
        per_path_test_loss[pth, 0] = last_test_loss
        per_path_err[pth, 0] = last_err

        for t in range(max_iter):
            model.train()
            x_t, y_t = get_sample_at(i)
            per_path_visit_counts[pth, int(y_t.item())] += 1
            optim.zero_grad()
            logits = model(x_t)
            loss = loss_fn(logits, y_t.unsqueeze(0))
            loss.backward()
            optim.step()

            per_path_train_loss[pth, t] = float(loss.item())
            step = t + 1
            if step % eval_every == 0 or step == max_iter or step in progress_marks:
                last_test_loss, last_err = eval_metrics(model)
            per_path_test_loss[pth, step] = last_test_loss
            per_path_err[pth, step] = last_err
            if step in progress_marks:
                print(
                    f"[training] path {pth + 1}/{num_path}, "
                    f"iter {step}/{max_iter} ({progress_marks[step]}), "
                    f"accuracy={1.0 - last_err:.4f}",
                    flush=True,
                )
            i = sample_next(i, path_rng)

    mean_train_loss = per_path_train_loss.mean(axis=0)
    mean_loss = per_path_test_loss.mean(axis=0)
    mean_err = per_path_err.mean(axis=0)

    if ema_alpha is not None and 0 < ema_alpha < 1:
        mean_loss = _ema(mean_loss, ema_alpha)
        mean_err = _ema(mean_err, ema_alpha)
        mean_train_loss = _ema(mean_train_loss, ema_alpha)

    return {
        "mean_accuracy": 1.0 - mean_err,
        "mean_loss": mean_loss,
        "mean_train_loss": mean_train_loss,
        "mean_error": mean_err,
        "per_path_loss": per_path_test_loss,
        "per_path_train_loss": per_path_train_loss,
        "per_path_error": per_path_err,
        "per_path_visit_counts": per_path_visit_counts,
        "mean_visit_fraction": per_path_visit_counts.mean(axis=0) / max(max_iter, 1),
    }


def random_walk_sgd_classifier_notebook(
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
    """Notebook-compatible random-walk SGD.

    This intentionally preserves the original notebook semantics so paper
    figures can be reproduced before using the diagnostic training variant.
    In particular, ``mean_loss`` is the single-sample training loss along the
    walk, and test error is recorded on the notebook's original time grid.
    """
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
    per_path_visit_counts = np.zeros((num_path, k), dtype=np.int64)
    rng = np.random.default_rng(seed)

    for pth in range(num_path):
        progress_marks = {
            max(1, int(round(max_iter * 0.4))): "40%",
            max(1, int(round(max_iter * 0.8))): "80%",
        }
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
            per_path_visit_counts[pth, int(y_t.item())] += 1
            optim.zero_grad()
            logits = model(x_t.view(1, -1))
            loss = loss_fn(logits, y_t.unsqueeze(0))
            loss.backward()
            optim.step()

            per_path_loss[pth, t] = float(loss.item())
            step = t + 1
            if (t % eval_every) == 0 or step in progress_marks:
                last_err = eval_error(model)
            per_path_err[pth, t] = last_err
            if step in progress_marks:
                print(
                    f"[training] path {pth + 1}/{num_path}, "
                    f"iter {step}/{max_iter} ({progress_marks[step]}), "
                    f"accuracy={1.0 - last_err:.4f}",
                    flush=True,
                )

            i = sample_next(i, rng)

    mean_loss = per_path_loss.mean(axis=0)
    mean_err = per_path_err.mean(axis=0)

    if ema_alpha is not None and 0 < ema_alpha < 1:
        mean_loss = _ema(mean_loss, ema_alpha)
        mean_err = _ema(mean_err, ema_alpha)

    return {
        "mean_accuracy": 1.0 - mean_err,
        "mean_loss": mean_loss,
        "mean_error": mean_err,
        "per_path_loss": per_path_loss,
        "per_path_error": per_path_err,
        "per_path_visit_counts": per_path_visit_counts,
        "mean_visit_fraction": per_path_visit_counts.mean(axis=0) / max(max_iter, 1),
    }


def _ema(arr: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(arr)
    state = 0.0
    for t, value in enumerate(arr):
        state = value if t == 0 else alpha * state + (1.0 - alpha) * value
        out[t] = state
    return out
