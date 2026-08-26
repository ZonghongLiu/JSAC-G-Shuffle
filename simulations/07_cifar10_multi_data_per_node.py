from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms

import _bootstrap  # noqa: F401
from gshuffle.data.cifar10 import default_cifar10_root
from gshuffle.functions.training import SmallCNN, _ema
from gshuffle.utilities.config import load_simple_yaml
from gshuffle.utilities.experiment import add_common_args, resolve_seeds
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.plotting import save_accuracy_plot


CIFAR_MULTI_PROFILES = {
    "quick": dict(max_iter=200, num_path_before=3, num_path_after=3, test_size=100, eval_every=10, shuffle_steps=200),
    "notebook": dict(max_iter=200, num_path_before=3, num_path_after=3, test_size=100, eval_every=10, shuffle_steps=200),
    "paper": dict(max_iter=10000, num_path_before=10, num_path_after=10, test_size=200, eval_every=20, shuffle_steps=10000),
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "07_cifar10_multi_data_per_node.yaml"


class CountVectorNodeSampler:
    """Multi-data node placement with count-vector TV/KL energy."""

    def __init__(
        self,
        G,
        X: np.ndarray,
        y: np.ndarray,
        indices_at_node: Dict[int, List[int]],
        beta: float,
        metric: str,
        shuffle_fraction: float,
        target_distribution: Optional[np.ndarray] = None,
        shuffle_seed: Optional[int] = None,
    ):
        if not 0 < shuffle_fraction <= 1:
            raise ValueError("shuffle_fraction must be in (0, 1].")
        self.G = G
        self.X = np.asarray(X)
        self.y_raw = np.asarray(y)
        self.adj = {u: list(G.neighbors(u)) for u in G.nodes()}
        self.nodes = list(self.adj.keys())
        self.edges = [tuple(edge) for edge in G.edges()]
        if not self.edges:
            raise ValueError("Graph must have at least one edge for local shuffling.")

        self.indices_at_node = {node: list(rows) for node, rows in indices_at_node.items()}
        node_sizes = {len(rows) for rows in self.indices_at_node.values()}
        if len(node_sizes) != 1:
            raise ValueError("All nodes must hold the same number of samples.")
        self.samples_per_node = node_sizes.pop()
        self.subset_size = max(1, int(round(shuffle_fraction * self.samples_per_node)))
        self.subset_size = min(self.subset_size, self.samples_per_node)

        classes = np.unique(self.y_raw)
        self.classes_ = classes
        self.k = len(classes)
        self.enc_ = {c: i for i, c in enumerate(classes)}
        self.dec_ = {i: c for i, c in enumerate(classes)}
        self.y_enc = np.vectorize(self.enc_.get)(self.y_raw)

        self.beta = float(beta)
        self.metric = metric.upper()
        if self.metric not in {"TV", "KL"}:
            raise ValueError("Multi-data node energy supports only TV and KL.")
        if target_distribution is None:
            self.target = np.full(self.k, 1.0 / self.k, dtype=float)
        else:
            target = np.asarray(target_distribution, dtype=float)
            if target.shape != (self.k,):
                raise ValueError(f"target_distribution must have shape ({self.k},).")
            if np.any(target <= 0):
                raise ValueError("target_distribution must be strictly positive for KL.")
            self.target = target / target.sum()

        self.py_rng = random.Random(shuffle_seed) if shuffle_seed is not None else random.Random()
        self.np_rng = np.random.default_rng(shuffle_seed)
        self.counts_at_node = {node: self._count_rows(rows) for node, rows in self.indices_at_node.items()}
        self.energy_trace: List[float] = []
        self.time_trace: List[int] = []

    def _count_rows(self, rows: List[int]) -> np.ndarray:
        labels = self.y_enc[np.asarray(rows, dtype=int)]
        return np.bincount(labels, minlength=self.k).astype(int)

    def _local_count(self, node: int) -> np.ndarray:
        count = self.counts_at_node[node].astype(float).copy()
        for neigh in self.adj[node]:
            count += self.counts_at_node[neigh]
        return count

    def node_energy(self, node: int) -> float:
        count = self._local_count(node)
        p = count / count.sum()
        if self.metric == "TV":
            return float(0.5 * np.abs(p - self.target).sum())
        mask = p > 0
        return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(self.target[mask]))))

    def total_energy(self) -> float:
        return sum(self.node_energy(node) for node in self.nodes)

    def _affected_nodes(self, u: int, v: int) -> List[int]:
        affected = {u, v}
        affected.update(self.adj[u])
        affected.update(self.adj[v])
        return list(affected)

    def _local_energy_sum(self, nodes: List[int]) -> float:
        return sum(self.node_energy(node) for node in nodes)

    def _sample_subset_positions(self, node: int) -> np.ndarray:
        return self.np_rng.choice(self.samples_per_node, size=self.subset_size, replace=False)

    def _subset_count(self, node: int, positions: np.ndarray) -> np.ndarray:
        rows = [self.indices_at_node[node][int(pos)] for pos in positions]
        return self._count_rows(rows)

    def _swap_subsets(self, u: int, pos_u: np.ndarray, v: int, pos_v: np.ndarray) -> None:
        rows_u = [self.indices_at_node[u][int(pos)] for pos in pos_u]
        rows_v = [self.indices_at_node[v][int(pos)] for pos in pos_v]
        for pos, row in zip(pos_u, rows_v):
            self.indices_at_node[u][int(pos)] = row
        for pos, row in zip(pos_v, rows_u):
            self.indices_at_node[v][int(pos)] = row

    @staticmethod
    def _acceptance_probability(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        ex = math.exp(x)
        return ex / (1.0 + ex)

    def _check_counts(self) -> None:
        for node, rows in self.indices_at_node.items():
            actual = self._count_rows(rows)
            if not np.array_equal(actual, self.counts_at_node[node]):
                raise RuntimeError(f"Count vector mismatch at node {node}.")

    def kawasaki_run(self, steps: int, max_edge_draws_per_step: int = 1) -> Dict[str, float]:
        if max_edge_draws_per_step < 1:
            raise ValueError("max_edge_draws_per_step must be >= 1.")
        self.energy_trace = [self.total_energy()]
        self.time_trace = [0]
        current_energy = self.energy_trace[-1]
        accepted = 0
        tried = 0
        skipped_same_subset = 0
        failed_to_find_proposal = 0

        for step in range(1, steps + 1):
            proposal = None
            for _ in range(max_edge_draws_per_step):
                u, v = self.py_rng.choice(self.edges)
                pos_u = self._sample_subset_positions(u)
                pos_v = self._sample_subset_positions(v)
                count_u = self._subset_count(u, pos_u)
                count_v = self._subset_count(v, pos_v)
                if np.array_equal(count_u, count_v):
                    skipped_same_subset += 1
                    continue
                proposal = (u, v, pos_u, pos_v, count_u, count_v)
                break

            if proposal is None:
                failed_to_find_proposal += 1
                self.energy_trace.append(current_energy)
                self.time_trace.append(step)
                continue
            u, v, pos_u, pos_v, count_u, count_v = proposal

            affected = self._affected_nodes(u, v)
            before = self._local_energy_sum(affected)

            self._swap_subsets(u, pos_u, v, pos_v)
            self.counts_at_node[u] = self.counts_at_node[u] - count_u + count_v
            self.counts_at_node[v] = self.counts_at_node[v] - count_v + count_u
            after = self._local_energy_sum(affected)
            tried += 1

            p_accept = self._acceptance_probability(self.beta * (before - after))
            if self.np_rng.random() < p_accept:
                accepted += 1
                current_energy += after - before
            else:
                self._swap_subsets(u, pos_u, v, pos_v)
                self.counts_at_node[u] = self.counts_at_node[u] + count_u - count_v
                self.counts_at_node[v] = self.counts_at_node[v] + count_v - count_u

            self.energy_trace.append(current_energy)
            self.time_trace.append(step)
            if step % 200 == 0:
                print(
                    f"[shuffle] step {step}/{steps}, accepted={accepted}, tried={tried}, "
                    f"skipped_same_subset={skipped_same_subset}, "
                    f"failed_to_find_proposal={failed_to_find_proposal}, "
                    f"accept_rate={accepted / tried if tried else 0.0:.3f}, energy={current_energy:.6f}",
                    flush=True,
                )

        self._check_counts()
        return {
            "accepted": accepted,
            "tried": tried,
            "skipped_same_subset": skipped_same_subset,
            "failed_to_find_proposal": failed_to_find_proposal,
            "max_edge_draws_per_step": max_edge_draws_per_step,
            "accept_rate": accepted / tried if tried else 0.0,
            "energy": current_energy,
        }


def parse_target_distribution(raw: Optional[str], k: int) -> Optional[np.ndarray]:
    if raw is None:
        return None
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != k:
        raise ValueError(f"--target-distribution must contain {k} comma-separated values.")
    return np.asarray(parts, dtype=float)


def build_count_vector_cifar10(
    nodes_per_class: int,
    samples_per_node: int,
    p: float,
    q: float,
    beta: float,
    metric: str,
    graph_seed: int,
    shuffle_seed: Optional[int],
    root: Optional[str],
    chosen_labels: List[int],
    shuffle_fraction: float,
    target_distribution: Optional[np.ndarray],
) -> Tuple[CountVectorNodeSampler, Dict]:
    rng_root = root or default_cifar10_root()
    ds = datasets.CIFAR10(root=rng_root, train=True, download=True, transform=transforms.ToTensor())
    targets = np.asarray(ds.targets)

    total_per_class = nodes_per_class * samples_per_node
    label_to_indices: Dict[int, List[int]] = {}
    for i, lab in enumerate(targets):
        label_to_indices.setdefault(int(lab), []).append(i)

    X_list, y_list = [], []
    for label in chosen_labels:
        if len(label_to_indices.get(label, [])) < total_per_class:
            raise ValueError(f"Class {label} has fewer than {total_per_class} samples.")
        for idx in label_to_indices[label][:total_per_class]:
            img, lab = ds[idx]
            X_list.append(img.view(-1).numpy().astype(np.float32))
            y_list.append(int(lab))

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=int)
    m = len(chosen_labels)
    sizes = [nodes_per_class] * m
    prob = np.full((m, m), q, dtype=float)
    np.fill_diagonal(prob, p)
    graph = nx.stochastic_block_model(sizes, prob, seed=graph_seed, directed=False, selfloops=False)

    indices_at_node: Dict[int, List[int]] = {}
    row = 0
    for block in range(m):
        for local_node in range(nodes_per_class):
            node = block * nodes_per_class + local_node
            indices_at_node[node] = list(range(row, row + samples_per_node))
            row += samples_per_node

    sampler = CountVectorNodeSampler(
        graph,
        X,
        y,
        indices_at_node=indices_at_node,
        beta=beta,
        metric=metric,
        shuffle_fraction=shuffle_fraction,
        target_distribution=target_distribution,
        shuffle_seed=shuffle_seed,
    )
    return sampler, {
        "selected_labels": chosen_labels,
        "nodes_per_class": nodes_per_class,
        "samples_per_node": samples_per_node,
        "total_train_samples": len(y),
        "num_edges": graph.number_of_edges(),
    }


def sample_cifar10_testset_for_sampler(sampler: CountVectorNodeSampler, n: int, seed: int, root: Optional[str]):
    rng = np.random.default_rng(seed)
    rng_root = root or default_cifar10_root()
    dtest = datasets.CIFAR10(root=rng_root, train=False, download=True, transform=transforms.ToTensor())
    keep = set(int(x) for x in sampler.enc_.keys())

    X_all, y_all = [], []
    for i in range(len(dtest)):
        img, lab = dtest[i]
        lab = int(lab)
        if lab in keep:
            X_all.append(img.view(-1).numpy().astype(np.float32))
            y_all.append(lab)
    idx = rng.choice(len(X_all), size=n, replace=False)
    X = np.stack([X_all[i] for i in idx], axis=0)
    y_orig = np.array([y_all[i] for i in idx], dtype=int)
    y_enc = np.array([sampler.enc_[int(label)] for label in y_orig], dtype=int)
    return X, y_enc, y_orig


def random_walk_train_count_vector_nodes(
    sampler: CountVectorNodeSampler,
    max_iter: int,
    test_X: np.ndarray,
    test_y: np.ndarray,
    num_path: int,
    lr: float,
    hidden: int,
    batch_size: int,
    eval_every: int,
    optimizer_name: str,
    weight_decay: float,
    momentum: float,
    device: Optional[str],
    seed: Optional[int],
    ema_alpha: Optional[float],
    phase_name: str,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    nodes = list(sampler.nodes)
    node_index = {node: i for i, node in enumerate(nodes)}
    deg = np.array([len(sampler.adj[node]) for node in nodes], dtype=np.int64)
    neigh = {i: [node_index[v] for v in sampler.adj[nodes[i]]] for i in range(len(nodes))}

    Xtest_t = torch.as_tensor(test_X, dtype=torch.float32, device=device).view(-1, 3, 32, 32)
    ytest_t = torch.as_tensor(test_y, dtype=torch.long, device=device)
    loss_fn = nn.CrossEntropyLoss()

    @torch.no_grad()
    def eval_metrics(model):
        model.eval()
        logits = model(Xtest_t)
        loss = loss_fn(logits, ytest_t).item()
        pred = logits.argmax(dim=1)
        error = (pred != ytest_t).float().mean().item()
        return loss, error

    def sample_next(i, rng):
        if not neigh[i]:
            return i
        j = int(rng.choice(neigh[i]))
        acc = min(1.0, deg[i] / max(deg[j], 1))
        return j if rng.random() < acc else i

    per_path_test_loss = np.zeros((num_path, max_iter + 1), dtype=np.float64)
    per_path_err = np.zeros((num_path, max_iter + 1), dtype=np.float64)
    per_path_train_loss = np.zeros((num_path, max_iter), dtype=np.float64)
    per_path_visit_counts = np.zeros((num_path, sampler.k), dtype=np.int64)

    for pth in range(num_path):
        path_seed = None if seed is None else seed + pth
        if path_seed is not None:
            torch.manual_seed(path_seed)
        rng = np.random.default_rng(path_seed)
        model = SmallCNN(in_channels=3, hidden=hidden, out_dim=sampler.k).to(device)
        if optimizer_name.lower() == "adam":
            optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name.lower() == "sgd":
            optim = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            raise ValueError("optimizer_name must be 'adam' or 'sgd'.")
        i = 0
        print(
            f"[training:{phase_name}] starting path {pth + 1}/{num_path}, "
            f"max_iter={max_iter}, batch_size={batch_size}",
            flush=True,
        )
        last_test_loss, last_err = eval_metrics(model)
        per_path_test_loss[pth, 0] = last_test_loss
        per_path_err[pth, 0] = last_err
        progress_marks = {
            max(1, int(round(max_iter * 0.4))): "40%",
            max(1, int(round(max_iter * 0.8))): "80%",
        }

        for t in range(max_iter):
            model.train()
            node = nodes[i]
            rows = np.asarray(sampler.indices_at_node[node], dtype=int)
            batch_rows = rng.choice(rows, size=batch_size, replace=batch_size > len(rows))
            labels = sampler.y_enc[batch_rows].astype(int)
            x_t = torch.as_tensor(sampler.X[batch_rows], dtype=torch.float32, device=device).view(-1, 3, 32, 32)
            y_t = torch.as_tensor(labels, dtype=torch.long, device=device)
            per_path_visit_counts[pth] += np.bincount(labels, minlength=sampler.k)

            optim.zero_grad()
            logits = model(x_t)
            loss = loss_fn(logits, y_t)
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
                    f"[training:{phase_name}] path {pth + 1}/{num_path}, iter {step}/{max_iter} "
                    f"({progress_marks[step]}), accuracy={1.0 - last_err:.4f}",
                    flush=True,
                )
            i = sample_next(i, rng)

    mean_loss = per_path_test_loss.mean(axis=0)
    mean_err = per_path_err.mean(axis=0)
    mean_train_loss = per_path_train_loss.mean(axis=0)
    if ema_alpha is not None and 0 < ema_alpha < 1:
        mean_loss = _ema(mean_loss, ema_alpha)
        mean_err = _ema(mean_err, ema_alpha)
        mean_train_loss = _ema(mean_train_loss, ema_alpha)
    return {
        "mean_accuracy": 1.0 - mean_err,
        "mean_error": mean_err,
        "mean_loss": mean_loss,
        "mean_train_loss": mean_train_loss,
        "per_path_error": per_path_err,
        "per_path_loss": per_path_test_loss,
        "per_path_train_loss": per_path_train_loss,
        "per_path_visit_counts": per_path_visit_counts,
        "mean_visit_fraction": per_path_visit_counts.mean(axis=0) / max(max_iter * batch_size, 1),
    }


def result_arrays(named_results):
    arrays = {}
    for label, res in named_results:
        key = label.lower().replace(" ", "_").replace("-", "_")
        arrays[f"{key}_mean_accuracy"] = res["mean_accuracy"]
        arrays[f"{key}_mean_error"] = res["mean_error"]
        arrays[f"{key}_mean_loss"] = res["mean_loss"]
        arrays[f"{key}_mean_train_loss"] = res["mean_train_loss"]
        arrays[f"{key}_mean_visit_fraction"] = res["mean_visit_fraction"]
    return arrays


def counts_dict(values) -> dict:
    labels, counts = np.unique(np.asarray(values), return_counts=True)
    return {int(label): int(count) for label, count in zip(labels, counts)}


def node_mixing_report(sampler: CountVectorNodeSampler) -> Dict[str, float]:
    counts = np.array([sampler.counts_at_node[node] for node in sampler.nodes])
    pure_fraction = float((np.count_nonzero(counts, axis=1) == 1).mean())
    majority_fraction = counts.max(axis=1) / counts.sum(axis=1)
    return {
        "pure_node_fraction": pure_fraction,
        "mixed_node_fraction": 1.0 - pure_fraction,
        "avg_node_majority_fraction": float(majority_fraction.mean()),
        "total_energy": float(sampler.total_energy()),
    }


def build_parser(config_defaults: Optional[Dict] = None) -> argparse.ArgumentParser:
    parser = add_common_args(argparse.ArgumentParser(description="CIFAR-10 count-vector multi-data-node G-Shuffle."))
    parser.set_defaults(profile="quick")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--cifar-root", default=None)
    parser.add_argument("--nodes-per-class", type=int, default=100)
    parser.add_argument("--samples-per-node", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shuffle-fraction", type=float, default=1.0)
    parser.add_argument("--classes", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--p", type=float, default=0.5)
    parser.add_argument("--q", type=float, default=0.0001)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--metric", choices=["TV", "KL"], default="TV")
    parser.add_argument("--target-distribution", default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--shuffle-steps", type=int, default=None)
    parser.add_argument("--max-edge-draws-per-step", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--num-path-before", type=int, default=None)
    parser.add_argument("--num-path-after", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    if config_defaults:
        parser.set_defaults(**config_defaults)
    return parser


def parse_args() -> Tuple[argparse.Namespace, Dict]:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    config_args, _ = config_parser.parse_known_args()
    config = load_simple_yaml(config_args.config) if config_args.config else {}
    parser = build_parser(config)
    args = parser.parse_args()
    return args, config


def main() -> None:
    args, config = parse_args()

    seeds = resolve_seeds(args)
    cfg = dict(CIFAR_MULTI_PROFILES[args.profile])
    if args.max_iter is not None:
        cfg["max_iter"] = args.max_iter
    if args.num_path_before is not None:
        cfg["num_path_before"] = args.num_path_before
    if args.num_path_after is not None:
        cfg["num_path_after"] = args.num_path_after
    if args.test_size is not None:
        cfg["test_size"] = args.test_size
    if args.eval_every is not None:
        cfg["eval_every"] = args.eval_every
    shuffle_steps = args.shuffle_steps or cfg["shuffle_steps"]
    cfg["shuffle_steps"] = shuffle_steps
    data_root = args.cifar_root or args.mnist_root
    target = parse_target_distribution(args.target_distribution, len(args.classes))
    out_dir = ensure_results_dir("07_cifar10_multi_data_per_node")

    print(
        "[setup] "
        f"profile={args.profile}, max_iter={cfg['max_iter']}, "
        f"paths={cfg['num_path_before']}+{cfg['num_path_after']}, "
        f"test_size={cfg['test_size']}, nodes_per_class={args.nodes_per_class}, "
        f"samples_per_node={args.samples_per_node}, batch_size={args.batch_size}",
        flush=True,
    )
    sampler, meta = build_count_vector_cifar10(
        nodes_per_class=args.nodes_per_class,
        samples_per_node=args.samples_per_node,
        p=args.p,
        q=args.q,
        beta=args.beta,
        metric=args.metric,
        graph_seed=seeds["graph_seed"],
        shuffle_seed=seeds["shuffle_seed"],
        root=data_root,
        chosen_labels=args.classes,
        shuffle_fraction=args.shuffle_fraction,
        target_distribution=target,
    )
    Xtest, ytest, ytest_original = sample_cifar10_testset_for_sampler(
        sampler, n=cfg["test_size"], seed=seeds["test_seed"], root=data_root
    )
    mixing_before = node_mixing_report(sampler)

    common = dict(
        max_iter=cfg["max_iter"],
        test_X=Xtest,
        test_y=ytest,
        lr=args.lr,
        hidden=256,
        batch_size=args.batch_size,
        eval_every=cfg["eval_every"],
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        device=args.device,
        seed=seeds["train_seed"],
        ema_alpha=0.9,
    )
    print("[phase] training before shuffle", flush=True)
    before = random_walk_train_count_vector_nodes(
        sampler, num_path=cfg["num_path_before"], phase_name="before", **common
    )
    print(f"[phase] shuffling for {shuffle_steps} steps", flush=True)
    shuffle_summary = sampler.kawasaki_run(
        steps=shuffle_steps,
        max_edge_draws_per_step=args.max_edge_draws_per_step,
    )
    mixing_after = node_mixing_report(sampler)
    print("[phase] training after shuffle", flush=True)
    after = random_walk_train_count_vector_nodes(
        sampler, num_path=cfg["num_path_after"], phase_name="after", **common
    )

    named = [("Before Shuffling", before), ("After Shuffling", after)]
    save_npz(out_dir / "curves.npz", **result_arrays(named))
    save_accuracy_plot(
        named,
        "CIFAR-10 Multi-Data Nodes Before and After G-Shuffle",
        out_dir / "accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    save_json(
        out_dir / "summary.json",
        {
            "experiment": "cifar10_multi_data_per_node",
            "selected_labels": meta["selected_labels"],
            "nodes_per_class": args.nodes_per_class,
            "samples_per_node": args.samples_per_node,
            "batch_size": args.batch_size,
            "shuffle_fraction": args.shuffle_fraction,
            "subset_size": sampler.subset_size,
            "total_train_samples": meta["total_train_samples"],
            "num_edges": meta["num_edges"],
            "metric": args.metric,
            "optimizer": args.optimizer,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "momentum": args.momentum,
            "target_distribution": sampler.target,
            "test_original_counts": counts_dict(ytest_original),
            "test_encoded_counts": counts_dict(ytest),
            "shuffle_steps": shuffle_steps,
            "max_edge_draws_per_step": args.max_edge_draws_per_step,
            "shuffle_summary": shuffle_summary,
            "mixing_before": mixing_before,
            "mixing_after": mixing_after,
            "final_accuracy_before": float(before["mean_accuracy"][-1]),
            "final_accuracy_after": float(after["mean_accuracy"][-1]),
            "profile": args.profile,
            "resolved_profile": cfg,
            "config": str(args.config),
            "config_values": config,
            "seeds": seeds,
            "data_root": data_root,
        },
    )
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
