from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from torchvision import datasets, transforms

from gshuffle.functions.sampler import EnergyGraphSampler


def default_cifar10_root() -> str:
    root = os.path.expanduser("~/.cache/torch/cifar10_data")
    os.makedirs(root, exist_ok=True)
    return root


def build_sampler_from_cifar10_class_clustered(
    m: int,
    N: int,
    p: float,
    q: float,
    beta: float,
    metric: str = "TV",
    seed: Optional[int] = None,
    graph_seed: Optional[int] = None,
    shuffle_seed: Optional[int] = None,
    root: Optional[str] = None,
    chosen_labels: Optional[List[int]] = None,
):
    if graph_seed is None:
        graph_seed = 0 if seed is None else seed
    rng_root = root or default_cifar10_root()
    tfm = transforms.ToTensor()
    ds = datasets.CIFAR10(root=rng_root, train=True, download=True, transform=tfm)
    targets = np.asarray(ds.targets)

    label_to_indices: Dict[int, List[int]] = {}
    for i, lab in enumerate(targets):
        label_to_indices.setdefault(int(lab), []).append(i)

    eligible = [d for d, idxs in label_to_indices.items() if len(idxs) >= N]
    if chosen_labels is not None:
        if len(chosen_labels) != m:
            raise ValueError("chosen_labels must have length m.")
        for d in chosen_labels:
            if d not in label_to_indices or len(label_to_indices[d]) < N:
                raise ValueError(f"Class {d} has fewer than N={N} samples.")
        selected = list(chosen_labels)
    else:
        if len(eligible) < m:
            raise RuntimeError(f"Not enough CIFAR-10 classes with at least {N} samples.")
        selected = sorted(eligible[:m])

    X_list, y_list = [], []
    for d in selected:
        for idx in label_to_indices[d][:N]:
            img, lab = ds[idx]
            X_list.append(img.view(-1).numpy().astype(np.float32))
            y_list.append(int(lab))

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=int)
    sizes = [N] * m
    prob = np.full((m, m), q, dtype=float)
    np.fill_diagonal(prob, p)
    graph = nx.stochastic_block_model(sizes, prob, seed=graph_seed, directed=False, selfloops=False)
    node_to_index = {node: node for node in graph.nodes()}

    sampler = EnergyGraphSampler(
        G=graph,
        X=X,
        y=y,
        beta=beta,
        metric=metric,
        node_to_index=node_to_index,
        seed=shuffle_seed,
    )

    cluster_assignment = np.array([graph.nodes[i]["block"] for i in range(X.shape[0])], dtype=int)
    label_to_rows: Dict[int, List[int]] = {}
    for i, lab in enumerate(y.tolist()):
        label_to_rows.setdefault(lab, []).append(i)

    meta = {
        "selected_labels": selected,
        "graph": graph,
        "node_to_index": node_to_index,
        "cluster_assignment": cluster_assignment,
        "label_to_rows": label_to_rows,
    }
    return sampler, meta


def sample_cifar10_testset_aligned(
    sampler: EnergyGraphSampler,
    n: int,
    seed: int = 42,
    root: Optional[str] = None,
    class_filter: Optional[List[int]] = None,
    return_original: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    local_rng = np.random.default_rng(seed)
    rng_root = root or default_cifar10_root()
    tfm = transforms.ToTensor()
    dtest = datasets.CIFAR10(root=rng_root, train=False, download=True, transform=tfm)

    keep_classes = [int(x) for x in (sampler.enc_.keys() if class_filter is None else class_filter)]
    X_all, y_all = [], []
    for i in range(len(dtest)):
        img, lab = dtest[i]
        lab = int(lab)
        if lab in keep_classes:
            X_all.append(img.view(-1).numpy().astype(np.float32))
            y_all.append(lab)

    if len(X_all) < n:
        raise ValueError(f"Filtered test samples = {len(X_all)} < n={n}.")

    idx = local_rng.choice(len(X_all), size=n, replace=False)
    X = np.stack([X_all[i] for i in idx], axis=0)
    y_orig = np.array([y_all[i] for i in idx], dtype=int)
    try:
        y_enc = np.array([sampler.enc_[int(label)] for label in y_orig], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Test label {exc.args[0]} is not present in sampler encoding.") from exc
    if return_original:
        return X, y_enc, y_orig
    return X, y_enc
