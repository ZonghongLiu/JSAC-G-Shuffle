from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from torchvision import datasets, transforms

from gshuffle.data.mnist import default_mnist_root
from gshuffle.functions.sampler import EnergyGraphSampler


def _regular_polygon_centers(m: int, separation: float) -> np.ndarray:
    if m < 1:
        raise ValueError("m must be positive.")
    if separation <= 0:
        raise ValueError("separation must be positive.")
    if m == 1:
        return np.zeros((1, 2), dtype=float)
    angles = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
    unit_centers = np.column_stack([np.cos(angles), np.sin(angles)])
    radius = separation / (2.0 * np.sin(np.pi / m))
    return radius * unit_centers


def _knn_graph_from_positions(positions: np.ndarray, k: int) -> nx.Graph:
    if k <= 0:
        raise ValueError("k must be positive.")
    n = positions.shape[0]
    if k >= n:
        raise ValueError("k must be smaller than the number of nodes.")

    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)

    for node in range(n):
        nearest = np.argpartition(distances[node], kth=k - 1)[:k]
        for neighbor in nearest:
            graph.add_edge(node, int(neighbor))
    return graph


def _repair_connectivity_by_nearest_edges(
    graph: nx.Graph,
    positions: np.ndarray,
) -> Tuple[nx.Graph, List[Tuple[int, int, float]], List[int]]:
    component_sizes = [len(component) for component in nx.connected_components(graph)]
    repair_edges: List[Tuple[int, int, float]] = []

    while not nx.is_connected(graph):
        components = [list(component) for component in nx.connected_components(graph)]
        components.sort(key=len, reverse=True)
        base = components[0]

        best_edge: Optional[Tuple[int, int, float]] = None
        for component in components[1:]:
            base_positions = positions[base]
            component_positions = positions[component]
            distances = np.linalg.norm(base_positions[:, None, :] - component_positions[None, :, :], axis=2)
            i, j = np.unravel_index(np.argmin(distances), distances.shape)
            candidate = (base[i], component[j], float(distances[i, j]))
            if best_edge is None or candidate[2] < best_edge[2]:
                best_edge = candidate

        if best_edge is None:
            raise RuntimeError("Could not find an edge to repair graph connectivity.")
        u, v, distance = best_edge
        graph.add_edge(u, v)
        repair_edges.append((int(u), int(v), distance))

    return graph, repair_edges, component_sizes


def build_sampler_from_mnist_knn_geometric_clustered(
    m: int,
    N: int,
    k: int,
    beta: float,
    metric: str = "TV",
    cluster_separation: float = 3.0,
    cluster_std: float = 0.35,
    seed: Optional[int] = None,
    graph_seed: Optional[int] = None,
    shuffle_seed: Optional[int] = None,
    root: Optional[str] = None,
    chosen_labels: Optional[List[int]] = None,
):
    if graph_seed is None:
        graph_seed = 0 if seed is None else seed

    rng = np.random.default_rng(graph_seed)
    rng_root = root or default_mnist_root()
    tfm = transforms.ToTensor()
    ds = datasets.MNIST(root=rng_root, train=True, download=True, transform=tfm)
    targets = ds.targets.cpu().numpy()

    label_to_indices: Dict[int, List[int]] = {}
    for i, lab in enumerate(targets):
        label_to_indices.setdefault(int(lab), []).append(i)

    eligible = [d for d, idxs in label_to_indices.items() if len(idxs) >= N]
    if chosen_labels is not None:
        if len(chosen_labels) != m:
            raise ValueError("chosen_labels must have length m.")
        for d in chosen_labels:
            if d not in label_to_indices or len(label_to_indices[d]) < N:
                raise ValueError(f"Digit {d} has fewer than N={N} samples.")
        selected = list(chosen_labels)
    else:
        if len(eligible) < m:
            raise RuntimeError(f"Not enough MNIST classes with at least {N} samples.")
        selected = sorted(eligible[:m])

    X_list, y_list = [], []
    for d in selected:
        for idx in label_to_indices[d][:N]:
            img, lab = ds[idx]
            X_list.append(img.view(-1).numpy().astype(np.float32))
            y_list.append(int(lab))

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=int)

    centers = _regular_polygon_centers(m, cluster_separation)
    positions = np.zeros((m * N, 2), dtype=float)
    cluster_assignment = np.repeat(np.arange(m), N)
    for block in range(m):
        start, end = block * N, (block + 1) * N
        positions[start:end] = centers[block] + rng.normal(scale=cluster_std, size=(N, 2))

    graph = _knn_graph_from_positions(positions, k=k)
    for node, block in enumerate(cluster_assignment.tolist()):
        graph.nodes[node]["block"] = int(block)
        graph.nodes[node]["pos"] = positions[node].tolist()

    graph, repair_edges, component_sizes_before_repair = _repair_connectivity_by_nearest_edges(graph, positions)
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

    label_to_rows: Dict[int, List[int]] = {}
    for i, lab in enumerate(y.tolist()):
        label_to_rows.setdefault(lab, []).append(i)

    meta = {
        "selected_labels": selected,
        "graph": graph,
        "node_to_index": node_to_index,
        "cluster_assignment": cluster_assignment,
        "label_to_rows": label_to_rows,
        "positions": positions,
        "centers": centers,
        "geometric_graph": {
            "type": "knn_random_geometric",
            "clusters": m,
            "nodes_per_cluster": N,
            "k": k,
            "cluster_separation": cluster_separation,
            "cluster_std": cluster_std,
            "connected": nx.is_connected(graph),
            "component_sizes_before_repair": component_sizes_before_repair,
            "num_components_before_repair": len(component_sizes_before_repair),
            "repair_edges": repair_edges,
            "num_repair_edges": len(repair_edges),
            "num_edges": graph.number_of_edges(),
        },
    }
    return sampler, meta
