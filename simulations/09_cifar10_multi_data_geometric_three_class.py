from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from torchvision import datasets, transforms

import _bootstrap  # noqa: F401
from gshuffle.data.cifar10 import default_cifar10_root
from gshuffle.data.geometric import (
    _knn_graph_from_positions,
    _regular_polygon_centers,
    _repair_connectivity_by_nearest_edges,
)
from gshuffle.utilities.config import load_simple_yaml
from gshuffle.utilities.experiment import add_common_args, resolve_seeds
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.plotting import save_accuracy_plot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MULTI_SIM_PATH = PROJECT_ROOT / "simulations" / "07_cifar10_multi_data_per_node.py"
_multi_spec = importlib.util.spec_from_file_location("cifar10_multi_data_per_node", _MULTI_SIM_PATH)
if _multi_spec is None or _multi_spec.loader is None:
    raise ImportError(f"Could not load {_MULTI_SIM_PATH}.")
_multi = importlib.util.module_from_spec(_multi_spec)
_multi_spec.loader.exec_module(_multi)
CountVectorNodeSampler = _multi.CountVectorNodeSampler
CIFAR_MULTI_PROFILES = _multi.CIFAR_MULTI_PROFILES
counts_dict = _multi.counts_dict
node_mixing_report = _multi.node_mixing_report
parse_target_distribution = _multi.parse_target_distribution
random_walk_train_count_vector_nodes = _multi.random_walk_train_count_vector_nodes
result_arrays = _multi.result_arrays
sample_cifar10_testset_for_sampler = _multi.sample_cifar10_testset_for_sampler


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "07_cifar10_multi_data_per_node.yaml"


def build_count_vector_cifar10_knn_geometric(
    nodes_per_class: int,
    samples_per_node: int,
    k: int,
    beta: float,
    metric: str,
    graph_seed: int,
    shuffle_seed: Optional[int],
    root: Optional[str],
    chosen_labels: List[int],
    shuffle_fraction: float,
    target_distribution: Optional[np.ndarray],
    cluster_separation: float,
    cluster_std: float,
) -> Tuple[CountVectorNodeSampler, Dict]:
    rng = np.random.default_rng(graph_seed)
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
    num_classes = len(chosen_labels)
    num_nodes = num_classes * nodes_per_class

    centers = _regular_polygon_centers(num_classes, cluster_separation)
    positions = np.zeros((num_nodes, 2), dtype=float)
    cluster_assignment = np.repeat(np.arange(num_classes), nodes_per_class)
    for block in range(num_classes):
        start, end = block * nodes_per_class, (block + 1) * nodes_per_class
        positions[start:end] = centers[block] + rng.normal(scale=cluster_std, size=(nodes_per_class, 2))

    graph = _knn_graph_from_positions(positions, k=k)
    for node, block in enumerate(cluster_assignment.tolist()):
        graph.nodes[node]["block"] = int(block)
        graph.nodes[node]["pos"] = positions[node].tolist()
    graph, repair_edges, component_sizes_before_repair = _repair_connectivity_by_nearest_edges(graph, positions)
    if not nx.is_connected(graph):
        raise RuntimeError("The kNN geometric graph must be connected after repair.")

    indices_at_node: Dict[int, List[int]] = {}
    row = 0
    for block in range(num_classes):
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
        "positions": positions,
        "centers": centers,
        "cluster_assignment": cluster_assignment,
        "geometric_graph": {
            "type": "knn_random_geometric",
            "clusters": num_classes,
            "nodes_per_cluster": nodes_per_class,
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


def build_parser(config_defaults: Optional[Dict] = None) -> argparse.ArgumentParser:
    parser = add_common_args(
        argparse.ArgumentParser(description="Three-class CIFAR-10 multi-data-node G-Shuffle on a kNN geometric graph.")
    )
    parser.set_defaults(profile="quick")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--cifar-root", default=None)
    parser.add_argument("--nodes-per-class", type=int, default=100)
    parser.add_argument("--samples-per-node", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shuffle-fraction", type=float, default=1.0)
    parser.add_argument("--classes", type=int, nargs=3, default=[0, 1, 2])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--cluster-separation", type=float, default=3.0)
    parser.add_argument("--cluster-std", type=float, default=0.35)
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
        defaults = dict(config_defaults)
        defaults.pop("classes", None)
        parser.set_defaults(**defaults)
    return parser


def parse_args() -> Tuple[argparse.Namespace, Dict]:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    config_args, _ = config_parser.parse_known_args()
    config = load_simple_yaml(config_args.config) if config_args.config else {}
    parser = build_parser(config)
    args = parser.parse_args()
    if len(args.classes) != 3:
        raise ValueError("This simulation is fixed to exactly three CIFAR-10 classes.")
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
    out_dir = ensure_results_dir("09_cifar10_multi_data_geometric_three_class")

    print(
        "[setup] "
        f"profile={args.profile}, max_iter={cfg['max_iter']}, "
        f"paths={cfg['num_path_before']}+{cfg['num_path_after']}, "
        f"test_size={cfg['test_size']}, nodes_per_class={args.nodes_per_class}, "
        f"samples_per_node={args.samples_per_node}, batch_size={args.batch_size}, "
        f"k={args.k}, classes={args.classes}",
        flush=True,
    )
    sampler, meta = build_count_vector_cifar10_knn_geometric(
        nodes_per_class=args.nodes_per_class,
        samples_per_node=args.samples_per_node,
        k=args.k,
        beta=args.beta,
        metric=args.metric,
        graph_seed=seeds["graph_seed"],
        shuffle_seed=seeds["shuffle_seed"],
        root=data_root,
        chosen_labels=args.classes,
        shuffle_fraction=args.shuffle_fraction,
        target_distribution=target,
        cluster_separation=args.cluster_separation,
        cluster_std=args.cluster_std,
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
    save_npz(
        out_dir / "geometry.npz",
        positions=meta["positions"],
        centers=meta["centers"],
        cluster_assignment=meta["cluster_assignment"],
    )
    save_accuracy_plot(
        named,
        "CIFAR-10 Multi-Data Nodes on kNN Geometric Graph",
        out_dir / "accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    save_json(
        out_dir / "summary.json",
        {
            "experiment": "cifar10_multi_data_geometric_three_class",
            "selected_labels": meta["selected_labels"],
            "nodes_per_class": args.nodes_per_class,
            "samples_per_node": args.samples_per_node,
            "batch_size": args.batch_size,
            "shuffle_fraction": args.shuffle_fraction,
            "subset_size": sampler.subset_size,
            "total_train_samples": meta["total_train_samples"],
            "geometric_graph": meta["geometric_graph"],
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
