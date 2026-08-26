from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from torchvision import datasets, transforms

import _bootstrap  # noqa: F401
from gshuffle.data.cifar10 import default_cifar10_root
from gshuffle.utilities.config import load_simple_yaml
from gshuffle.utilities.experiment import add_common_args, resolve_seeds
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.plotting import save_accuracy_plot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "07_cifar10_multi_data_per_node.yaml"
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


AGGREGATE_KEYS = ("mean_accuracy", "mean_error", "mean_loss", "mean_train_loss", "mean_visit_fraction")


def parse_probabilities(raw: str, clusters: int) -> List[float]:
    probs = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(probs) != clusters:
        raise ValueError(f"Expected {clusters} comma-separated probabilities.")
    if any(p < 0.0 or p > 1.0 for p in probs):
        raise ValueError("Binomial probabilities must be in [0, 1].")
    return probs


def _next_class_index(
    label_to_indices: Dict[int, List[int]],
    cursors: Dict[int, int],
    label: int,
    rng: np.random.Generator,
) -> Tuple[int, bool]:
    indices = label_to_indices[label]
    cursor = cursors[label]
    if cursor < len(indices):
        cursors[label] = cursor + 1
        return indices[cursor], False
    return int(rng.choice(indices)), True


def build_count_vector_cifar10_binomial(
    nodes_per_cluster: int,
    samples_per_node: int,
    graph_p: float,
    graph_q: float,
    beta: float,
    metric: str,
    graph_seed: int,
    shuffle_seed: Optional[int],
    root: Optional[str],
    chosen_labels: List[int],
    cluster_class1_probs: List[float],
    shuffle_fraction: float,
    target_distribution: Optional[np.ndarray],
) -> Tuple[CountVectorNodeSampler, Dict]:
    if len(chosen_labels) != 2:
        raise ValueError("Binomial node sampling currently supports exactly two classes.")
    clusters = len(cluster_class1_probs)
    if clusters < 1:
        raise ValueError("At least one cluster probability is required.")

    rng = np.random.default_rng(graph_seed)
    rng_root = root or default_cifar10_root()
    ds = datasets.CIFAR10(root=rng_root, train=True, download=True, transform=transforms.ToTensor())
    targets = np.asarray(ds.targets)

    label_to_indices: Dict[int, List[int]] = {}
    for i, lab in enumerate(targets):
        lab = int(lab)
        if lab in chosen_labels:
            label_to_indices.setdefault(lab, []).append(i)
    for label in chosen_labels:
        if not label_to_indices.get(label):
            raise ValueError(f"Class {label} is not available in CIFAR-10.")
        rng.shuffle(label_to_indices[label])

    sizes = [nodes_per_cluster] * clusters
    prob = np.full((clusters, clusters), graph_q, dtype=float)
    np.fill_diagonal(prob, graph_p)
    graph = nx.stochastic_block_model(sizes, prob, seed=graph_seed, directed=False, selfloops=False)

    desired_by_node: Dict[int, List[int]] = {}
    requested_counts = {int(label): 0 for label in chosen_labels}
    for cluster, class1_prob in enumerate(cluster_class1_probs):
        for local_node in range(nodes_per_cluster):
            node = cluster * nodes_per_cluster + local_node
            draws = rng.binomial(1, class1_prob, size=samples_per_node)
            labels = [chosen_labels[int(draw)] for draw in draws.tolist()]
            desired_by_node[node] = labels
            for label in labels:
                requested_counts[int(label)] += 1

    X_list, y_list = [], []
    indices_at_node: Dict[int, List[int]] = {}
    cursors = {int(label): 0 for label in chosen_labels}
    replacement_counts = {int(label): 0 for label in chosen_labels}
    row = 0
    for node in sorted(desired_by_node):
        rows = []
        for label in desired_by_node[node]:
            idx, used_replacement = _next_class_index(label_to_indices, cursors, int(label), rng)
            if used_replacement:
                replacement_counts[int(label)] += 1
            img, lab = ds[idx]
            X_list.append(img.view(-1).numpy().astype(np.float32))
            y_list.append(int(lab))
            rows.append(row)
            row += 1
        indices_at_node[node] = rows

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=int)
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

    cluster_label_counts = []
    for cluster in range(clusters):
        counts = {int(label): 0 for label in chosen_labels}
        for node in range(cluster * nodes_per_cluster, (cluster + 1) * nodes_per_cluster):
            for row_idx in indices_at_node[node]:
                counts[int(y[row_idx])] += 1
        cluster_label_counts.append(counts)

    return sampler, {
        "selected_labels": chosen_labels,
        "nodes_per_cluster": nodes_per_cluster,
        "samples_per_node": samples_per_node,
        "total_train_samples": len(y),
        "num_edges": graph.number_of_edges(),
        "graph": {
            "type": "sbm",
            "clusters": clusters,
            "nodes_per_cluster": nodes_per_cluster,
            "p": graph_p,
            "q": graph_q,
            "connected": nx.is_connected(graph),
        },
        "binomial_sampling": {
            "class1_label": int(chosen_labels[1]),
            "cluster_class1_probs": cluster_class1_probs,
            "requested_counts": requested_counts,
            "available_per_class": {int(label): len(label_to_indices[label]) for label in chosen_labels},
            "replacement_counts": replacement_counts,
            "used_replacement": any(count > 0 for count in replacement_counts.values()),
            "cluster_label_counts": cluster_label_counts,
        },
    }


def node_count_matrix(sampler: CountVectorNodeSampler) -> np.ndarray:
    return np.array([sampler.counts_at_node[node] for node in sampler.nodes], dtype=int)


def graph_edge_matrix(graph: nx.Graph) -> np.ndarray:
    return np.array(sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in graph.edges()), dtype=int)


def _next_batch_index(batch_dir: Path) -> int:
    batch_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(batch_dir.glob("batch_*_curves.npz"))
    if not existing:
        return 1
    last = max(int(path.name.split("_")[1]) for path in existing)
    return last + 1


def _update_weighted_phase(
    arrays: Dict[str, Any],
    phase: str,
    result: Dict[str, np.ndarray],
    weight: int,
) -> int:
    count_key = f"{phase}_path_count"
    old_count = int(arrays.get(count_key, 0))
    new_count = old_count + int(weight)
    for key in AGGREGATE_KEYS:
        value = np.asarray(result[key], dtype=np.float64)
        sum_key = f"{phase}_{key}_sum"
        if sum_key in arrays:
            current = np.asarray(arrays[sum_key], dtype=np.float64)
            if current.shape != value.shape:
                raise ValueError(
                    f"Cannot append {phase}/{key}: existing shape {current.shape} != new shape {value.shape}."
                )
            arrays[sum_key] = current + value * weight
        else:
            arrays[sum_key] = value * weight
        arrays[f"{phase}_{key}"] = arrays[sum_key] / new_count
    arrays[count_key] = new_count
    return new_count


def update_aggregate_outputs(
    out_dir: Path,
    before: Dict[str, np.ndarray],
    after: Dict[str, np.ndarray],
    summary: Dict[str, Any],
    batch_index: int,
) -> None:
    aggregate_path = out_dir / "aggregate_curves.npz"
    arrays: Dict[str, Any] = {}
    if aggregate_path.exists():
        with np.load(aggregate_path, allow_pickle=False) as existing:
            arrays.update({key: existing[key] for key in existing.files})

    batch_count = int(arrays.get("batch_count", 0)) + 1
    before_count = _update_weighted_phase(arrays, "before", before, summary["resolved_profile"]["num_path_before"])
    after_count = _update_weighted_phase(arrays, "after", after, summary["resolved_profile"]["num_path_after"])
    arrays["batch_count"] = batch_count
    arrays["latest_batch_index"] = batch_index
    save_npz(aggregate_path, **arrays)

    aggregate_before = {key: arrays[f"before_{key}"] for key in AGGREGATE_KEYS}
    aggregate_after = {key: arrays[f"after_{key}"] for key in AGGREGATE_KEYS}
    save_accuracy_plot(
        [("Before Shuffling", aggregate_before), ("After Shuffling", aggregate_after)],
        "CIFAR-10 Binomial Multi-Data Nodes Aggregate",
        out_dir / "aggregate_accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    save_json(
        out_dir / "aggregate_summary.json",
        {
            "experiment": summary["experiment"],
            "batch_count": batch_count,
            "before_path_count": before_count,
            "after_path_count": after_count,
            "latest_batch_index": batch_index,
            "latest_batch_summary": summary,
            "aggregate_final_accuracy_before": float(aggregate_before["mean_accuracy"][-1]),
            "aggregate_final_accuracy_after": float(aggregate_after["mean_accuracy"][-1]),
        },
    )


def validate_or_write_placement_reference(
    aggregate_dir: Path,
    node_counts_before: np.ndarray,
    node_counts_after: np.ndarray,
    classes: np.ndarray,
    graph_edges: np.ndarray,
) -> bool:
    reference_path = aggregate_dir / "placement_reference.npz"
    if not reference_path.exists():
        save_npz(
            reference_path,
            before=node_counts_before,
            after=node_counts_after,
            classes=classes,
            graph_edges=graph_edges,
        )
        return True

    with np.load(reference_path, allow_pickle=False) as reference:
        ref_before = reference["before"]
        ref_after = reference["after"]
        ref_classes = reference["classes"]
        ref_graph_edges = reference["graph_edges"]
    if not np.array_equal(ref_classes, classes):
        raise ValueError("Placement reference class labels do not match this batch.")
    if not np.array_equal(ref_graph_edges, graph_edges):
        raise ValueError("Graph edge set differs from the placement reference.")
    if not np.array_equal(ref_before, node_counts_before):
        raise ValueError("Before-shuffle node label distribution differs from the placement reference.")
    if not np.array_equal(ref_after, node_counts_after):
        raise ValueError("After-shuffle node label distribution differs from the placement reference.")
    return False


def build_parser(config_defaults: Optional[Dict] = None) -> argparse.ArgumentParser:
    parser = add_common_args(argparse.ArgumentParser(description="CIFAR-10 multi-data nodes with binomial class mix."))
    parser.set_defaults(profile="quick")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--cifar-root", default=None)
    parser.add_argument("--nodes-per-cluster", type=int, default=100)
    parser.add_argument("--samples-per-node", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shuffle-fraction", type=float, default=1.0)
    parser.add_argument("--classes", type=int, nargs=2, default=[0, 1])
    parser.add_argument("--cluster-class1-probs", default="0.1,0.9")
    parser.add_argument("--graph-p", type=float, default=0.5)
    parser.add_argument("--graph-q", type=float, default=0.001)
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
    parser.add_argument("--append-results", action="store_true")
    parser.add_argument("--aggregate-name", default="default")
    if config_defaults:
        defaults = dict(config_defaults)
        if "nodes_per_class" in defaults and "nodes_per_cluster" not in defaults:
            defaults["nodes_per_cluster"] = defaults["nodes_per_class"]
        if "p" in defaults and "graph_p" not in defaults:
            defaults["graph_p"] = defaults["p"]
        if "q" in defaults and "graph_q" not in defaults:
            defaults["graph_q"] = defaults["q"]
        defaults.pop("nodes_per_class", None)
        defaults.pop("p", None)
        defaults.pop("q", None)
        parser.set_defaults(**defaults)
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
    cluster_probs = parse_probabilities(args.cluster_class1_probs, clusters=2)
    cfg = dict(CIFAR_MULTI_PROFILES[args.profile])
    for key in ("max_iter", "num_path_before", "num_path_after", "test_size", "eval_every"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    shuffle_steps = args.shuffle_steps or cfg["shuffle_steps"]
    cfg["shuffle_steps"] = shuffle_steps
    data_root = args.cifar_root or args.mnist_root
    target = parse_target_distribution(args.target_distribution, len(args.classes))
    out_dir = ensure_results_dir("10_cifar10_multi_data_binomial")
    aggregate_dir = ensure_results_dir(f"10_cifar10_multi_data_binomial_{args.aggregate_name}") if args.append_results else None
    batch_index = None
    train_seed = seeds["train_seed"]
    placement_shuffle_seed = seeds["shuffle_seed"]
    if aggregate_dir is not None and placement_shuffle_seed is None:
        placement_shuffle_seed = seeds["graph_seed"]
    if aggregate_dir is not None:
        batch_dir = aggregate_dir / "batches"
        batch_index = _next_batch_index(batch_dir)
        aggregate_path = aggregate_dir / "aggregate_curves.npz"
        prior_before_paths = 0
        if aggregate_path.exists():
            with np.load(aggregate_path, allow_pickle=False) as aggregate:
                prior_before_paths = int(aggregate["before_path_count"]) if "before_path_count" in aggregate.files else 0
        if train_seed is not None:
            train_seed = int(train_seed) + prior_before_paths

    print(
        "[setup] "
        f"profile={args.profile}, nodes_per_cluster={args.nodes_per_cluster}, "
        f"samples_per_node={args.samples_per_node}, class1_probs={cluster_probs}",
        flush=True,
    )
    sampler, meta = build_count_vector_cifar10_binomial(
        nodes_per_cluster=args.nodes_per_cluster,
        samples_per_node=args.samples_per_node,
        graph_p=args.graph_p,
        graph_q=args.graph_q,
        beta=args.beta,
        metric=args.metric,
        graph_seed=seeds["graph_seed"],
        shuffle_seed=placement_shuffle_seed,
        root=data_root,
        chosen_labels=args.classes,
        cluster_class1_probs=cluster_probs,
        shuffle_fraction=args.shuffle_fraction,
        target_distribution=target,
    )
    Xtest, ytest, ytest_original = sample_cifar10_testset_for_sampler(
        sampler, n=cfg["test_size"], seed=seeds["test_seed"], root=data_root
    )
    mixing_before = node_mixing_report(sampler)
    node_counts_before = node_count_matrix(sampler)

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
        seed=train_seed,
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
    node_counts_after = node_count_matrix(sampler)
    print("[phase] training after shuffle", flush=True)
    after = random_walk_train_count_vector_nodes(
        sampler, num_path=cfg["num_path_after"], phase_name="after", **common
    )

    named = [("Before Shuffling", before), ("After Shuffling", after)]
    save_npz(out_dir / "curves.npz", **result_arrays(named))
    save_npz(
        out_dir / "node_distributions.npz",
        before=node_counts_before,
        after=node_counts_after,
        classes=np.asarray(sampler.classes_),
    )
    save_accuracy_plot(
        named,
        "CIFAR-10 Multi-Data Nodes with Binomial Class Mix",
        out_dir / "accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    placement_reference_created = False
    if aggregate_dir is not None:
        placement_reference_created = validate_or_write_placement_reference(
            aggregate_dir,
            node_counts_before,
            node_counts_after,
            np.asarray(sampler.classes_),
            graph_edge_matrix(sampler.G),
        )

    summary = {
        "experiment": "cifar10_multi_data_binomial",
        "selected_labels": meta["selected_labels"],
        "nodes_per_cluster": args.nodes_per_cluster,
        "samples_per_node": args.samples_per_node,
        "batch_size": args.batch_size,
        "shuffle_fraction": args.shuffle_fraction,
        "subset_size": sampler.subset_size,
        "total_train_samples": meta["total_train_samples"],
        "num_edges": meta["num_edges"],
        "graph": meta["graph"],
        "binomial_sampling": meta["binomial_sampling"],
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
        "placement_shuffle_seed": placement_shuffle_seed,
        "effective_train_seed": train_seed,
        "data_root": data_root,
        "append_results": args.append_results,
        "aggregate_name": args.aggregate_name,
        "placement_reference_created": placement_reference_created,
    }
    save_json(out_dir / "summary.json", summary)

    if args.append_results:
        assert aggregate_dir is not None
        assert batch_index is not None
        batch_dir = aggregate_dir / "batches"
        batch_prefix = batch_dir / f"batch_{batch_index:04d}"
        save_npz(batch_prefix.with_name(f"{batch_prefix.name}_curves.npz"), **result_arrays(named))
        save_npz(
            batch_prefix.with_name(f"{batch_prefix.name}_node_distributions.npz"),
            before=node_counts_before,
            after=node_counts_after,
            classes=np.asarray(sampler.classes_),
        )
        batch_summary = {**summary, "batch_index": batch_index}
        save_json(batch_prefix.with_name(f"{batch_prefix.name}_summary.json"), batch_summary)
        update_aggregate_outputs(aggregate_dir, before, after, batch_summary, batch_index)
        print(f"Updated aggregate results in {aggregate_dir}")
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
