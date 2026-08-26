from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np

import _bootstrap  # noqa: F401
from gshuffle.data.geometric import _knn_graph_from_positions, _repair_connectivity_by_nearest_edges
from gshuffle.data.mnist import default_mnist_root, sample_mnist_testset_aligned
from gshuffle.functions.sampler import EnergyGraphSampler
from gshuffle.utilities.experiment import (
    add_common_args,
    get_profile,
    result_arrays,
    resolve_seeds,
    train_before_after,
)
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.labels import label_alignment_report
from gshuffle.utilities.plotting import save_accuracy_plot


def _rectangle_positions(
    nodes_per_class: int,
    rect_width: float,
    rect_height: float,
    rect_gap: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Dict[str, float]], np.ndarray]:
    if rect_width <= 0:
        raise ValueError("rect_width must be positive.")
    if rect_height <= 0:
        raise ValueError("rect_height must be positive.")
    if rect_gap < 0:
        raise ValueError("rect_gap must be nonnegative.")

    rectangles = [
        {"x_min": -rect_gap / 2.0 - rect_width, "x_max": -rect_gap / 2.0, "y_min": 0.0, "y_max": rect_height},
        {"x_min": rect_gap / 2.0, "x_max": rect_gap / 2.0 + rect_width, "y_min": 0.0, "y_max": rect_height},
    ]
    positions = np.zeros((2 * nodes_per_class, 2), dtype=float)
    cluster_assignment = np.repeat(np.arange(2), nodes_per_class)
    for block, rect in enumerate(rectangles):
        start, end = block * nodes_per_class, (block + 1) * nodes_per_class
        positions[start:end, 0] = rng.uniform(rect["x_min"], rect["x_max"], size=nodes_per_class)
        positions[start:end, 1] = rng.uniform(rect["y_min"], rect["y_max"], size=nodes_per_class)
    return positions, rectangles, cluster_assignment


def build_sampler_from_mnist_rect_geometric(
    nodes_per_class: int,
    k: int,
    rect_width: float,
    rect_height: float,
    rect_gap: float,
    beta: float,
    graph_seed: int,
    shuffle_seed: int | None,
    root: str | None,
    chosen_labels: List[int],
) -> Tuple[EnergyGraphSampler, Dict]:
    if len(chosen_labels) != 2:
        raise ValueError("chosen_labels must contain exactly two labels.")

    from torchvision import datasets, transforms

    rng = np.random.default_rng(graph_seed)
    rng_root = root or default_mnist_root()
    ds = datasets.MNIST(root=rng_root, train=True, download=True, transform=transforms.ToTensor())
    targets = ds.targets.cpu().numpy()

    label_to_indices: Dict[int, List[int]] = {}
    for i, lab in enumerate(targets):
        label_to_indices.setdefault(int(lab), []).append(i)

    X_list, y_list = [], []
    for label in chosen_labels:
        if len(label_to_indices.get(label, [])) < nodes_per_class:
            raise ValueError(f"Digit {label} has fewer than N={nodes_per_class} samples.")
        for idx in label_to_indices[label][:nodes_per_class]:
            img, lab = ds[idx]
            X_list.append(img.view(-1).numpy().astype(np.float32))
            y_list.append(int(lab))
    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=int)

    positions, rectangles, cluster_assignment = _rectangle_positions(
        nodes_per_class=nodes_per_class,
        rect_width=rect_width,
        rect_height=rect_height,
        rect_gap=rect_gap,
        rng=rng,
    )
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
        metric="TV",
        node_to_index=node_to_index,
        seed=shuffle_seed,
    )
    label_to_rows: Dict[int, List[int]] = {}
    for i, lab in enumerate(y.tolist()):
        label_to_rows.setdefault(lab, []).append(i)

    return sampler, {
        "selected_labels": chosen_labels,
        "graph": graph,
        "node_to_index": node_to_index,
        "cluster_assignment": cluster_assignment,
        "label_to_rows": label_to_rows,
        "positions": positions,
        "rectangles": rectangles,
        "geometric_graph": {
            "type": "rectangular_knn_geometric",
            "clusters": 2,
            "nodes_per_cluster": nodes_per_class,
            "k": k,
            "rect_width": rect_width,
            "rect_height": rect_height,
            "rect_gap": rect_gap,
            "rectangles": rectangles,
            "connected": nx.is_connected(graph),
            "component_sizes_before_repair": component_sizes_before_repair,
            "num_components_before_repair": len(component_sizes_before_repair),
            "repair_edges": repair_edges,
            "num_repair_edges": len(repair_edges),
            "num_edges": graph.number_of_edges(),
        },
    }


def run_case(rect_width: float, args, profile, seeds) -> Dict:
    beta = args.beta if args.beta is not None else 1.0
    shuffle_steps = args.shuffle_steps or 10000
    width_tag = f"{rect_width:g}".replace(".", "p")
    out_dir = ensure_results_dir(
        f"12_mnist_rect_geometric_two_class_width{width_tag}"
        f"_N{args.nodes_per_class}_h{args.rect_height:g}_shuffle{shuffle_steps}"
        f"_paths{profile.num_path_before}"
    )

    sampler, meta = build_sampler_from_mnist_rect_geometric(
        nodes_per_class=args.nodes_per_class,
        k=args.k,
        rect_width=rect_width,
        rect_height=args.rect_height,
        rect_gap=args.rect_gap,
        beta=beta,
        graph_seed=seeds["graph_seed"],
        shuffle_seed=seeds["shuffle_seed"],
        root=args.mnist_root,
        chosen_labels=args.chosen_labels,
    )
    graph = meta["graph"]
    if not nx.is_connected(graph):
        raise RuntimeError("The rectangular kNN graph must be connected after repair.")

    Xtest, ytest, ytest_original = sample_mnist_testset_aligned(
        sampler,
        n=profile.test_size,
        seed=seeds["test_seed"],
        root=args.mnist_root,
        return_original=True,
    )
    label_alignment = label_alignment_report(sampler, ytest, ytest_original)
    initial_energy = sampler.total_energy()
    initial_discordant_edges = len(sampler.discordant_edges)
    total_edges = graph.number_of_edges()

    before, after, shuffle_summary = train_before_after(
        sampler, Xtest, ytest, profile, shuffle_steps, args.device, seeds["train_seed"]
    )
    final_discordant_edges = len(sampler.discordant_edges)

    named = [("Before Shuffling", before), ("After Shuffling", after)]
    save_npz(out_dir / "curves.npz", **result_arrays(named))
    save_npz(
        out_dir / "geometry.npz",
        positions=meta["positions"],
        cluster_assignment=meta["cluster_assignment"],
    )
    summary = {
        "experiment": "mnist_rect_geometric_two_class",
        "selected_labels": meta["selected_labels"],
        "label_alignment": label_alignment,
        "geometric_graph": meta["geometric_graph"],
        "nodes_per_class": args.nodes_per_class,
        "beta": beta,
        "shuffle_steps": shuffle_steps,
        "shuffle_summary": {
            **shuffle_summary,
            "edge_selection": "discordant_edges_only",
            "initial_discordant_edges": initial_discordant_edges,
            "final_discordant_edges": final_discordant_edges,
            "total_edges": total_edges,
            "initial_discordant_edge_fraction": initial_discordant_edges / total_edges if total_edges else 0.0,
            "final_discordant_edge_fraction": final_discordant_edges / total_edges if total_edges else 0.0,
        },
        "initial_energy": float(initial_energy),
        "final_accuracy_before": float(before["mean_accuracy"][-1]),
        "final_accuracy_after": float(after["mean_accuracy"][-1]),
        "profile": args.profile,
        "resolved_profile": {
            "max_iter": profile.max_iter,
            "num_path_before": profile.num_path_before,
            "num_path_after": profile.num_path_after,
            "test_size": profile.test_size,
            "eval_every": profile.eval_every,
        },
        "seeds": seeds,
    }
    save_json(out_dir / "summary.json", summary)
    save_accuracy_plot(
        named,
        f"MNIST Rectangular kNN Graph (width={rect_width:g})",
        out_dir / "accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    print(f"Wrote results to {out_dir}", flush=True)
    return summary


def main() -> None:
    parser = add_common_args(
        argparse.ArgumentParser(description="Two-class MNIST G-Shuffle on rectangular kNN geometric graphs.")
    )
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--widths", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--rect-height", type=float, default=1.0)
    parser.add_argument("--rect-gap", type=float, default=0.0)
    parser.add_argument("--shuffle-steps", type=int, default=10000)
    parser.add_argument("--chosen-labels", type=int, nargs=2, default=[0, 1])
    parser.add_argument("--nodes-per-class", type=int, default=500)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--num-path-before", type=int, default=200)
    parser.add_argument("--num-path-after", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    args = parser.parse_args()

    profile = replace(get_profile(args.profile), max_iter=args.max_iter)
    profile = replace(profile, num_path_before=args.num_path_before, num_path_after=args.num_path_after)
    if args.test_size is not None:
        profile = replace(profile, test_size=args.test_size)
    if args.eval_every is not None:
        profile = replace(profile, eval_every=args.eval_every)
    seeds = resolve_seeds(args)

    summaries = [run_case(width, args, profile, seeds) for width in args.widths]
    sweep_dir = ensure_results_dir("12_mnist_rect_geometric_two_class_sweep")
    save_json(
        sweep_dir / "summary.json",
        {
            "experiment": "mnist_rect_geometric_two_class_sweep",
            "widths": args.widths,
            "rect_height": args.rect_height,
            "rect_gap": args.rect_gap,
            "cases": summaries,
            "profile": args.profile,
            "resolved_profile": {
                "max_iter": profile.max_iter,
                "num_path_before": profile.num_path_before,
                "num_path_after": profile.num_path_after,
                "test_size": profile.test_size,
                "eval_every": profile.eval_every,
            },
            "seeds": seeds,
        },
    )
    print(f"Wrote sweep summary to {sweep_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
