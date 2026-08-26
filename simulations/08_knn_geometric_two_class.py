from __future__ import annotations

import argparse
from dataclasses import replace

import networkx as nx

import _bootstrap  # noqa: F401
from gshuffle.data.geometric import build_sampler_from_mnist_knn_geometric_clustered
from gshuffle.data.mnist import sample_mnist_testset_aligned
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


def main() -> None:
    parser = add_common_args(
        argparse.ArgumentParser(description="Two-class G-Shuffle experiment on a kNN random geometric graph.")
    )
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--cluster-separation", type=float, default=None)
    parser.add_argument("--cluster-std", type=float, default=0.35)
    parser.add_argument("--separation-std-multiplier", type=float, default=2.5)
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
    beta = args.beta if args.beta is not None else 1.0
    cluster_separation = (
        args.cluster_separation
        if args.cluster_separation is not None
        else args.separation_std_multiplier * args.cluster_std
    )
    shuffle_steps = args.shuffle_steps or 2000
    out_dir = ensure_results_dir(
        f"08_knn_geometric_two_class_N{args.nodes_per_class}"
        f"_sep{cluster_separation:g}_std{args.cluster_std:g}_shuffle{shuffle_steps}"
        f"_paths{profile.num_path_before}"
    )

    sampler, meta = build_sampler_from_mnist_knn_geometric_clustered(
        m=2,
        N=args.nodes_per_class,
        k=args.k,
        beta=beta,
        metric="TV",
        cluster_separation=cluster_separation,
        cluster_std=args.cluster_std,
        graph_seed=seeds["graph_seed"],
        shuffle_seed=seeds["shuffle_seed"],
        root=args.mnist_root,
        chosen_labels=args.chosen_labels,
    )
    graph = meta["graph"]
    if not nx.is_connected(graph):
        raise RuntimeError("The kNN geometric graph must be connected after repair.")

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
        centers=meta["centers"],
        cluster_assignment=meta["cluster_assignment"],
    )
    save_json(
        out_dir / "summary.json",
        {
            "experiment": "knn_geometric_two_class",
            "selected_labels": meta["selected_labels"],
            "label_alignment": label_alignment,
            "geometric_graph": meta["geometric_graph"],
            "nodes_per_class": args.nodes_per_class,
            "separation_std_multiplier": cluster_separation / args.cluster_std if args.cluster_std else None,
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
        },
    )
    save_accuracy_plot(
        named,
        "Two-Class MNIST on kNN Geometric Graph",
        out_dir / "accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
