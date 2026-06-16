from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from gshuffle.utilities.experiment import (
    add_common_args,
    build_sampler_and_testset,
    get_profile,
    result_arrays,
    train_before_after,
)
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.plotting import save_accuracy_plot


def run_case(N: int, args, profile, out_dir):
    sampler, meta, Xtest, ytest = build_sampler_and_testset(
        m=5,
        N=N,
        p=0.5,
        q=0.0001,
        beta=1.0,
        metric="TV",
        profile=profile,
        seed=args.seed,
        mnist_root=args.mnist_root,
        chosen_labels=list(range(5)),
    )
    shuffle_steps = args.shuffle_steps or (10000 if args.profile == "paper" else 200)
    before, after, shuffle_summary = train_before_after(
        sampler, Xtest, ytest, profile, shuffle_steps, args.device, args.seed
    )
    named = [("Before Shuffling", before), ("After Shuffling", after)]
    save_npz(out_dir / f"n{N}_curves.npz", **result_arrays(named))
    save_accuracy_plot(
        named,
        f"Five-Class MNIST, N={N} Nodes per Cluster",
        out_dir / f"n{N}_accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    return {
        "nodes_per_cluster": N,
        "total_nodes": len(sampler.nodes),
        "selected_labels": meta["selected_labels"],
        "shuffle_steps": shuffle_steps,
        "shuffle_summary": shuffle_summary,
        "final_accuracy_before": float(1 - before["mean_error"][-1]),
        "final_accuracy_after": float(1 - after["mean_error"][-1]),
    }


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Network-size experiment."))
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 2000])
    parser.add_argument("--shuffle-steps", type=int, default=None)
    args = parser.parse_args()
    profile = get_profile(args.profile)
    out_dir = ensure_results_dir("03_network_size")

    summaries = [run_case(N, args, profile, out_dir) for N in args.sizes]
    save_json(out_dir / "summary.json", {"experiment": "network_size", "cases": summaries, "profile": args.profile})
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
