from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from gshuffle.utilities.experiment import (
    add_common_args,
    build_sampler_and_testset,
    get_profile,
    result_arrays,
    resolve_seeds,
    train_before_after,
)
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.plotting import save_accuracy_plot


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Basic two-class G-Shuffle experiment."))
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--q", type=float, default=None)
    parser.add_argument("--shuffle-steps", type=int, default=None)
    args = parser.parse_args()
    profile = get_profile(args.profile)
    seeds = resolve_seeds(args)
    beta = args.beta if args.beta is not None else (3.0 if args.profile == "notebook" else 1.0)
    q = args.q if args.q is not None else (0.001 if args.profile == "notebook" else 0.0008)
    shuffle_steps = args.shuffle_steps or (400 if args.profile == "notebook" else (10000 if args.profile == "paper" else 1000))
    out_dir = ensure_results_dir("01_basic_two_class")

    sampler, meta, Xtest, ytest = build_sampler_and_testset(
        m=2,
        N=200,
        p=0.5,
        q=q,
        beta=beta,
        metric="TV",
        profile=profile,
        graph_seed=seeds["graph_seed"],
        test_seed=seeds["test_seed"],
        shuffle_seed=seeds["shuffle_seed"],
        mnist_root=args.mnist_root,
        chosen_labels=[0, 1],
    )
    before, after, shuffle_summary = train_before_after(
        sampler, Xtest, ytest, profile, shuffle_steps, args.device, seeds["train_seed"]
    )

    named = [("Before Shuffling", before), ("After Shuffling", after)]
    save_npz(out_dir / "curves.npz", **result_arrays(named))
    save_json(
        out_dir / "summary.json",
        {
            "experiment": "basic_two_class",
            "selected_labels": meta["selected_labels"],
            "label_alignment": meta["label_alignment"],
            "sbm": {"clusters": 2, "nodes_per_cluster": 200, "p": 0.5, "q": q},
            "beta": beta,
            "shuffle_steps": shuffle_steps,
            "shuffle_summary": shuffle_summary,
            "final_accuracy_before": float(before["mean_accuracy"][-1]),
            "final_accuracy_after": float(after["mean_accuracy"][-1]),
            "profile": args.profile,
            "seeds": seeds,
        },
    )
    save_accuracy_plot(
        named,
        "Two-Class MNIST Before and After G-Shuffle",
        out_dir / "accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
