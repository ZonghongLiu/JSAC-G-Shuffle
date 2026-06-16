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


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Basic two-class G-Shuffle experiment."))
    parser.add_argument("--shuffle-steps", type=int, default=None)
    args = parser.parse_args()
    profile = get_profile(args.profile)
    shuffle_steps = args.shuffle_steps or (10000 if args.profile == "paper" else 200)
    out_dir = ensure_results_dir("01_basic_two_class")

    sampler, meta, Xtest, ytest = build_sampler_and_testset(
        m=2,
        N=200,
        p=0.5,
        q=0.0001,
        beta=1.0,
        metric="TV",
        profile=profile,
        seed=args.seed,
        mnist_root=args.mnist_root,
        chosen_labels=[0, 1],
    )
    before, after, shuffle_summary = train_before_after(
        sampler, Xtest, ytest, profile, shuffle_steps, args.device, args.seed
    )

    named = [("Before Shuffling", before), ("After Shuffling", after)]
    save_npz(out_dir / "curves.npz", **result_arrays(named))
    save_json(
        out_dir / "summary.json",
        {
            "experiment": "basic_two_class",
            "selected_labels": meta["selected_labels"],
            "shuffle_steps": shuffle_steps,
            "shuffle_summary": shuffle_summary,
            "final_accuracy_before": float(1 - before["mean_error"][-1]),
            "final_accuracy_after": float(1 - after["mean_error"][-1]),
            "profile": args.profile,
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
