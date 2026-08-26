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


def run_case(k: int, args, profile, out_dir):
    sampler, meta, Xtest, ytest = build_sampler_and_testset(
        m=k,
        N=200,
        p=0.5,
        q=0.0001,
        beta=1.0,
        metric="TV",
        profile=profile,
        graph_seed=args.seeds["graph_seed"],
        test_seed=args.seeds["test_seed"],
        shuffle_seed=args.seeds["shuffle_seed"],
        mnist_root=args.mnist_root,
        chosen_labels=list(range(k)),
    )
    shuffle_steps = args.shuffle_steps or (10000 if args.profile == "paper" else 200)
    before, after, shuffle_summary = train_before_after(
        sampler, Xtest, ytest, profile, shuffle_steps, args.device, args.seeds["train_seed"]
    )
    named = [("Before Shuffling", before), ("After Shuffling", after)]
    save_npz(out_dir / f"k{k}_curves.npz", **result_arrays(named))
    save_accuracy_plot(
        named,
        f"{k}-Class MNIST Before and After G-Shuffle",
        out_dir / f"k{k}_accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    return {
        "k": k,
        "selected_labels": meta["selected_labels"],
        "label_alignment": meta["label_alignment"],
        "shuffle_steps": shuffle_steps,
        "shuffle_summary": shuffle_summary,
        "final_accuracy_before": float(before["mean_accuracy"][-1]),
        "final_accuracy_after": float(after["mean_accuracy"][-1]),
    }


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Multi-class G-Shuffle scalability experiment."))
    parser.add_argument("--classes", type=int, nargs="+", default=[3, 10])
    parser.add_argument("--shuffle-steps", type=int, default=None)
    args = parser.parse_args()
    args.seeds = resolve_seeds(args)
    profile = get_profile(args.profile)
    out_dir = ensure_results_dir("02_multiclass_learning")

    summaries = [run_case(k, args, profile, out_dir) for k in args.classes]
    save_json(
        out_dir / "summary.json",
        {"experiment": "multiclass_learning", "cases": summaries, "profile": args.profile, "seeds": args.seeds},
    )
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
