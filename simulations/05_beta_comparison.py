from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from gshuffle.data.mnist import build_sampler_from_mnist_class_clustered, sample_mnist_testset_aligned
from gshuffle.functions.training import random_walk_sgd_classifier
from gshuffle.utilities.experiment import add_common_args, get_profile, result_arrays
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.plotting import save_accuracy_plot


def run_case(metric: str, shuffle_steps: int, betas, args, profile, out_dir):
    base_sampler, meta = build_sampler_from_mnist_class_clustered(
        m=2, N=200, p=0.5, q=0.0001, beta=betas[0], metric=metric,
        seed=args.seed, root=args.mnist_root, chosen_labels=[0, 1],
    )
    Xtest, ytest = sample_mnist_testset_aligned(base_sampler, n=profile.test_size, seed=args.seed, root=args.mnist_root)
    before = random_walk_sgd_classifier(
        base_sampler,
        max_iter=profile.max_iter,
        test_X=Xtest,
        test_y=ytest,
        num_path=profile.num_path_before,
        lr=1e-3,
        hidden=256,
        eval_every=profile.eval_every,
        optimizer_name="sgd",
        ema_alpha=0.9,
        device=args.device,
        seed=args.seed,
    )

    named = [("Before Shuffling", before)]
    summary = {
        "metric": metric,
        "shuffle_steps": shuffle_steps,
        "final_accuracy_before": float(1 - before["mean_error"][-1]),
        "betas": {},
    }
    for beta in betas:
        sampler, _ = build_sampler_from_mnist_class_clustered(
            m=2, N=200, p=0.5, q=0.0001, beta=beta, metric=metric,
            seed=args.seed, root=args.mnist_root, chosen_labels=[0, 1],
        )
        shuffle_summary = sampler.kawasaki_run(steps=shuffle_steps)
        after = random_walk_sgd_classifier(
            sampler,
            max_iter=profile.max_iter,
            test_X=Xtest,
            test_y=ytest,
            num_path=profile.num_path_after,
            lr=1e-3,
            hidden=256,
            eval_every=profile.eval_every,
            optimizer_name="sgd",
            ema_alpha=0.9,
            device=args.device,
            seed=args.seed,
        )
        label = f"beta={beta:g}"
        named.append((label, after))
        summary["betas"][str(beta)] = {
            "shuffle_summary": shuffle_summary,
            "final_accuracy": float(1 - after["mean_error"][-1]),
        }

    stem = f"{metric.lower()}_steps{shuffle_steps}"
    save_npz(out_dir / f"{stem}_curves.npz", **result_arrays(named))
    save_accuracy_plot(
        named,
        f"{metric} Energy Beta Comparison after {shuffle_steps} Swaps",
        out_dir / f"{stem}_accuracy.pdf",
        colors=["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple"],
    )
    return meta["selected_labels"], summary


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Beta comparison experiment."))
    parser.add_argument("--metrics", nargs="+", default=["KL", "TV"])
    parser.add_argument("--betas", type=float, nargs="+", default=[0.1, 1, 100, 10000])
    parser.add_argument("--shuffle-steps", type=int, nargs="+", default=None)
    args = parser.parse_args()
    profile = get_profile(args.profile)
    shuffle_steps_list = args.shuffle_steps or ([400, 10000] if args.profile == "paper" else [80, 200])
    out_dir = ensure_results_dir("05_beta_comparison")

    selected_labels = None
    summaries = []
    for metric in args.metrics:
        for steps in shuffle_steps_list:
            selected_labels, summary = run_case(metric.upper(), steps, args.betas, args, profile, out_dir)
            summaries.append(summary)

    save_json(
        out_dir / "summary.json",
        {
            "experiment": "beta_comparison",
            "selected_labels": selected_labels,
            "cases": summaries,
            "profile": args.profile,
        },
    )
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
