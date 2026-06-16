from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from gshuffle.data.mnist import build_sampler_from_mnist_class_clustered, sample_mnist_testset_aligned
from gshuffle.functions.training import random_walk_sgd_classifier
from gshuffle.utilities.experiment import add_common_args, get_profile, result_arrays
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.plotting import save_accuracy_plot


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Different energy definitions experiment."))
    parser.add_argument("--shuffle-steps", type=int, nargs="+", default=None)
    args = parser.parse_args()
    profile = get_profile(args.profile)
    shuffle_steps_list = args.shuffle_steps or ([600, 5000] if args.profile == "paper" else [80, 200])
    out_dir = ensure_results_dir("04_different_energies")

    summaries = []
    for shuffle_steps in shuffle_steps_list:
        base_sampler, meta = build_sampler_from_mnist_class_clustered(
            m=2, N=200, p=0.5, q=0.0001, beta=1.0, metric="TV",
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
        case_summary = {"shuffle_steps": shuffle_steps, "metrics": {}}
        for metric in ["TV", "KL", "LINK"]:
            sampler, _ = build_sampler_from_mnist_class_clustered(
                m=2, N=200, p=0.5, q=0.0001, beta=1.0, metric=metric,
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
            named.append((f"{metric} Shuffling", after))
            case_summary["metrics"][metric] = {
                "shuffle_summary": shuffle_summary,
                "final_accuracy": float(1 - after["mean_error"][-1]),
            }

        save_npz(out_dir / f"steps{shuffle_steps}_curves.npz", **result_arrays(named))
        save_accuracy_plot(
            named,
            f"Energy Comparison after {shuffle_steps} Swaps",
            out_dir / f"steps{shuffle_steps}_accuracy.pdf",
            colors=["tab:red", "tab:blue", "tab:green", "tab:orange"],
        )
        case_summary["final_accuracy_before"] = float(1 - before["mean_error"][-1])
        summaries.append(case_summary)

    save_json(
        out_dir / "summary.json",
        {"experiment": "different_energies", "selected_labels": meta["selected_labels"], "cases": summaries, "profile": args.profile},
    )
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
