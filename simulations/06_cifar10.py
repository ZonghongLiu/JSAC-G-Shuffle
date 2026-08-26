from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from gshuffle.data.cifar10 import build_sampler_from_cifar10_class_clustered, sample_cifar10_testset_aligned
from gshuffle.functions.training import SmallCNN, random_walk_sgd_classifier
from gshuffle.utilities.experiment import add_common_args, resolve_seeds, result_arrays
from gshuffle.utilities.io import ensure_results_dir, save_json, save_npz
from gshuffle.utilities.labels import label_alignment_report
from gshuffle.utilities.plotting import save_accuracy_plot

# CIFAR-10 + CNN is much more expensive per step than MNIST + a two-layer
# net, so this experiment uses its own (smaller) iteration/path budgets
# rather than the shared MNIST PROFILES in experiment.py.
CIFAR_PROFILES = {
    "quick": dict(max_iter=200, num_path_before=3, num_path_after=3, test_size=100, eval_every=10, shuffle_steps=200),
    "notebook": dict(max_iter=200, num_path_before=3, num_path_after=3, test_size=100, eval_every=10, shuffle_steps=200),
    "paper": dict(max_iter=50000, num_path_before=10, num_path_after=20, test_size=200, eval_every=20, shuffle_steps=1000),
}


def cnn_factory(d: int, hidden: int, k: int):
    return SmallCNN(in_channels=3, hidden=hidden, out_dim=k)


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="CIFAR-10 G-Shuffle experiment with a CNN classifier."))
    parser.add_argument("--cifar-root", default=None)
    parser.add_argument("--shuffle-steps", type=int, default=None)
    args = parser.parse_args()
    seeds = resolve_seeds(args)
    cfg = CIFAR_PROFILES[args.profile]
    shuffle_steps = args.shuffle_steps or cfg["shuffle_steps"]
    out_dir = ensure_results_dir("06_cifar10")
    data_root = args.cifar_root or args.mnist_root

    sampler, meta = build_sampler_from_cifar10_class_clustered(
        m=2,
        N=200,
        p=0.5,
        q=0.0001,
        beta=1.0,
        metric="TV",
        graph_seed=seeds["graph_seed"],
        shuffle_seed=seeds["shuffle_seed"],
        root=data_root,
        chosen_labels=[0, 1],
    )
    Xtest, ytest, ytest_original = sample_cifar10_testset_aligned(
        sampler,
        n=cfg["test_size"],
        seed=seeds["test_seed"],
        root=data_root,
        return_original=True,
    )
    label_alignment = label_alignment_report(sampler, ytest, ytest_original)

    common_kwargs = dict(
        test_X=Xtest,
        test_y=ytest,
        lr=1e-3,
        hidden=256,
        eval_every=cfg["eval_every"],
        optimizer_name="sgd",
        ema_alpha=0.9,
        device=args.device,
        seed=seeds["train_seed"],
        model_factory=cnn_factory,
        input_shape=(3, 32, 32),
    )

    before = random_walk_sgd_classifier(
        sampler, max_iter=cfg["max_iter"], num_path=cfg["num_path_before"], **common_kwargs
    )
    shuffle_summary = sampler.kawasaki_run(steps=shuffle_steps)
    after = random_walk_sgd_classifier(
        sampler, max_iter=cfg["max_iter"], num_path=cfg["num_path_after"], **common_kwargs
    )

    named = [("Before Shuffling", before), ("After Shuffling", after)]
    save_npz(out_dir / "curves.npz", **result_arrays(named))
    save_json(
        out_dir / "summary.json",
        {
            "experiment": "cifar10_cnn",
            "selected_labels": meta["selected_labels"],
            "label_alignment": label_alignment,
            "shuffle_steps": shuffle_steps,
            "shuffle_summary": shuffle_summary,
            "final_accuracy_before": float(before["mean_accuracy"][-1]),
            "final_accuracy_after": float(after["mean_accuracy"][-1]),
            "profile": args.profile,
            "seeds": seeds,
            "data_root": data_root,
        },
    )
    save_accuracy_plot(
        named,
        "CIFAR-10 (CNN) Before and After G-Shuffle",
        out_dir / "accuracy.pdf",
        colors=["tab:red", "tab:blue"],
    )
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
