from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from gshuffle.utilities.experiment import add_common_args, build_sampler_and_testset, get_profile, resolve_seeds
from gshuffle.utilities.io import ensure_results_dir, save_json


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Simulation setting sanity check."))
    args = parser.parse_args()
    profile = get_profile(args.profile)
    seeds = resolve_seeds(args)
    out_dir = ensure_results_dir("00_simulation_setting")

    sampler, meta, Xtest, ytest = build_sampler_and_testset(
        m=2,
        N=200,
        p=0.5,
        q=0.0001,
        beta=1.0,
        metric="TV",
        profile=profile,
        graph_seed=seeds["graph_seed"],
        test_seed=seeds["test_seed"],
        shuffle_seed=seeds["shuffle_seed"],
        mnist_root=args.mnist_root,
        chosen_labels=[0, 1],
    )

    graph = meta["graph"]
    summary = {
        "dataset": "MNIST",
        "selected_labels": meta["selected_labels"],
        "label_alignment": meta["label_alignment"],
        "sbm": {"clusters": 2, "nodes_per_cluster": 200, "p": 0.5, "q": 0.0001},
        "classification_model": {"input": 784, "hidden": 256, "output": sampler.k},
        "num_nodes": len(sampler.nodes),
        "num_edges": graph.number_of_edges(),
        "initial_energy": sampler.total_energy(),
        "test_size": len(ytest),
        "profile": args.profile,
        "seeds": seeds,
    }
    save_json(out_dir / "summary.json", summary)
    print(f"Wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
