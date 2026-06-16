from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from gshuffle.data.mnist import build_sampler_from_mnist_class_clustered, sample_mnist_testset_aligned
from gshuffle.functions.training import random_walk_sgd_classifier


@dataclass(frozen=True)
class RunProfile:
    max_iter: int
    num_path_before: int
    num_path_after: int
    test_size: int
    eval_every: int


PROFILES: Dict[str, RunProfile] = {
    "quick": RunProfile(max_iter=250, num_path_before=3, num_path_after=3, test_size=100, eval_every=10),
    "paper": RunProfile(max_iter=10000, num_path_before=500, num_path_after=200, test_size=200, eval_every=10),
}


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--profile", choices=sorted(PROFILES), default="quick")
    parser.add_argument("--mnist-root", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    return parser


def get_profile(name: str) -> RunProfile:
    return PROFILES[name]


def build_sampler_and_testset(
    m: int,
    N: int,
    p: float,
    q: float,
    beta: float,
    metric: str,
    profile: RunProfile,
    seed: int,
    mnist_root: Optional[str],
    chosen_labels: Optional[List[int]] = None,
):
    sampler, meta = build_sampler_from_mnist_class_clustered(
        m=m,
        N=N,
        p=p,
        q=q,
        beta=beta,
        metric=metric,
        seed=seed,
        root=mnist_root,
        chosen_labels=chosen_labels,
    )
    Xtest, ytest = sample_mnist_testset_aligned(
        sampler,
        n=profile.test_size,
        seed=seed,
        root=mnist_root,
    )
    return sampler, meta, Xtest, ytest


def train_before_after(
    sampler,
    Xtest: np.ndarray,
    ytest: np.ndarray,
    profile: RunProfile,
    shuffle_steps: int,
    device: Optional[str],
    seed: int,
):
    before = random_walk_sgd_classifier(
        sampler,
        max_iter=profile.max_iter,
        test_X=Xtest,
        test_y=ytest,
        num_path=profile.num_path_before,
        lr=1e-3,
        hidden=256,
        eval_every=profile.eval_every,
        optimizer_name="sgd",
        ema_alpha=0.9,
        device=device,
        seed=seed,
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
        device=device,
        seed=seed,
    )
    return before, after, shuffle_summary


def result_arrays(named_results: Iterable[Tuple[str, Dict[str, np.ndarray]]]) -> Dict[str, np.ndarray]:
    arrays = {}
    for label, res in named_results:
        key = label.lower().replace(" ", "_").replace("-", "_")
        arrays[f"{key}_mean_error"] = res["mean_error"]
        arrays[f"{key}_mean_loss"] = res["mean_loss"]
    return arrays

