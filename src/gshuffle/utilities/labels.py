from __future__ import annotations

from typing import Optional

import numpy as np


def counts_dict(values) -> dict:
    arr = np.asarray(values)
    labels, counts = np.unique(arr, return_counts=True)
    return {int(label): int(count) for label, count in zip(labels, counts)}


def label_alignment_report(sampler, test_y, test_y_original: Optional[np.ndarray] = None) -> dict:
    report = {
        "classes_original_order": [int(x) for x in sampler.classes_.tolist()],
        "encoding_original_to_model": {str(int(k)): int(v) for k, v in sampler.enc_.items()},
        "decoding_model_to_original": {str(int(k)): int(v) for k, v in sampler.dec_.items()},
        "train_original_counts": counts_dict(sampler.y_raw),
        "train_encoded_counts": counts_dict(sampler.y_enc),
        "test_encoded_counts": counts_dict(test_y),
    }
    if test_y_original is not None:
        report["test_original_counts"] = counts_dict(test_y_original)
        reencoded = np.array([sampler.enc_[int(label)] for label in test_y_original], dtype=int)
        report["test_reencode_matches_returned"] = bool(np.array_equal(reencoded, np.asarray(test_y, dtype=int)))
    return report

