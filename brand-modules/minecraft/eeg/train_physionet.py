#!/usr/bin/env python3
"""Train and honestly evaluate a motor-imagery decoder on real PhysioNet EEG."""

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import mne
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline import (ALL_RUNS, CHANNELS, CLASSES, TEST_RUNS, TRAIN_RUNS,
                      WINDOW_SECONDS, action_scores, training_arrays)


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "Data/eeg/physionet"
MODEL_DIR = ROOT / "Data/eeg/models"


def models():
    return {
        "lda_shrinkage": make_pipeline(
            StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "logistic_C0.1": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced",
                                                 max_iter=3000)),
        "logistic_C1": make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                 max_iter=3000)),
    }


def select_model(x, y, runs):
    """Choose a model using only the first two complete run pairs."""
    pair = np.where(np.isin(runs, (4, 6)), 0, 1)
    scores = {}
    for name, candidate in models().items():
        folds = []
        for held_out_pair in (0, 1):
            train = pair != held_out_pair
            validation = ~train
            candidate.fit(x[train], y[train])
            predicted = candidate.predict(x[validation])
            folds.append(float(f1_score(y[validation], predicted, labels=CLASSES,
                                        average="macro", zero_division=0)))
        scores[name] = folds
    selected = max(scores, key=lambda name: (np.mean(scores[name]), -list(models()).index(name)))
    return selected, scores


def train(subject, data_dir, model_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = mne.datasets.eegbci.load_data(
        subject, list(ALL_RUNS), path=data_dir, update_path=False, verbose="ERROR")
    x, y, runs = training_arrays(paths)
    training = np.isin(runs, TRAIN_RUNS)
    testing = np.isin(runs, TEST_RUNS)
    if not training.any() or not testing.any():
        raise RuntimeError("missing train or held-out EEG runs")
    if set(y[training]) != set(CLASSES) or set(y[testing]) != set(CLASSES):
        raise RuntimeError("train/test split does not contain all five classes")

    selected, cross_validation = select_model(x[training], y[training], runs[training])
    model = models()[selected]
    model.fit(x[training], y[training])
    predicted = model.predict(x[testing])
    test_truth = y[testing]
    gated = []
    for probabilities in model.predict_proba(x[testing]):
        scores = action_scores(probabilities, model.classes_)
        gated.append(max(scores, key=scores.get) if max(scores.values()) else "idle")
    gated = np.asarray(gated)
    idle = test_truth == "idle"
    action = ~idle
    report = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery Dataset 1.0.0",
        "dataset_url": "https://physionet.org/content/eegmmidb/1.0.0/",
        "subject": subject,
        "data_kind": "recorded motor-imagery EEG, not live user EEG",
        "channels": list(CHANNELS),
        "sampling_rate_hz": 160,
        "window_seconds": WINDOW_SECONDS,
        "window_start_after_cue_seconds": 1.0,
        "train_runs": list(TRAIN_RUNS),
        "held_out_runs": list(TEST_RUNS),
        "train_counts": dict(Counter(y[training])),
        "held_out_counts": dict(Counter(test_truth)),
        "model_selection_train_pair_macro_f1": cross_validation,
        "selected_model": selected,
        "held_out": {
            "accuracy": float(accuracy_score(test_truth, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(test_truth, predicted)),
            "macro_f1": float(f1_score(test_truth, predicted, labels=CLASSES,
                                        average="macro", zero_division=0)),
            "majority_idle_accuracy": float(np.mean(test_truth == "idle")),
            "false_action_fraction_during_idle": float(
                np.mean(predicted[test_truth == "idle"] != "idle")),
            "gated_action_output": {
                "false_action_fraction_during_idle": float(np.mean(gated[idle] != "idle")),
                "correct_action_fraction_during_action": float(
                    np.mean(gated[action] == test_truth[action])),
                "issued_action_fraction": float(np.mean(gated != "idle")),
            },
            "classification": classification_report(test_truth, predicted,
                                                     labels=CLASSES, output_dict=True,
                                                     zero_division=0),
            "confusion_labels": list(CLASSES),
            "confusion_matrix": confusion_matrix(test_truth, predicted,
                                                 labels=CLASSES).tolist(),
        },
        "command_mapping": {
            "left_fist": "left", "right_fist": "right",
            "both_fists": "forward", "both_feet": "back",
            "jump": "untrained", "attack": "untrained", "use": "untrained",
        },
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"physionet_s{subject:03d}.joblib"
    report_path = model_dir / f"physionet_s{subject:03d}_report.json"
    joblib.dump({
        "model": model,
        "subject": subject,
        "dataset": report["dataset"],
        "channels": list(CHANNELS),
        "sampling_rate_hz": 160,
        "window_seconds": WINDOW_SECONDS,
        "classes": model.classes_.tolist(),
        "train_runs": list(TRAIN_RUNS),
        "held_out_runs": list(TEST_RUNS),
    }, artifact_path)
    report_path.write_text(json.dumps(report, indent=2, default=lambda value: value.item())
                           + "\n")
    return artifact_path, report_path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    if not 1 <= args.subject <= 109:
        parser.error("subject must be 1 through 109")
    artifact, report_path, report = train(args.subject, args.data_dir, args.model_dir)
    print("Model:", artifact)
    print("Report:", report_path)
    print("Held-out macro F1: {:.3f}; balanced accuracy: {:.3f}; majority-idle accuracy: {:.3f}"
          .format(report["held_out"]["macro_f1"], report["held_out"]["balanced_accuracy"],
                  report["held_out"]["majority_idle_accuracy"]))


if __name__ == "__main__":
    main()
