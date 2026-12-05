#!/usr/bin/env python3
"""Replay real recorded EEG through a trained decoder into BRAND Minecraft."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import redis

from pipeline import (ACTION_ORDER, CHANNELS, TEST_RUNS, WINDOW_SECONDS,
                      action_scores, bandpower_features, clean_window, load_run,
                      run_number)


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "Data/eeg/physionet"
MODEL_DIR = ROOT / "Data/eeg/models"
FEATURE_STREAM = "minecraft_features"
SAMPLE_STREAM = "eeg_samples"
PREDICTION_STREAM = "eeg_predictions"


def label_at(run_data, seconds):
    mapping = {4: ("left", "right"), 8: ("left", "right"), 12: ("left", "right"),
               6: ("forward", "back"), 10: ("forward", "back"),
               14: ("forward", "back")}
    first, second = mapping[run_data["run"]]
    for onset, duration, code in run_data["annotations"]:
        if onset <= seconds < onset + duration:
            return {"T0": "idle", "T1": first, "T2": second}.get(code, "unknown")
    return "unknown"


def load_artifact(path):
    artifact = joblib.load(path)
    if artifact.get("channels") != list(CHANNELS):
        raise ValueError("model channel montage differs from the replay EEG")
    if artifact.get("window_seconds") != WINDOW_SECONDS:
        raise ValueError("model EEG window duration differs from replay")
    if not set(artifact["classes"]) >= {"idle", "left", "right", "forward", "back"}:
        raise ValueError("model lacks a required training class")
    return artifact


def run_paths(subject, data_dir, runs):
    subject_dir = data_dir / "MNE-eegbci-data/files/eegmmidb/1.0.0" / f"S{subject:03d}"
    paths = [subject_dir / f"S{subject:03d}R{run:02d}.edf" for run in runs]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing EEG files: " + ", ".join(str(path) for path in missing))
    return paths


def prediction(model, window, sfreq):
    if window.shape[1] < round(WINDOW_SECONDS * sfreq):
        return {action: 0.0 for action in ACTION_ORDER}, None, "buffering"
    if not clean_window(window):
        return {action: 0.0 for action in ACTION_ORDER}, None, "artifact"
    features = bandpower_features(window, sfreq).reshape(1, -1)
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    scores = action_scores(probabilities, classes)
    return scores, dict(zip(classes, map(float, probabilities))), "decoded"


def replay_run(run_data, model, client, speed, limit_seconds):
    sfreq = run_data["sfreq"]
    if abs(sfreq - 160.0) > 1e-6:
        raise ValueError("trained model expects 160 Hz EEG")
    step = int(round(0.25 * sfreq))
    window_length = int(round(WINDOW_SECONDS * sfreq))
    total = run_data["data"].shape[1]
    if limit_seconds is not None:
        total = min(total, int(round(limit_seconds * sfreq)))
    counts = Counter()
    for end in range(step, total + 1, step):
        start = end - step
        chunk = run_data["data"][:, start:end]
        window = run_data["data"][:, max(0, end - window_length):end]
        scores, probabilities, reason = prediction(model, window, sfreq)
        predicted = (max(scores, key=scores.get) if max(scores.values()) > 0 else "idle")
        recorded_time = end / sfreq
        truth = label_at(run_data, recorded_time - 0.001)
        counts[predicted] += 1
        if client is not None:
            client.xadd(SAMPLE_STREAM, {
                "source": "physionet_recorded_eeg",
                "subject": str(run_data.get("subject", 1)),
                "run": str(run_data["run"]),
                "time_seconds": f"{recorded_time:.3f}",
                "sampling_rate_hz": str(sfreq),
                "channels": json.dumps(list(CHANNELS)),
                "samples_uv": json.dumps(np.round(chunk * 1e6, 3).tolist()),
            }, maxlen=2000, approximate=True)
            client.xadd(FEATURE_STREAM, {
                "source": "physionet_recorded_eeg",
                "features": json.dumps([scores[action] for action in ACTION_ORDER]),
            })
            client.xadd(PREDICTION_STREAM, {
                "subject": str(run_data.get("subject", 1)),
                "run": str(run_data["run"]),
                "time_seconds": f"{recorded_time:.3f}",
                "recorded_label": truth,
                "predicted_action": predicted,
                "reason": reason,
                "probabilities": json.dumps(probabilities or {}),
            }, maxlen=2000, approximate=True)
        if speed:
            time.sleep(0.25 / speed)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--runs", nargs="+", type=int, default=list(TEST_RUNS))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--limit-seconds-per-run", type=float)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="replay speed; 1.0 matches the recorded sampling rate")
    parser.add_argument("--publish", action="store_true",
                        help="publish EEG-derived scores to BRAND and control Minecraft")
    parser.add_argument("--redis-host", default="127.0.0.1")
    parser.add_argument("--redis-port", type=int, default=6379)
    args = parser.parse_args()
    if not 0 < args.speed <= 20:
        parser.error("speed must be between 0 and 20")
    if args.limit_seconds_per_run is not None and args.limit_seconds_per_run < WINDOW_SECONDS:
        parser.error("limit must be at least one EEG window")
    if any(run not in TEST_RUNS for run in args.runs):
        parser.error("replay only held-out runs 12 and 14")
    model_path = args.model or MODEL_DIR / f"physionet_s{args.subject:03d}.joblib"
    artifact = load_artifact(model_path)
    if artifact["subject"] != args.subject:
        parser.error("model subject does not match EEG subject")
    client = None
    if args.publish:
        client = redis.Redis(host=args.redis_host, port=args.redis_port)
        client.ping()
    print("Source: real recorded PhysioNet EEG; subject {}; NOT live user EEG"
          .format(args.subject), flush=True)
    print("Model: {}; runs: {}; publish: {}".format(model_path, args.runs, args.publish),
          flush=True)
    try:
        for path in run_paths(args.subject, args.data_dir, args.runs):
            run_data = load_run(path)
            run_data["subject"] = args.subject
            counts = replay_run(run_data, artifact["model"], client,
                                args.speed, args.limit_seconds_per_run)
            print("Run {}: {} windows; issued {}".format(
                run_number(path), sum(counts.values()), dict(counts)), flush=True)
    finally:
        if client is not None:
            client.xadd(FEATURE_STREAM, {
                "source": "physionet_recorded_eeg",
                "features": json.dumps([0.0] * len(ACTION_ORDER)),
            })
            client.close()


if __name__ == "__main__":
    main()
