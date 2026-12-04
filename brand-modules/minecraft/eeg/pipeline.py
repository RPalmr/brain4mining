"""PhysioNet motor-imagery EEG preparation shared by training and replay."""

import re
from pathlib import Path

import mne
import numpy as np
from scipy.signal import welch


CHANNELS = ("FC3", "FC4", "C3", "C4", "Cz", "CP3", "CP4")
BANDS_HZ = ((8.0, 12.0), (13.0, 30.0))
WINDOW_SECONDS = 2.0
TRAIN_RUNS = (4, 6, 8, 10)
TEST_RUNS = (12, 14)
ALL_RUNS = TRAIN_RUNS + TEST_RUNS
CLASSES = ("idle", "left", "right", "forward", "back")
ACTION_ORDER = ("forward", "back", "left", "right", "jump", "attack", "use")
RUN_LABELS = {
    4: {"T0": "idle", "T1": "left", "T2": "right"},
    8: {"T0": "idle", "T1": "left", "T2": "right"},
    12: {"T0": "idle", "T1": "left", "T2": "right"},
    6: {"T0": "idle", "T1": "forward", "T2": "back"},
    10: {"T0": "idle", "T1": "forward", "T2": "back"},
    14: {"T0": "idle", "T1": "forward", "T2": "back"},
}


def run_number(path):
    match = re.search(r"R(\d{2})\.edf$", Path(path).name, re.IGNORECASE)
    if not match:
        raise ValueError("not a PhysioNet EEGBCI EDF run: {}".format(path))
    run = int(match.group(1))
    if run not in RUN_LABELS:
        raise ValueError("run {} is not a supported motor-imagery run".format(run))
    return run


def load_run(path):
    """Read real EEG and its EDF+ task annotations, preserving run boundaries."""
    run = run_number(path)
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    mne.datasets.eegbci.standardize(raw)
    missing = set(CHANNELS) - set(raw.ch_names)
    if missing:
        raise ValueError("missing EEG channels: " + ", ".join(sorted(missing)))
    sfreq = float(raw.info["sfreq"])
    if not 100 <= sfreq <= 1000:
        raise ValueError("unexpected EEG sampling rate: {}".format(sfreq))
    data = raw.get_data(picks=list(CHANNELS))
    annotations = list(zip(raw.annotations.onset, raw.annotations.duration,
                           raw.annotations.description))
    if not annotations:
        raise ValueError("EDF run has no task annotations")
    return {"run": run, "sfreq": sfreq, "data": data,
            "channels": CHANNELS, "annotations": annotations}


def clean_window(window, max_abs_volts=500e-6):
    """Reject missing samples and very large artifacts before game control."""
    return (window.ndim == 2 and window.shape[0] == len(CHANNELS)
            and window.shape[1] > 0
            and np.isfinite(window).all()
            and np.max(np.abs(window)) <= max_abs_volts)


def bandpower_features(window, sfreq):
    """Log mu and beta power for fixed sensorimotor EEG channels."""
    if not clean_window(window):
        raise ValueError("invalid or artifact-contaminated EEG window")
    if window.shape[1] < int(round(WINDOW_SECONDS * sfreq)):
        raise ValueError("EEG window is too short")
    window = window - window.mean(axis=1, keepdims=True)
    frequencies, power = welch(window, fs=sfreq, window="hann",
                               nperseg=window.shape[1], axis=1, detrend="constant")
    features = []
    for low, high in BANDS_HZ:
        band = (frequencies >= low) & (frequencies <= high)
        if band.sum() < 2:
            raise ValueError("sampling rate does not resolve an EEG frequency band")
        features.extend(np.log10(np.trapezoid(power[:, band],
                                             frequencies[band], axis=1) + 1e-20))
    return np.asarray(features, dtype=np.float64)


def labelled_windows(run_data, offset_seconds=1.0):
    """Use one nonoverlapping-in-trial 2 s window per recorded cue/rest segment."""
    sfreq = run_data["sfreq"]
    length = int(round(WINDOW_SECONDS * sfreq))
    mapping = RUN_LABELS[run_data["run"]]
    for onset, duration, code in run_data["annotations"]:
        if code not in mapping or offset_seconds + WINDOW_SECONDS > duration:
            continue
        start = int(round((onset + offset_seconds) * sfreq))
        stop = start + length
        if stop > run_data["data"].shape[1]:
            continue
        window = run_data["data"][:, start:stop]
        if clean_window(window):
            yield {"window": window, "label": mapping[code],
                   "run": run_data["run"], "onset": float(onset)}


def training_arrays(paths):
    x, y, runs = [], [], []
    for path in paths:
        run_data = load_run(path)
        for trial in labelled_windows(run_data):
            x.append(bandpower_features(trial["window"], run_data["sfreq"]))
            y.append(trial["label"])
            runs.append(trial["run"])
    if not x:
        raise ValueError("no usable labeled EEG windows")
    return np.vstack(x), np.asarray(y), np.asarray(runs)


def action_scores(probabilities, classes, minimum_probability=0.5,
                  minimum_margin=0.08):
    """Conservatively map one predicted imagery class to seven game scores."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(classes),) or not np.isfinite(probabilities).all():
        raise ValueError("invalid classifier probabilities")
    scores = {action: 0.0 for action in ACTION_ORDER}
    winner = classes[int(np.argmax(probabilities))]
    if winner == "idle":
        return scores
    best = float(np.max(probabilities))
    idle_probability = float(probabilities[list(classes).index("idle")])
    if best >= minimum_probability and best - idle_probability >= minimum_margin:
        scores[winner] = 1.0
    return scores
