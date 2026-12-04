import sys
import unittest
from pathlib import Path

import numpy as np

EEG = Path(__file__).resolve().parents[1] / "eeg"
sys.path.insert(0, str(EEG))

from pipeline import (ACTION_ORDER, CHANNELS, TEST_RUNS, TRAIN_RUNS,
                      action_scores, bandpower_features, clean_window,
                      labelled_windows)


class EEGPipelineTests(unittest.TestCase):
    def test_run_split_and_annotation_mapping(self):
        self.assertFalse(set(TRAIN_RUNS) & set(TEST_RUNS))
        samples = np.zeros((len(CHANNELS), 160 * 9))
        annotations = [(0.0, 4.1, "T1"), (4.2, 4.1, "T2")]
        hand_run = {"run": 4, "sfreq": 160, "data": samples,
                    "annotations": annotations}
        foot_run = dict(hand_run, run=6)
        self.assertEqual([x["label"] for x in labelled_windows(hand_run)],
                         ["left", "right"])
        self.assertEqual([x["label"] for x in labelled_windows(foot_run)],
                         ["forward", "back"])

    def test_real_frequency_features_and_artifact_rejection(self):
        times = np.arange(320) / 160
        window = np.vstack([
            10e-6 * np.sin(2 * np.pi * 10 * times)
            if index < 4 else 10e-6 * np.sin(2 * np.pi * 20 * times)
            for index in range(len(CHANNELS))
        ])
        features = bandpower_features(window, 160)
        self.assertEqual(features.shape, (14,))
        self.assertGreater(features[0], features[7])
        self.assertGreater(features[11], features[4])
        window[0, 1] = 1e-3
        self.assertFalse(clean_window(window))

    def test_model_decision_is_a_safe_seven_score_vector(self):
        classes = ["back", "forward", "idle", "left", "right"]
        scores = action_scores([0.05, 0.7, 0.1, 0.1, 0.05], classes)
        self.assertEqual(tuple(scores), ACTION_ORDER)
        self.assertEqual(scores["forward"], 1.0)
        self.assertEqual(sum(scores.values()), 1.0)
        self.assertTrue(all(scores[name] == 0 for name in ("jump", "attack", "use")))
        self.assertEqual(sum(action_scores([0.2, 0.2, 0.3, 0.2, 0.1],
                                           classes).values()), 0)


if __name__ == "__main__":
    unittest.main()
