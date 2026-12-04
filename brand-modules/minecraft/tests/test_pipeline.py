import sys
import unittest
from pathlib import Path

import yaml

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
sys.path.insert(0, str(MODULE / "nodes" / "minecraft_adapter"))

from common import decode_features, parse_actions, smooth_features
from demo_signal import parse_sequence
from minecraft_adapter import ControlState


class FakeInput:
    def __init__(self):
        self.events = []

    def press(self, action):
        self.events.append(("press", action))

    def release(self, action):
        self.events.append(("release", action))


class PipelineTests(unittest.TestCase):
    def test_brand_graph_resolves_binaries(self):
        graph = yaml.safe_load((MODULE / "graphs" / "minecraft_demo.yaml").read_text())
        self.assertEqual(graph["graph_name"], "minecraft_demo")
        brand_root = MODULE.parents[1] / "brand"
        for node in graph["nodes"]:
            binary = (brand_root / node["module"] / "nodes" / node["name"]
                      / (node["name"] + ".bin")).resolve()
            self.assertTrue(binary.is_file(), binary)

    def test_decoder_hysteresis_and_opposing_directions(self):
        active = decode_features([0.9, 0, 0, 0, 0, 0, 0])
        self.assertEqual(active, {"forward"})
        self.assertEqual(decode_features([0.5, 0, 0, 0, 0, 0, 0], active), active)
        self.assertEqual(decode_features([0.2, 0, 0, 0, 0, 0, 0], active), set())
        self.assertEqual(decode_features([0.8, 0.9, 0, 0, 0, 0, 0]), {"back"})

    def test_feature_smoothing_rejects_a_single_spike(self):
        baseline = [0.0] * 7
        spike = smooth_features([1.0, 0, 0, 0, 0, 0, 0], baseline, alpha=0.4)
        self.assertEqual(decode_features(spike), set())
        sustained = smooth_features([1.0, 0, 0, 0, 0, 0, 0], spike, alpha=0.4)
        sustained = smooth_features([1.0, 0, 0, 0, 0, 0, 0], sustained, alpha=0.4)
        self.assertEqual(decode_features(sustained), {"forward"})

    def test_adapter_releases_on_timeout(self):
        output = FakeInput()
        state = ControlState(output, timeout_ms=350)
        state.update({"forward", "attack"}, now=10)
        state.expire(now=10.34)
        self.assertEqual(state.active, {"forward", "attack"})
        state.expire(now=10.36)
        self.assertEqual(state.active, set())
        self.assertEqual(output.events, [
            ("press", "attack"), ("press", "forward"),
            ("release", "attack"), ("release", "forward")
        ])

    def test_invalid_stream_data_rejected(self):
        with self.assertRaises(ValueError):
            decode_features([float("nan")] * 7)
        with self.assertRaises(ValueError):
            parse_actions(b'["unknown"]')
        with self.assertRaises(ValueError):
            parse_sequence("forward:-1")


if __name__ == "__main__":
    unittest.main()
