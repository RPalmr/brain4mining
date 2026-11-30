"""Shared protocol and state logic for the BRAND Minecraft demo."""

import json
import math
import signal
import time

import redis


ACTIONS = ("forward", "back", "left", "right", "jump", "attack", "use")
FEATURE_STREAM = "minecraft_features"
ACTION_STREAM = "minecraft_actions"


def decode_features(values, previous=(), on_threshold=0.7, off_threshold=0.45):
    """Decode seven simulated activation channels with hysteresis."""
    if not isinstance(values, list) or len(values) != len(ACTIONS):
        raise ValueError("features must be a seven-number JSON array")
    if not 0 <= off_threshold < on_threshold <= 1:
        raise ValueError("thresholds must satisfy 0 <= off < on <= 1")
    active = set(previous)
    result = set()
    for action, value in zip(ACTIONS, values):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("feature values must be finite numbers")
        if value >= (off_threshold if action in active else on_threshold):
            result.add(action)
    # Opposing directions cannot be held together.
    for first, second in (("forward", "back"), ("left", "right")):
        if first in result and second in result:
            if values[ACTIONS.index(first)] >= values[ACTIONS.index(second)]:
                result.remove(second)
            else:
                result.remove(first)
    return result


def smooth_features(values, previous=None, alpha=1.0):
    """Apply a per-channel exponential moving average to valid feature values."""
    if not 0 < alpha <= 1:
        raise ValueError("smoothing alpha must be in (0, 1]")
    if not isinstance(values, list) or len(values) != len(ACTIONS):
        raise ValueError("features must be a seven-number JSON array")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values):
        raise ValueError("feature values must be finite numbers")
    if previous is None:
        return list(values)
    return [alpha * value + (1 - alpha) * prior for value, prior in zip(values, previous)]


def parse_actions(raw):
    actions = json.loads(raw)
    if not isinstance(actions, list) or any(action not in ACTIONS for action in actions):
        raise ValueError("actions must be a JSON array of known action names")
    return set(actions)


class BrandNode:
    """Small BRAND-compatible Redis stream node; avoids hardware dependencies."""

    def __init__(self, args):
        self.name = args.nickname
        self.running = True
        if args.redis_socket:
            self.redis = redis.Redis(unix_socket_path=args.redis_socket)
        else:
            self.redis = redis.Redis(host=args.redis_host, port=args.redis_port)
        self.redis.ping()
        entry = self.redis.xrevrange("supergraph_stream", count=1)
        if not entry:
            raise RuntimeError("supergraph_stream is empty; start this node through BRAND")
        graph = json.loads(entry[0][1][b"data"])
        self.parameters = graph["nodes"][self.name]["parameters"]
        self.status("NODE_STARTED")
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)

    def status(self, state, message=None):
        fields = {"status": state}
        if message:
            fields["message"] = str(message)
        self.redis.xadd(self.name + "_state", fields)

    def stop(self, _sig, _frame):
        self.running = False

    def close(self):
        self.status("NODE_SHUTDOWN")
        self.redis.close()


def recent_stream_id(stream_id, max_age_ms):
    timestamp_ms = int(stream_id.split(b"-", 1)[0])
    return 0 <= time.time() * 1000 - timestamp_ms <= max_age_ms
