#!/usr/bin/env python3
"""Decode simulated activation features to a BRAND action stream."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ACTION_STREAM, FEATURE_STREAM, BrandNode, decode_features, recent_stream_id, smooth_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--nickname", required=True)
    parser.add_argument("-i", "--redis-host", default="127.0.0.1")
    parser.add_argument("-p", "--redis-port", type=int, default=6379)
    parser.add_argument("-s", "--redis-socket")
    node = BrandNode(parser.parse_args())
    params = node.parameters
    source = params.get("input_stream", FEATURE_STREAM)
    target = params.get("output_stream", ACTION_STREAM)
    debug_stream = params.get("debug_stream")
    on = float(params.get("on_threshold", 0.7))
    off = float(params.get("off_threshold", 0.45))
    max_age_ms = int(params.get("max_age_ms", 500))
    smoothing_alpha = float(params.get("smoothing_alpha", 1.0))
    current = set()
    smoothed = None
    last_feature_time = None
    cursor = node.redis.xrevrange(source, count=1)
    cursor = cursor[0][0] if cursor else b"0-0"
    node.status("NODE_READY")
    try:
        while node.running:
            entries = node.redis.xread({source: cursor}, count=20, block=100)
            for _stream, messages in entries:
                for stream_id, fields in messages:
                    cursor = stream_id
                    if not recent_stream_id(stream_id, max_age_ms):
                        continue
                    try:
                        features = json.loads(fields[b"features"])
                        now = time.monotonic()
                        if last_feature_time is not None and now - last_feature_time > max_age_ms / 1000:
                            smoothed = None
                            current = set()
                        smoothed = smooth_features(features, smoothed, smoothing_alpha)
                        current = decode_features(smoothed, current, on, off)
                        last_feature_time = now
                    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                        node.status("NODE_WARNING", exc)
                        continue
                    node.redis.xadd(target, {"actions": json.dumps(sorted(current))})
                    if debug_stream:
                        node.redis.xadd(debug_stream, {
                            "raw": json.dumps(features),
                            "smoothed": json.dumps(smoothed),
                            "actions": json.dumps(sorted(current)),
                        }, maxlen=2000, approximate=True)
    except Exception as exc:
        node.status("NODE_FATAL_ERROR", exc)
        raise
    finally:
        node.close()


if __name__ == "__main__":
    main()
