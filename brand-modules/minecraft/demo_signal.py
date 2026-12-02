#!/usr/bin/env python3
"""Publish noisy, synthetic activation vectors to a BRAND Redis stream."""

import argparse
import json
import random
import time

import redis

from common import ACTIONS, FEATURE_STREAM


def parse_sequence(value):
    segments = []
    for part in value.split(","):
        name, separator, seconds = part.partition(":")
        if not separator:
            raise ValueError("each segment needs actions:seconds")
        names = set() if name == "idle" else set(name.split("+"))
        if any(action not in ACTIONS for action in names):
            raise ValueError("unknown action in " + name)
        duration = float(seconds)
        if duration <= 0 or duration > 30:
            raise ValueError("each segment must last between 0 and 30 seconds")
        segments.append((names, duration))
    return segments


def publish_segment(client, actions, duration, rate, noise, rng):
    end = time.monotonic() + duration
    while time.monotonic() < end:
        features = [max(0.0, min(1.0, (1.0 if action in actions else 0.0)
                                  + rng.gauss(0, noise))) for action in ACTIONS]
        client.xadd(FEATURE_STREAM, {"source": "synthetic",
                                     "features": json.dumps(features)})
        time.sleep(1.0 / rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default="forward:2,forward+jump:0.5,idle:0.5,attack:1")
    parser.add_argument("--countdown", type=float, default=5)
    parser.add_argument("--rate", type=float, default=10)
    parser.add_argument("--noise", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat", action="store_true", help="keep cycling the sequence until interrupted")
    parser.add_argument("--redis-host", default="127.0.0.1")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--redis-socket")
    args = parser.parse_args()
    if args.rate <= 0 or args.rate > 100 or args.noise < 0 or args.countdown < 0:
        parser.error("rate must be 0–100 Hz; noise and countdown must be nonnegative")
    try:
        sequence = parse_sequence(args.sequence)
    except ValueError as exc:
        parser.error(str(exc))
    client = (redis.Redis(unix_socket_path=args.redis_socket) if args.redis_socket
              else redis.Redis(host=args.redis_host, port=args.redis_port))
    client.ping()
    rng = random.Random(args.seed)
    print("Starting in {:.1f} seconds...".format(args.countdown), flush=True)
    time.sleep(args.countdown)
    try:
        while True:
            for actions, duration in sequence:
                print("+".join(sorted(actions)) if actions else "idle", duration, flush=True)
                publish_segment(client, actions, duration, args.rate, args.noise, rng)
            if not args.repeat:
                break
    except KeyboardInterrupt:
        print("Stopped", flush=True)
    finally:
        publish_segment(client, set(), 0.5, args.rate, 0, rng)
        client.close()


if __name__ == "__main__":
    main()
