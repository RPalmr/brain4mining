#!/usr/bin/env python3
"""Turn BRAND action updates into held Minecraft keyboard and mouse inputs."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ACTION_STREAM, BrandNode, parse_actions, recent_stream_id
from mac_input import MacInput


class ControlState:
    def __init__(self, output, timeout_ms):
        self.output = output
        self.timeout = timeout_ms / 1000.0
        self.active = set()
        self.last_update = None

    def update(self, actions, now=None):
        now = time.monotonic() if now is None else now
        for action in sorted(self.active - actions):
            self.output.release(action)
            self.active.remove(action)
        for action in sorted(actions - self.active):
            self.active.add(action)
            self.output.press(action)
        self.last_update = now

    def expire(self, now=None):
        now = time.monotonic() if now is None else now
        if self.last_update is not None and now - self.last_update >= self.timeout:
            self.release_all()
            self.last_update = None

    def release_all(self):
        failure = None
        for action in sorted(self.active):
            try:
                self.output.release(action)
                self.active.remove(action)
            except Exception as exc:
                failure = exc
        if failure:
            raise failure


class DryRunInput:
    def press(self, action):
        print("PRESS", action, flush=True)

    def release(self, action):
        print("RELEASE", action, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--nickname", required=True)
    parser.add_argument("-i", "--redis-host", default="127.0.0.1")
    parser.add_argument("-p", "--redis-port", type=int, default=6379)
    parser.add_argument("-s", "--redis-socket")
    node = BrandNode(parser.parse_args())
    state = None
    try:
        params = node.parameters
        source = params.get("input_stream", ACTION_STREAM)
        timeout_ms = int(params.get("timeout_ms", 350))
        max_age_ms = int(params.get("max_age_ms", 500))
        if timeout_ms <= 0 or max_age_ms <= 0:
            raise ValueError("timeouts must be positive")
        output = DryRunInput() if params.get("dry_run", True) else MacInput()
        state = ControlState(output, timeout_ms)
        cursor = node.redis.xrevrange(source, count=1)
        cursor = cursor[0][0] if cursor else b"0-0"
        node.status("NODE_READY")
        while node.running:
            entries = node.redis.xread({source: cursor}, count=20, block=100)
            for _stream, messages in entries:
                for stream_id, fields in messages:
                    cursor = stream_id
                    if not recent_stream_id(stream_id, max_age_ms):
                        continue
                    try:
                        actions = parse_actions(fields[b"actions"])
                    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                        node.status("NODE_WARNING", exc)
                        continue
                    state.update(actions)
            state.expire()
    except Exception as exc:
        node.status("NODE_FATAL_ERROR", exc)
        raise
    finally:
        try:
            if state:
                state.release_all()
        finally:
            node.close()


if __name__ == "__main__":
    main()
