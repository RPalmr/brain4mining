#!/usr/bin/env python3
"""Drive a Craftless Minecraft client from BRAND's decoded action stream."""

import argparse
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ACTION_STREAM, BrandNode, parse_actions, recent_stream_id


class CraftlessClient:
    def __init__(self, base_url, client_id):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", client_id):
            raise ValueError("invalid Craftless client ID")
        if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):\d+", base_url):
            raise ValueError("Craftless API must be a local loopback URL with a port")
        self.base = base_url.rstrip("/") + "/clients/" + client_id

    def _request(self, suffix, payload=None, timeout=10):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base + suffix,
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError("Craftless HTTP {}: {}".format(exc.code, exc.read().decode())) from exc

    def check_ready(self):
        actions = self._request("/actions")
        available = {item["id"] for item in actions if item.get("availability") == "available"}
        required = {"player.query", "player.look", "navigation.plan", "navigation.follow",
                    "screen.query"}
        missing = required - available
        if missing:
            raise RuntimeError("Craftless client lacks actions: " + ", ".join(sorted(missing)))

    def run(self, action, args=None, timeout=10):
        payload = {"action": action}
        if args is not None:
            payload["args"] = args
        result = self._request(":run", payload, timeout=timeout)
        if result.get("status") not in ("ACCEPTED", "COMPLETED"):
            raise RuntimeError("{}: {}".format(action, result.get("message", result)))
        return result

    def player(self):
        return self.run("player.query")["data"]

    def ensure_playing(self):
        screen = self.run("screen.query")["data"]
        if screen.get("open") and screen.get("title") == "Game Menu":
            self.run("screen.close")

    def turn(self, degrees):
        self.ensure_playing()
        before = self.player()
        rotation = before["rotation"]
        self.run("player.look", {"yaw": rotation["yaw"] + degrees, "pitch": rotation["pitch"]})
        return before["position"], self.player()["position"]

    def step(self, direction, distance):
        self.ensure_playing()
        before = self.player()
        position = before["position"]
        yaw = math.radians(before["rotation"]["yaw"])
        sign = 1 if direction == "forward" else -1
        target = {
            "x": math.floor(position["x"] - sign * math.sin(yaw) * distance),
            "y": math.floor(position["y"]),
            "z": math.floor(position["z"] + sign * math.cos(yaw) * distance),
        }
        plan = self.run("navigation.plan", {"goal": {"kind": "block", "position": target}})
        plan_id = plan["data"]["plan-id"]
        follow = self.run("navigation.follow", {"plan": {"id": plan_id}}, timeout=50)
        after = self.player()["position"]
        return position, after, follow["data"].get("state", "unknown")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--nickname", required=True)
    parser.add_argument("-i", "--redis-host", default="127.0.0.1")
    parser.add_argument("-p", "--redis-port", type=int, default=6379)
    parser.add_argument("-s", "--redis-socket")
    node = BrandNode(parser.parse_args())
    try:
        params = node.parameters
        source = params.get("input_stream", ACTION_STREAM)
        craftless = CraftlessClient(params["api_url"], params["client_id"])
        craftless.check_ready()
        repeat_ms = int(params.get("repeat_ms", 1200))
        max_age_ms = int(params.get("max_age_ms", 500))
        step_distance = float(params.get("step_distance", 2.0))
        turn_degrees = float(params.get("turn_degrees", 30.0))
        if repeat_ms <= 0 or max_age_ms <= 0 or not 0 < step_distance <= 3:
            raise ValueError("invalid timing or step distance")
        cursor = node.redis.xrevrange(source, count=1)
        cursor = cursor[0][0] if cursor else b"0-0"
        last_action = None
        last_sent = 0.0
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
                    except (KeyError, ValueError, TypeError) as exc:
                        node.status("NODE_WARNING", exc)
                        continue
                    selected = next((name for name in ("forward", "back", "left", "right")
                                     if name in actions), None)
                    if selected is None:
                        last_action = None
                        continue
                    now = time.monotonic()
                    if selected == last_action and (now - last_sent) * 1000 < repeat_ms:
                        continue
                    last_action, last_sent = selected, now
                    try:
                        if selected in ("forward", "back"):
                            before, after, result = craftless.step(selected, step_distance)
                        else:
                            before, after = craftless.turn(-turn_degrees if selected == "left" else turn_degrees)
                            result = "turned"
                        node.redis.xadd("minecraft_telemetry", {
                            "action": selected,
                            "result": result,
                            "before": json.dumps(before),
                            "after": json.dumps(after),
                        })
                    except Exception as exc:
                        node.status("NODE_WARNING", exc)
    except Exception as exc:
        node.status("NODE_FATAL_ERROR", exc)
        raise
    finally:
        node.close()


if __name__ == "__main__":
    main()
