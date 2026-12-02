#!/usr/bin/env python3
"""Hold controls in one Craftless Minecraft process from BRAND action updates."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT))
sys.path.insert(0, str(MODULE_ROOT / "nodes" / "minecraft_adapter"))
sys.path.insert(0, str(MODULE_ROOT / "nodes" / "minecraft_craftless_adapter"))
from common import ACTION_STREAM, BrandNode, parse_actions, recent_stream_id
from mac_input import MacInput
from minecraft_adapter import ControlState
from minecraft_craftless_adapter import CraftlessClient


def client_process_id(client, workspace):
    info = client._request("")
    if info.get("state") != "CONNECTED":
        raise RuntimeError("Craftless client is not connected")
    runtime = Path(info["instance"]["files"]["runtimeRoot"])
    if runtime.is_absolute() or ".." in runtime.parts:
        raise ValueError("invalid Craftless runtime path")
    log_file = workspace / runtime / "logs" / "client.log"
    result = subprocess.run(["lsof", "-t", str(log_file)], capture_output=True,
                            text=True, timeout=3, check=True)
    ids = {int(line) for line in result.stdout.splitlines() if line.strip()}
    if len(ids) != 1:
        raise RuntimeError("expected one Craftless client process, found {}".format(len(ids)))
    return ids.pop()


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
        craftless = CraftlessClient(params["api_url"], params["client_id"])
        workspace = Path(params.get("craftless_workspace",
                                    Path(__file__).resolve().parents[4] / ".craftless/workspace"))
        target_pid = client_process_id(craftless, workspace)
        state = ControlState(MacInput(target_pid=target_pid), int(params.get("timeout_ms", 350)))
        max_age_ms = int(params.get("max_age_ms", 500))
        turn_rate = float(params.get("turn_rate_deg_s", 45))
        if max_age_ms <= 0 or not 0 < turn_rate <= 180:
            raise ValueError("invalid max age or turn rate")
        cursor = node.redis.xrevrange(source, count=1)
        cursor = cursor[0][0] if cursor else b"0-0"
        last_check = 0.0
        last_telemetry = 0.0
        last_action_time = 0.0
        last_turn_time = time.monotonic()
        turn_dir = 0
        node.status("NODE_READY", "target PID {}".format(target_pid))
        while node.running:
            now = time.monotonic()
            if now - last_check >= 0.5:
                if client_process_id(craftless, workspace) != target_pid:
                    raise RuntimeError("Craftless client process changed; stop controls")
                craftless.ensure_playing()
                last_check = now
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
                    turn_dir = int("right" in actions) - int("left" in actions)
                    last_action_time = time.monotonic()
                    state.update(actions - {"left", "right"})
            state.expire()
            now = time.monotonic()
            if now - last_action_time >= state.timeout:
                turn_dir = 0
            if turn_dir and now - last_turn_time >= 0.05:
                player = craftless.player()
                delta = turn_dir * turn_rate * min(now - last_turn_time, 0.15)
                craftless.run("player.look", {
                    "yaw": player["rotation"]["yaw"] + delta,
                    "pitch": player["rotation"]["pitch"],
                })
                last_turn_time = now
            elif not turn_dir:
                last_turn_time = now
            if time.monotonic() - last_telemetry >= 1.0:
                player = craftless.player()
                node.redis.xadd("minecraft_telemetry", {
                    "source": "smooth",
                    "actions": json.dumps(sorted(state.active | ({"right"} if turn_dir > 0
                                                              else {"left"} if turn_dir < 0 else set()))),
                    "position": json.dumps(player["position"]),
                    "rotation": json.dumps(player["rotation"]),
                })
                last_telemetry = time.monotonic()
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
