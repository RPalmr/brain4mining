import json
import shutil
import signal
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

import redis


MODULE = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("redis-server"), "redis-server is required")
class RedisIntegrationTests(unittest.TestCase):
    def test_feature_reaches_adapter_and_times_out(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = subprocess.Popen([
            "redis-server", "--bind", "127.0.0.1", "--port", str(port),
            "--save", "", "--appendonly", "no"
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        children = []
        try:
            client = redis.Redis(host="127.0.0.1", port=port)
            for _ in range(50):
                try:
                    client.ping()
                    break
                except redis.ConnectionError:
                    time.sleep(0.02)
            else:
                self.fail("test Redis server did not start")
            graph = {"nodes": {
                "minecraft_decoder": {"parameters": {}},
                "minecraft_adapter": {"parameters": {"dry_run": True, "timeout_ms": 350}},
            }}
            client.xadd("supergraph_stream", {"data": json.dumps(graph)})
            for name in ("minecraft_decoder", "minecraft_adapter"):
                path = MODULE / "nodes" / name / (name + ".py")
                children.append(subprocess.Popen([
                    sys.executable, str(path), "-n", name, "-p", str(port)
                ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            for _ in range(50):
                ready = all(
                    any(entry[1].get(b"status") == b"NODE_READY"
                        for entry in client.xrange(name + "_state"))
                    for name in ("minecraft_decoder", "minecraft_adapter")
                )
                if ready:
                    break
                time.sleep(0.02)
            self.assertTrue(ready, "nodes did not reach NODE_READY")
            client.xadd("minecraft_features", {"features": json.dumps([1, 0, 0, 0, 0, 0, 0])})
            for _ in range(50):
                if client.xlen("minecraft_actions"):
                    break
                time.sleep(0.02)
            self.assertTrue(client.xlen("minecraft_actions"))
            self.assertEqual(json.loads(client.xrevrange("minecraft_actions", count=1)[0][1][b"actions"]),
                             ["forward"])
            time.sleep(0.5)
            children[-1].send_signal(signal.SIGINT)
            stdout, stderr = children[-1].communicate(timeout=3)
            self.assertEqual(children[-1].returncode, 0, stderr)
            self.assertIn("PRESS forward", stdout)
            self.assertIn("RELEASE forward", stdout)
        finally:
            for child in children:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    try:
                        child.communicate(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.communicate()
            server.terminate()
            try:
                server.wait(timeout=3)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
