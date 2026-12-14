"""Share a single frozen model between live Gazebo calls and the order panel."""

import hashlib
import json
import math
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from swarm_telepathy.recovery_pair.control_grid import POLICY

from .common import CACHE
from .inference import MENUS, Runtime
from .panel import panel
from .regimes import inference


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, value):
        data = json.dumps(value, allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send({"ready": True, "policy_sha256": POLICY})

    def do_POST(self):
        assert self.path == "/choose"
        n = int(self.headers["Content-Length"])
        assert 0 < n < 80000
        req = json.loads(self.rfile.read(n))
        role = req["role"]
        menu = MENUS[role]
        allowed = req["allowed_actions"]
        assert allowed and set(allowed) <= set(menu)
        msg = req["messages"]
        assert [m["role"] for m in msg] == ["system", "user"]
        start = time.monotonic()
        text = tuple(m["content"] for m in msg)
        rt = self.server.rt
        p = rt.score("adapted", role, [text])[0]
        scores = {a: math.log(max(v, 1e-45)) for a, v in zip(menu, p, strict=True)}
        ret = {
            "action": max(allowed, key=scores.get),
            "role": role,
            "allowed_actions": allowed,
            "raw_action": max(menu, key=scores.get),
            "menu_logps": scores,
            "policy_sha256": POLICY,
            "prompt_sha256": hashlib.sha256(
                json.dumps(msg, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
            ).hexdigest(),
            "seconds": time.monotonic() - start,
            "smoke": False,
        }
        self.send(ret)


def run():
    rt = Runtime()
    srv = HTTPServer(("127.0.0.1", 18637), Handler)
    srv.rt = rt
    srv.timeout = 0
    rt.server = srv
    inference(rt)
    panel(rt, "stage1")
    rt.server = None
    srv.timeout = 0.5
    print("Frozen order and reliability panels complete; serving remaining Gazebo calls", flush=True)  # noqa: T201
    while not (CACHE / "gazebo-complete.json").exists():
        srv.handle_request()
    srv.server_close()


if __name__ == "__main__":
    run()
