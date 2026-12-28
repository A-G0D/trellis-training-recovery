"""Run a real disposable server with an ephemeral port and private state."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


class Server:
    def __init__(self, folder, slots):
        self.folder = folder
        self.slots = slots

    def start(self):
        self.proc = subprocess.Popen(
            [sys.executable, "app.py", "--state", self.folder, "--slots", str(self.slots),
             "--port", "0"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
        self.url = self.proc.stdout.readline().strip()
        if not self.url:
            raise RuntimeError("Server failed to start")

    def stop(self):
        self.proc.kill()
        self.proc.wait(timeout=5)
        self.proc.stdout.close()

    def request(self, path="/api/runs", spec=None, **headers):
        body = json.dumps(spec).encode() if spec is not None else None
        req = Request(self.url + path, data=body, headers={"Content-Type": "application/json", **headers})
        with urlopen(req, timeout=5) as response:
            return response.read()

    def submit(self, spec):
        return json.loads(self.request(spec=spec))["id"]

    def wait(self, rid, condition=lambda r: r["state"] in {"done", "failed", "cancelled"}):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            snap = json.loads(self.request())
            r = next(r for r in snap["runs"] if r["id"] == rid)
            if condition(r):
                return r
            time.sleep(.01)
        raise TimeoutError("Run did not reach expected state")


@contextmanager
def live(slots=2):
    with tempfile.TemporaryDirectory() as folder:
        s = Server(folder, slots)
        s.start()
        try:
            yield s
        finally:
            s.stop()
