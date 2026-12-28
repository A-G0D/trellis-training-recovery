"""Loopback-only Trellis console and export API."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
import re
from threading import Thread
import time
from zipfile import ZipFile

from scheduler import ROOT, Scheduler, encode


def manifest_zip(q, rid):
    run = q.get(rid)
    if run["state"] != "done":
        raise ValueError("Only completed experiments can be exported")
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr("manifest.json", json.dumps(run, indent=2))
        z.writestr("data/README.md", (ROOT / "data/README.md").read_bytes())
        z.writestr("data/wine.data", q.blob(run["data"]))
        for k, j in run["jobs"].items():
            z.writestr(k + ".json", q.blob(j["artifact"]))
    return buf.getvalue()


def metrics_csv(q):
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "state", "seed", "epochs", "penalty", "cpu", "fingerprint",
                     "wall_s", "queue_s", "retries", "model", "accuracy", "macro_f1",
                     "log_loss", "artifact"])
    snap = q.snapshot()
    for r in snap["runs"]:
        attempts = [a for j in r["jobs"].values() for a in j["attempts"]]
        common = [r["id"], r["state"], *[r["spec"][k] for k in ("seed", "epochs", "penalty", "cpu")],
                  r["fingerprint"], r.get("end", snap["now"]) - r["created"],
                  sum(a["queue"] for a in attempts),
                  sum(max(0, len(j["attempts"]) - 1) for j in r["jobs"].values())]
        if "metrics" not in r:
            writer.writerow(common + [""] * 5)
        for name, m in r.get("metrics", {}).items():
            writer.writerow(common + [name, m["accuracy"], m["macro_f1"], m["log_loss"],
                                      r["jobs"][name]["artifact"]])
    return buf.getvalue().encode()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(3)

    def log_message(self, *args):
        pass

    def send(self, code, body, mime="application/json", filename=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def dispatch(self):
        q = self.server.scheduler
        host = self.headers.get("Host", "")
        if host not in {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}:
            return self.send(403, b'{"error":"Invalid host"}')
        if self.command == "POST":
            if (self.headers.get("Origin", f"http://{host}") != f"http://{host}"
                    or self.headers.get("Content-Type") != "application/json"
                    or "Transfer-Encoding" in self.headers):
                return self.send(403, b'{"error":"Expected same-origin JSON"}')
            n = int(self.headers.get("Content-Length", "-1"))
            if not 0 < n <= 1024:
                return self.send(413, b'{"error":"Invalid request size"}')
            spec = json.loads(self.rfile.read(n))
            if self.path == "/api/runs":
                return self.send(201, encode({"id": q.submit(spec)}))
            if match := re.fullmatch(r"/api/runs/([0-9]{1,5})/cancel", self.path):
                if spec != {}:
                    raise ValueError("Expected empty object")
                return self.send(200, encode({"cancelled": q.cancel(int(match[1]))}))
        else:
            if self.path in ("/", "/app.js", "/style.css"):
                name, mime = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                              "/style.css": ("style.css", "text/css")}[self.path]
                return self.send(200, (ROOT / "web" / name).read_bytes(), mime + "; charset=utf-8")
            if self.path == "/api/runs":
                return self.send(200, encode(q.snapshot()))
            if self.path == "/metrics.csv":
                return self.send(200, metrics_csv(q), "text/csv", "trellis.csv")
            if match := re.fullmatch(r"/api/runs/([0-9]{1,5})\.zip", self.path):
                return self.send(200, manifest_zip(q, int(match[1])), "application/zip",
                                 f"trellis-{match[1]}.zip")
            if match := re.fullmatch(r"/api/artifacts/([0-9a-f]{64})", self.path):
                if match[1] != self.server.raw_digest:
                    return self.send(200, q.blob(match[1]), "application/json", match[1] + ".json")
        return self.send(404, b'{"error":"Unknown resource"}')

    def do_GET(self):
        try:
            self.dispatch()
        except KeyError:
            self.send(404, b'{"error":"Run or artifact missing"}')
        except (ValueError, RecursionError, OverflowError) as exc:
            msg = str(exc) if type(exc) is ValueError else "Invalid JSON input"
            self.send(400, encode({"error": msg}))

    do_POST = do_GET


def main():
    from scheduler import DATA
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", default=".state")
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--slots", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.scheduler = q = Scheduler(args.state, args.slots)
        server.raw_digest = DATA
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            while True:
                q.tick()
                time.sleep(.01 if q.children else .04)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
            q.close()


if __name__ == "__main__":
    main()
