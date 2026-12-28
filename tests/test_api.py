import csv
import hashlib
import io
import json
import unittest
from urllib.error import HTTPError
from zipfile import ZipFile

from tests.live import live
from tests.test_scheduler import SPEC


def check_zip(body):
    with ZipFile(io.BytesIO(body)) as z:
        run = json.loads(z.read("manifest.json"))
        assert z.testzip() is None
        assert b"CC BY 4.0" in z.read("data/README.md")
        assert hashlib.sha256(z.read("data/wine.data")).hexdigest() == run["data"]
        for k, j in run["jobs"].items():
            assert hashlib.sha256(z.read(k + ".json")).hexdigest() == j["artifact"]
        score = json.loads(z.read("score.json"))
        for name, metrics in run["metrics"].items():
            assert all(score[name][k] == v for k, v in metrics.items())
        return run


class API(unittest.TestCase):
    def test_boundaries(self):
        with live() as s:
            for path, spec, headers, status in [
                ("/../app.py", None, {}, 404),
                ("/api/artifacts/../../etc/passwd", None, {}, 404),
                ("/api/runs", SPEC, {"Origin": "https://other.invalid"}, 403),
                ("/api/runs", SPEC, {"Host": "other.invalid"}, 403),
                ("/api/runs", SPEC, {"Content-Type": "text/plain"}, 403),
                ("/api/runs", {"script": "x" * 1025}, {}, 413),
                ("/api/runs", {**SPEC, "script": "pass"}, {}, 400),
                ("/api/runs/1.zip", None, {}, 404),
            ]:
                with self.assertRaises(HTTPError) as err:
                    s.request(path, spec, **headers)
                self.assertEqual(err.exception.code, status)
            self.assertEqual(json.loads(s.request())["runs"], [])

    def test_restart_and_exports(self):
        spec = dict(SPEC, epochs=500)
        with live() as s:
            rid = s.submit(spec)
            before = s.wait(rid, lambda r: r["jobs"]["softmax"].get("epoch"))
            s.stop()
            s.start()
            after = s.wait(rid)
            self.assertEqual(after["state"], "done")
            first, retry = after["jobs"]["softmax"]["attempts"]
            self.assertEqual(first["outcome"], "restart")
            self.assertGreaterEqual(retry["resume"], before["jobs"]["softmax"]["epoch"])
            ref = s.wait(s.submit(spec))
            for k, j in after["jobs"].items():
                self.assertEqual(j["artifact"], ref["jobs"][k]["artifact"])
            self.assertEqual(after, check_zip(s.request(f"/api/runs/{rid}.zip")))
            rows = list(csv.DictReader(io.StringIO(s.request("/metrics.csv").decode())))
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(float(row["accuracy"]), after["metrics"][row["model"]]["accuracy"])
                self.assertEqual(row["retries"], str(int(row["id"] == str(rid))))
