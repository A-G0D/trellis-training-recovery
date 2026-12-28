import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from scheduler import Scheduler, GRAPH, ACTIVE, DATA, digest, validate

SPEC = dict(seed=42, epochs=200, penalty=.01, cpu=5)


class Queue(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.q = Scheduler(self.folder)
        self.addCleanup(lambda: self.q.close())

    def until(self, rid, condition=lambda r: r["state"] not in ACTIVE):
        end = time.monotonic() + 12
        while time.monotonic() < end:
            self.q.tick()
            self.assertLessEqual(len(self.q.children), self.q.slots)
            r = self.q.get(rid)
            if condition(r):
                return r
            time.sleep(.005)
        self.fail("Timeout")

    def test_validation(self):
        for k, v in [("seed", True), ("epochs", 0), ("epochs", 50.1), ("penalty", float("nan")),
                     ("penalty", 1.01), ("seed", 65536), ("cpu", 11), ("cpu", 0), ("path", "/")]:
            with self.assertRaises(ValueError):
                validate({**SPEC, k: v})
        for bad in [None, [], {}, {"command": "noop"}]:
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(RuntimeError):
            Scheduler(self.folder)

    def test_serial_dag_and_deduplication(self):
        self.q.slots = 1
        a, b = [self.q.submit(SPEC) for _ in range(2)]
        second = self.until(b)
        self.assertEqual(second["state"], "done")
        first = self.q.get(a)
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertGreater(second["jobs"]["split"]["attempts"][0]["queue"], .01)
        for k, deps in GRAPH.items():
            job = first["jobs"][k]
            self.assertEqual(job["artifact"], second["jobs"][k]["artifact"])
            self.assertEqual(digest(self.q.blob(job["artifact"])), job["artifact"])
            for dep in deps:
                self.assertLessEqual(first["jobs"][dep]["attempts"][0]["end"],
                                     job["attempts"][0]["start"])
        self.assertEqual(self.q.db.execute("SELECT count(*) FROM blobs").fetchone()[0], 5)
        self.assertFalse(self.q.cancel(a))

    def test_kill_and_resume(self):
        rid = self.q.submit(SPEC)
        self.until(rid, lambda r: r["jobs"]["softmax"].get("epoch", 0) >= 50)
        self.q.children[rid, "softmax"].proc.kill()
        r = self.until(rid)
        self.assertEqual(r["state"], "done")
        a, b = r["jobs"]["softmax"]["attempts"]
        self.assertEqual(a["outcome"], "worker exit")
        self.assertGreaterEqual(b["resume"], 50)
        control = self.until(self.q.submit(SPEC))
        self.assertEqual([r["jobs"][s]["artifact"] for s in GRAPH],
                         [control["jobs"][s]["artifact"] for s in GRAPH])

    def test_repeat_exit_blocks_descendants(self):
        rid = self.q.submit(SPEC)
        for _ in range(2):
            self.q.tick()
            p = self.q.children[rid, "split"].proc
            p.kill()
            p.wait()
        r = self.until(rid)
        self.assertEqual(r["state"], "failed")
        self.assertEqual([r["jobs"][k]["state"] for k in GRAPH], ["failed"] + ["blocked"] * 3)

    def test_data_corruption(self):
        with self.q.db:
            self.q.db.execute("UPDATE blobs SET data=? WHERE hash=?", (b"x", DATA))
        with self.assertRaises(ValueError):
            self.q.blob(DATA)
        r = self.until(self.q.submit(SPEC))
        self.assertEqual(r["jobs"]["split"]["error"], "Artifact failed integrity check")
        self.assertEqual(r["jobs"]["score"]["state"], "blocked")

    def test_checkpoint_corruption(self):
        rid = self.q.submit(SPEC)
        r = self.until(rid, lambda r: r["jobs"]["softmax"].get("epoch"))
        r["jobs"]["softmax"]["checkpoint"]["weights"][0][0] = 999
        with self.q.db:
            self.q.save(r)
        self.q.close()
        self.q = Scheduler(self.folder)
        self.assertEqual(self.until(rid)["jobs"]["softmax"]["error"], "Checkpoint failed integrity check")

    def test_cpu_timeout(self):
        r = self.until(self.q.submit(dict(SPEC, cpu=1, epochs=4000)))
        self.assertEqual(r["jobs"]["softmax"]["error"], "Time budget exceeded")
        self.assertEqual(r["jobs"]["score"]["state"], "blocked")
        self.assertNotIn("metrics", r)

    def test_parallel_cancel_and_reopen(self):
        with ThreadPoolExecutor(4) as pool:
            ids = list(pool.map(self.q.submit, [SPEC] * 8))
        self.assertEqual(len(set(ids)), 8)
        self.q.tick()
        procs = [c.proc for c in self.q.children.values()]
        self.assertEqual(len(procs), 2)
        for i in ids:
            self.assertTrue(self.q.cancel(i))
            self.assertFalse(self.q.cancel(i))
        self.assertTrue(all(p.poll() is not None for p in procs))
        self.q.close()
        self.q = Scheduler(self.folder)
        self.q.tick()
        self.assertTrue(all(r["state"] == "cancelled" for r in self.q.snapshot()["runs"]))
