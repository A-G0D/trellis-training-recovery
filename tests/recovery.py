"""Linux-only crash experiment. Run in its own interpreter as a child subreaper.

Only the test subclass pauses. Production workers, transactions, scheduler
logic and the restart server are unmodified. All test PIDs belong to this
process tree. There is no fault switch in the app or worker.
"""
from contextlib import closing
import ctypes
import json
import os
from pathlib import Path
import select
import signal
import sqlite3
import tempfile
import time

from scheduler import DATA, GRAPH, Scheduler, digest, encode
from tests.live import Server
from tests.test_api import check_zip
from tests.measure import SPEC


def run_pair(folder, stage, boundary, fd):
    class Probe(Scheduler):
        committed = False

        def pause(self, r):
            other = self.children[2, "softmax"].proc
            assert other.poll() is None
            job = r["jobs"][stage]
            key = job["artifact"]
            assert self.blob(key)
            assert self.db.execute(
                "SELECT state FROM outcomes WHERE run_id=1 AND stage=?", (stage,)
            ).fetchone() == ("done",)
            assert self.db.in_transaction == (boundary == "before")
            signal.alarm(10)  # Bound the pause even if the test driver exits.
            os.write(fd, encode([other.pid, key]))
            signal.pause()

        def save(self, r):
            super().save(r)
            if r["id"] == 1 and r["jobs"][stage]["state"] == "done":
                if boundary == "before":
                    self.pause(r)
                self.committed = True

        def tick(self):
            super().tick()
            if self.committed:
                self.pause(self.get(1))

    q = Probe(folder)
    if not q.runs():
        q.submit(SPEC)
        q.submit(dict(SPEC, epochs=1200, seed=7))
    while True:
        q.tick()
        time.sleep(.01)


def kill_scheduler(folder, stage, boundary):
    reader, writer = os.pipe()
    child = os.fork()
    if not child:
        os.close(reader)
        try:
            run_pair(folder, stage, boundary, writer)
        except BaseException:
            import traceback
            traceback.print_exc()
        os._exit(1)
    os.close(writer)
    try:
        assert select.select([reader], [], [], 10)[0], "missed finalization barrier"
        worker, key = json.loads(os.read(reader, 512))
        assert key and worker > 0
        kill = time.time()
    finally:
        os.close(reader)
        os.kill(child, signal.SIGKILL)
        _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == -signal.SIGKILL

    # Subreaper adoption lets us prove the live sibling exited by SIGKILL
    # without trusting a process list, PID reuse or the application's state.
    deadline = time.monotonic() + 2
    while True:
        pid, status = os.waitpid(worker, os.WNOHANG)
        if pid:
            break
        assert time.monotonic() < deadline, "orphan worker"
        time.sleep(.001)
    assert os.waitstatus_to_exitcode(status) == -signal.SIGKILL
    try:
        os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        pass
    else:
        raise AssertionError("unexpected surviving child")
    reaped = time.time()

    # Independent connection, before any scheduler recovery can alter the DB.
    with closing(sqlite3.connect(Path(folder) / "ledger.sqlite")) as db:
        run = json.loads(db.execute("SELECT body FROM runs WHERE id=1").fetchone()[0])
        published = boundary == "after"
        assert (run["jobs"][stage]["state"] == "done") == published
        assert bool(db.execute("SELECT 1 FROM blobs WHERE hash=?", (key,)).fetchone()) == published
        assert bool(db.execute("SELECT 1 FROM outcomes WHERE run_id=1 AND stage=?",
                               (stage,)).fetchone()) == published
        assert ("metrics" in run) == (published and stage == "score")
    return kill, round((reaped - kill) * 1000, 2), key


def audit(folder):
    with closing(sqlite3.connect(Path(folder) / "ledger.sqlite")) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        runs = [json.loads(b) for b, in db.execute("SELECT body FROM runs ORDER BY id")]
        assert len(runs) == 2
        expected = {}
        used = {DATA}
        for r in runs:
            assert r["state"] in {"done", "failed", "cancelled"}
            assert set(r["jobs"]) == set(GRAPH)
            for name, record in [*r["jobs"].items(), ("@run", r)]:
                expected[r["id"], name] = (record["state"], digest(encode(record)))
            for job in r["jobs"].values():
                assert job["state"] in {"done", "failed", "cancelled", "blocked"}
                assert len(job["attempts"]) <= 2
                successes = sum(a["outcome"] == "done" for a in job["attempts"])
                assert successes == int(job["state"] == "done") == int("artifact" in job)
                if successes:
                    used.add(job["artifact"])
        rows = db.execute("SELECT run_id,stage,state,checksum FROM outcomes").fetchall()
        assert len(rows) == len(expected) == 10
        assert {(i, k): (s, h) for i, k, s, h in rows} == expected
        blobs = dict(db.execute("SELECT hash,data FROM blobs"))
        assert set(blobs) == used and all(digest(v) == k for k, v in blobs.items())
        return runs


def scenario(stage=None, boundary=None, action=None):
    with tempfile.TemporaryDirectory() as folder:
        evidence = {}
        if stage:
            evidence["worker_exit_ms"] = []
            for _ in range(2 if action == "exhaust" else 1):
                kill, elapsed, key = kill_scheduler(folder, stage, boundary)
                evidence["worker_exit_ms"].append(elapsed)

        server = Server(folder, 2)
        server.start()
        try:
            if not stage:
                server.submit(SPEC)
                server.submit(dict(SPEC, epochs=1200, seed=7))
            if action == "cancel":
                server.wait(2, lambda r: len(r["jobs"]["softmax"]["attempts"]) == 2)
                result = json.loads(server.request("/api/runs/2/cancel", {}))
                assert result == {"cancelled": True}
            a, b = server.wait(1), server.wait(2)
            for r in (a, b):
                if r["state"] == "done":
                    assert check_zip(server.request(f'/api/runs/{r["id"]}.zip')) == r
        finally:
            server.stop()
        # No terminal result or attempt may be rewritten on another restart.
        persisted = audit(folder)
        reopened = Scheduler(folder)
        try:
            reopened.tick()
            assert not reopened.children
            assert reopened.snapshot()["runs"] == [b, a]
            assert not reopened.cancel(1) and not reopened.cancel(2)
        finally:
            reopened.close()
        assert audit(folder) == persisted
        if stage:
            target = a["jobs"][stage]
            assert len(target["attempts"]) == (1 if boundary == "after" else 2)
            other = b["jobs"]["softmax"]["attempts"]
            assert len(other) == 2 and other[0]["outcome"] == "restart"
            if action == "exhaust":
                assert target["error"] == "Retry limit" and "artifact" not in target
                assert a["jobs"]["score"]["state"] == "blocked"
                assert [a["state"], b["state"]] == ["failed", "failed"]
                assert "metrics" not in a and "metrics" not in b
            else:
                assert target["artifact"] == key
                assert b["state"] == ("cancelled" if action == "cancel" else "done")
                assert other[1]["resume"] > 0
                evidence["sibling_resume_epoch"] = other[1]["resume"]
                evidence["kill_to_sibling_dispatch_ms"] = round((other[1]["start"] - kill)*1000, 2)
            evidence["kill_to_both_terminal_ms"] = round((max(a["end"], b["end"]) - kill)*1000, 2)
        evidence["pair_wall_ms"] = round((max(a["end"], b["end"]) - a["created"])*1000, 2)
        evidence["states"] = [a["state"], b["state"]]
        return [a, b], evidence


def measure():
    # PR_SET_CHILD_SUBREAPER. This module runs alone, with no unrelated children.
    assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0
    clean, base = scenario()
    assert base["states"] == ["done", "done"]
    report = {"clean": base, "artifacts": [
        {k: j["artifact"] for k, j in r["jobs"].items()} for r in clean]}
    for stage, boundary, action in [
        ("softmax", "before", "recover"), ("score", "after", "recover"),
        ("score", "before", "cancel"), ("softmax", "before", "exhaust")
    ]:
        runs, evidence = scenario(stage, boundary, action)
        for r, ref in zip(runs, clean):
            assert r["fingerprint"] == ref["fingerprint"]
            if r["state"] == "done":
                assert r["metrics"] == ref["metrics"]
            for k, j in r["jobs"].items():
                if "artifact" in j:
                    assert j["artifact"] == ref["jobs"][k]["artifact"]
        if action != "exhaust":
            assert runs[0]["state"] == "done"
        report[f"{boundary}_{stage}_{action}"] = evidence
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    print(json.dumps(measure(), indent=2))
