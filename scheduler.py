"""Single-writer experiment ledger and bounded Linux subprocess supervisor."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "worker.py"
DATA = "6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659"
GRAPH = {"split": [], "gaussian": ["split"], "softmax": ["split"],
         "score": ["split", "gaussian", "softmax"]}
ACTIVE = {"queued", "running"}
TERMINAL = {"done", "failed", "cancelled", "blocked"}
MAX_ATTEMPTS = 2
MAX_RUNS = 256


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def validate(spec):
    bounds = {"epochs": (50, 4000), "seed": (0, 65535), "cpu": (1, 10)}
    if type(spec) is not dict or set(spec) != {*bounds, "penalty"}:
        raise ValueError("Expected seed, epochs, penalty and cpu")
    for key, (lo, hi) in bounds.items():
        if type(spec[key]) is not int or not lo <= spec[key] <= hi:
            raise ValueError(f"{key} must be an integer in [{lo}, {hi}]")
    p = spec["penalty"]
    if type(p) not in (int, float) or not 0 <= p <= 1 or not math.isfinite(p):
        raise ValueError("penalty must be between 0 and 1")
    return {**spec, "penalty": float(p) or 0.0}


class Child:
    def __init__(self, payload, cpu):
        # No caller-controlled argv, file locations, inherited environment or shell.
        with tempfile.TemporaryFile() as source:
            source.write(encode(payload))
            source.seek(0)
            self.start = time.monotonic()
            self.proc = subprocess.Popen(
                [sys.executable, "-I", "-S", str(SOURCE), str(os.getpid()), str(cpu)],
                stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd="/", env={}, start_new_session=True)
        os.set_blocking(self.proc.stdout.fileno(), False)
        self.buffer = b""
        self.result = None

    def read(self, job):
        chunk = os.read(self.proc.stdout.fileno(), 65536)
        while chunk:
            self.buffer += chunk
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                event = json.loads(line)
                if "checkpoint" in event:
                    job["checkpoint"] = event["checkpoint"]
                    job["epoch"] = job["checkpoint"]["epoch"]
                    job["checkpoint_hash"] = digest(encode(job["checkpoint"]))
                else:
                    self.result = event["result"]
            try:
                chunk = os.read(self.proc.stdout.fileno(), 65536)
            except BlockingIOError:
                break

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.proc.stdout.close()


class Scheduler:
    """Public methods serialize on a lock. Each state change commits with its blobs."""

    def __init__(self, directory, slots=2):
        if type(slots) is not int or not 1 <= slots <= 2:
            raise ValueError("Choose one or two worker slots")
        directory = Path(directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.owner = (directory / "owner.lock").open("a")
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.owner.close()
            raise RuntimeError("State directory already in use") from None
        self.slots = slots
        self.lock = threading.RLock()
        self.children = {}
        self.engine = {"worker": digest(SOURCE.read_bytes()), "python": sys.version.split()[0]}
        self.db = sqlite3.connect(directory / "ledger.sqlite", check_same_thread=False)
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, body BLOB);
        CREATE TABLE IF NOT EXISTS blobs(hash TEXT PRIMARY KEY, data BLOB);
        CREATE TABLE IF NOT EXISTS outcomes(
            run_id INTEGER NOT NULL, stage TEXT NOT NULL, state TEXT NOT NULL,
            checksum TEXT NOT NULL, PRIMARY KEY(run_id, stage)
        );
        """)
        try:
            with self.db:
                if self.put((ROOT / "data/wine.data").read_bytes()) != DATA:
                    raise RuntimeError("Wine data digest mismatch")
                for r in self.runs():
                    # Backfill older ledgers and check previously committed decisions.
                    self._record_outcomes(r)
                    if r["state"] not in ACTIVE:
                        continue
                    for j in r["jobs"].values():
                        if j["state"] == "running":
                            self.interrupt(j, "restart")
                    self.settle(r)
                    self.save(r)
        except Exception:
            self.close()
            raise

    def put(self, data):
        key = digest(data)
        self.db.execute("INSERT OR IGNORE INTO blobs VALUES (?,?)", (key, data))
        self.blob(key)
        return key

    def blob(self, key):
        with self.lock:
            row = self.db.execute("SELECT data FROM blobs WHERE hash=?", (key,)).fetchone()
            if not row:
                raise KeyError(key)
            if digest(row[0]) != key:
                raise ValueError("Artifact failed integrity check")
            return row[0]

    def runs(self, active=False):
        sql = "SELECT body FROM runs"
        if active:
            sql += " WHERE json_extract(CAST(body AS TEXT),'$.state') IN ('running','queued')"
        return [json.loads(b) for b, in self.db.execute(sql + " ORDER BY id")]

    def _record_outcomes(self, run):
        # An identical replay is harmless. A changed or reopened terminal result
        # must roll back the whole transaction, including any new artifact.
        rid = run["id"]
        if run["jobs"].keys() != GRAPH.keys():
            raise RuntimeError("Incomplete stage set")
        existing = {k: (s, h) for k, s, h in self.db.execute(
            "SELECT stage, state, checksum FROM outcomes WHERE run_id=?", (rid,))}
        for name, record in [*run["jobs"].items(), ("@run", run)]:
            if name in existing:
                if existing[name] != (record["state"], digest(encode(record))):
                    raise RuntimeError("Attempted to change a terminal outcome")
            elif record["state"] in TERMINAL:
                self.db.execute("INSERT INTO outcomes VALUES (?,?,?,?)",
                                (rid, name, record["state"], digest(encode(record))))

    def save(self, run):
        self._record_outcomes(run)
        self.db.execute("UPDATE runs SET body=? WHERE id=?", (encode(run), run["id"]))

    def submit(self, spec):
        spec = validate(spec)
        with self.lock, self.db:
            if self.db.execute("SELECT count(*) FROM runs").fetchone()[0] >= MAX_RUNS:
                raise ValueError("Ledger full. Start another state directory.")
            rid = self.db.execute("INSERT INTO runs DEFAULT VALUES").lastrowid
            now = time.time()
            identity = {"data": DATA, "engine": self.engine, "spec": spec}
            r = dict(identity, id=rid, fingerprint=digest(encode(identity)),
                     created=now, state="queued", jobs={})
            for stage, deps in GRAPH.items():
                r["jobs"][stage] = {"state": "waiting" if deps else "queued",
                                    "needs": deps, "ready": None if deps else now,
                                    "attempts": []}
            self.save(r)
            return rid

    @staticmethod
    def finish(j, outcome):
        a = j["attempts"][-1]
        a["end"] = time.time()
        a["outcome"] = outcome
        a["elapsed"] = max(0, a["end"] - a["start"])

    def interrupt(self, j, reason):
        self.finish(j, reason)
        if len(j["attempts"]) < MAX_ATTEMPTS:
            j.update(state="queued", ready=time.time())
        else:
            j.update(state="failed", error="Retry limit")

    @staticmethod
    def settle(r):
        jobs = r["jobs"]
        for j in jobs.values():
            if j["state"] != "waiting":
                continue
            parents = [jobs[k]["state"] for k in j["needs"]]
            if any(p in ("failed", "blocked", "cancelled") for p in parents):
                j["state"] = "blocked"
            elif all(p == "done" for p in parents):
                j.update(state="queued", ready=time.time())
        states = {j["state"] for j in jobs.values()}
        if not states & ACTIVE:
            r.update(state="done" if states == {"done"} else "failed", end=time.time())

    def payload(self, r, stage):
        def artifact(k):
            return json.loads(self.blob(r["jobs"][k]["artifact"]))
        if self.engine != r["engine"] or digest(SOURCE.read_bytes()) != self.engine["worker"]:
            raise ValueError("Training engine changed")
        req = {"stage": stage, "spec": r["spec"]}
        if stage == "split":
            req["raw"] = self.blob(r["data"]).decode()
        elif stage == "score":
            req.update(test=artifact("split")["test"],
                       models={k: artifact(k) for k in ("gaussian", "softmax")})
        else:
            job = r["jobs"][stage]
            checkpoint = job.get("checkpoint")
            if job.get("epoch") and digest(encode(checkpoint)) != job.get("checkpoint_hash"):
                raise ValueError("Checkpoint failed integrity check")
            req.update(train=artifact("split")["train"], checkpoint=checkpoint)
        return req

    @staticmethod
    def reserve(r, stage):
        j = r["jobs"][stage]
        if j["state"] != "queued" or len(j["attempts"]) >= MAX_ATTEMPTS:
            raise RuntimeError("Invalid attempt reservation")
        now = time.time()
        j["attempts"].append(dict(start=now, queue=max(0, now - j["ready"]),
                                  resume=j.get("epoch", 0)))
        r["state"] = j["state"] = "running"

    def launch(self, r, stage):
        j = r["jobs"][stage]
        try:
            self.children[r["id"], stage] = Child(self.payload(r, stage), r["spec"]["cpu"])
        except (OSError, ValueError, KeyError) as exc:
            self.finish(j, "input")
            j.update(state="failed", error=str(exc) if isinstance(exc, ValueError)
                     else "Worker or artifact unavailable")
            self.settle(r)
            with self.db:
                self.save(r)

    def poll(self, r, stage):
        key = (r["id"], stage)
        child = self.children[key]
        j = r["jobs"][stage]
        prev = j.get("epoch")
        budget = time.monotonic() - child.start > 2 * r["spec"]["cpu"] + 1
        code = child.proc.poll()
        try:
            child.read(j)
        except BlockingIOError:
            pass
        if code is None and not budget:
            return j.get("epoch") != prev
        self.children.pop(key).close()
        if budget or code == -signal.SIGXCPU:
            self.finish(j, "budget")
            j.update(state="failed", error="Time budget exceeded")
        elif code or child.result is None:
            self.interrupt(j, "worker exit")
        else:
            try:
                j["artifact"] = self.put(encode(child.result))
            except ValueError:
                self.finish(j, "integrity")
                j.update(state="failed", error="Artifact failed integrity check")
            else:
                self.finish(j, "done")
                j["state"] = "done"
                if stage == "softmax":
                    j.pop("checkpoint", None)
                    j.pop("checkpoint_hash", None)
                    j["epoch"] = r["spec"]["epochs"]
                elif stage == "score":
                    r["metrics"] = {k: {m: s[m] for m in ("accuracy", "macro_f1", "log_loss")}
                                    for k, s in child.result.items()}
        self.settle(r)
        return True

    def tick(self):
        with self.lock:
            active = {r["id"]: r for r in self.runs(active=True)}
            with self.db:
                changed = set()
                for rid, stage in list(self.children):
                    if self.poll(active[rid], stage):
                        changed.add(rid)
                for rid in changed:
                    self.save(active[rid])

            ready = sorted((j["ready"], rid, stage) for rid, r in active.items()
                           for stage, j in r["jobs"].items() if j["state"] == "queued")
            for _, rid, stage in ready[:self.slots - len(self.children)]:
                # Persist before spawning. A crash in the gap consumes an attempt
                # conservatively and cannot create an uncounted training process.
                with self.db:
                    self.reserve(active[rid], stage)
                    self.save(active[rid])
                self.launch(active[rid], stage)

    def cancel(self, rid):
        with self.lock:
            r = self.get(rid)
            if r["state"] not in ACTIVE:
                return False
            stopping = []
            for k, j in r["jobs"].items():
                if j["state"] == "running":
                    stopping.append((rid, k))
                    self.finish(j, "cancelled")
                if j["state"] in ACTIVE | {"waiting"}:
                    j["state"] = "cancelled"
            r.update(state="cancelled", end=time.time())
            # No concurrent poll can finalize while we hold the lock. Persist
            # first so a crash during cleanup will never resurrect the run.
            with self.db:
                self.save(r)
            for key in stopping:
                self.children.pop(key).close()
            return True

    def get(self, rid):
        with self.lock:
            row = self.db.execute("SELECT body FROM runs WHERE id=?", (rid,)).fetchone()
            if not row:
                raise KeyError(rid)
            return json.loads(row[0])

    def snapshot(self):
        with self.lock:
            runs = self.runs()
            for r in runs:
                for j in r["jobs"].values():
                    j.pop("checkpoint", None)
            return dict(slots=self.slots, busy=len(self.children), runs=runs[::-1], now=time.time())

    def close(self):
        with self.lock:
            for child in self.children.values():
                child.close()
            self.children.clear()
            self.db.close()
            self.owner.close()
