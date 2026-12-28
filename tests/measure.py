"""One matched replay, a queue burst and a controlled kill. No synthetic timings."""
import argparse
import json
from pathlib import Path
import time

from tests.live import live
from tests.test_api import check_zip

SPEC = dict(seed=42, epochs=400, penalty=.01, cpu=5)


def summary(run):
    assert run["state"] == "done"
    attempts = [a for j in run["jobs"].values() for a in j["attempts"]]
    return {
        "wall_ms": round(1000 * (run["end"] - run["created"]), 2),
        "sum_queue_ms": round(1000 * sum(a["queue"] for a in attempts), 2),
        "split_wait_ms": round(1000 * run["jobs"]["split"]["attempts"][0]["queue"], 2),
    }


def measure(export):
    with live(slots=1) as server:
        clean = server.wait(server.submit(SPEC))
        burst = [server.submit(SPEC) for _ in range(3)]
        queued = [server.wait(i) for i in burst]
        rid = server.submit(SPEC)
        server.wait(rid, lambda r: r["jobs"]["softmax"].get("epoch", 0) >= 150)
        kill = time.time()
        server.stop()
        server.start()
        resumed = server.wait(rid)
        a, b = resumed["jobs"]["softmax"]["attempts"]
        assert a["outcome"] == "restart" and b["resume"] >= 150
        artifacts = {k: j["artifact"] for k, j in clean["jobs"].items()}
        for r in [*queued, resumed]:
            assert r["metrics"] == clean["metrics"]
            assert r["fingerprint"] == clean["fingerprint"]
            assert all(r["jobs"][k]["artifact"] == sha for k, sha in artifacts.items())
        body = server.request(f"/api/runs/{rid}.zip")
        assert check_zip(body) == resumed
        if export:
            export.write_bytes(body)
        return {
            "spec": SPEC, "slots": 1, "engine": clean["engine"],
            "fingerprint": clean["fingerprint"], "data": clean["data"],
            "artifacts": artifacts, "metrics": clean["metrics"],
            "clean": summary(clean), "burst": list(map(summary, queued)),
            "recovered": {**summary(resumed), "resumed_epoch": b["resume"],
                          "kill_to_dispatch_ms": round(1000 * (b["start"] - kill), 2),
                          "kill_to_done_ms": round(1000 * (resumed["end"] - kill), 2)},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    print(json.dumps(measure(parser.parse_args().export), indent=2))
