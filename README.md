# Trellis

Trellis is a local experiment scheduler for one reproducibility question. If
training stops partway through a Wine classification experiment, will the
recovered model and held-out predictions match a clean run byte for byte?

## Start

Use Linux, CPython 3.12 and SQLite with JSON functions. The service uses the
standard library and the included numeric data. It needs no package install,
network connection, account or credentials.

```sh
python3 app.py --slots 2 --state .state
```

Open http://127.0.0.1:8020 in the same environment and select **New run**.
Accept the defaults, inspect the held-out comparison and open **Run ZIP**.
Use **Rerun** to keep the split seed and change the penalty. A long run with
4000 epochs is useful for trying **Cancel run**. Restart with the same state
directory to recover interrupted stages. Use a new directory to start fresh.

This is a trusted single-user loopback application. Keep it off public
interfaces and shared hosts. It has no authentication or hostile-client
isolation. The only submitted parameters are numbers. No scripts, URLs,
paths, imports, model files or data uploads are accepted. Training children
receive fixed code, an empty environment, isolated Python startup and the
necessary JSON input. No shell, network service or user session is used for
training. The state directory and installed source must be trusted.

## What runs

1. **Split** verifies the SHA-256 of [UCI Wine](data/README.md). A seeded
   Python shuffle within each cultivar reserves the nearest integer to a
   quarter of each class, yielding 15, 18 and 12 test samples. The remaining
   133 rows go to both training workers. There is no preprocessing on test data.
2. **Gaussian NB** fits class priors, class means and population variances.
   A variance floor of 10⁻⁹ times the largest global training variance
   stabilizes the class estimates.
3. **Softmax** standardizes from training statistics, initializes to zero and
   minimizes mean cross-entropy plus half the L2 penalty times the squared
   weight norm. Each full-batch gradient step uses a fixed learning rate of
   0.2. Intercepts are exempt. Steps 2 and 3 are independent.
4. **Evaluate** reads both model artifacts and the test partition. It records
   accuracy, unweighted mean class F1, natural-log loss with a 10⁻¹⁵ probability
   floor, confusion matrices (true rows, predicted columns) and individual
   predictions. Prediction tuples contain zero-based source row, true class,
   predicted class and the probability vector. Class indices 0–2 map to
   cultivar labels 1–3. Compare both models on the same split. Repeatedly
   choosing settings from these scores makes the holdout a validation set.

## Original single-slot measurement

[Recorded run](measurements.json) on Linux, CPython 3.12.14 with one worker,
seed 42, 400 epochs, L2 0.01 and a 5 CPU-second cap per attempt.

| Classifier | Correct | Accuracy | Macro F1 | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Gaussian NB | 44/45 | 97.78% | 0.9771 | 0.03541 |
| Softmax | 44/45 | 97.78% | 0.9771 | 0.06282 |

Both predicted class 3 for one class 2 sample. Gaussian NB missed zero-based
source row 70 and softmax missed row 68. The Gaussian baseline assigned
better average log probability to the true labels. One small split cannot establish an
overall winner.

| Scenario | Wall time (ms) | Initial wait (ms) | Sum of waits (ms) |
| --- | ---: | ---: | ---: |
| Clean | 501.29 | 26.61 | 71.42 |
| Burst 1 | 1301.76 | 29.56 | 942.79 |
| Burst 2 | 1334.18 | 51.15 | 1370.16 |
| Burst 3 | 1368.10 | 84.44 | 1719.40 |
| Killed and restarted | 589.70 | 30.15 | 66.02 |

The harness sent SIGKILL to its own scheduler after observing epoch 150 and
immediately relaunched it. Dispatch resumed at epoch 150 after 62.43 ms and
the run finished 325.92 ms after the kill request. All five runs had matching
SHA-256 digests for both models, split and score. These are single observations
including interpreter and scheduler overhead. Timing varies by host and load.

Wall time spans submission to the terminal transition, including downtime.
An attempt's queue wait starts when dependencies have cleared or recovery
requeues the job. Initial wait measures only the split stage. The UI sums
waits for launched attempts, so concurrent waiting can exceed wall time.
Interrupted attempt elapsed time includes downtime until detection. Reported
durations use system timestamps and assume a stable system clock. The live
wall watchdog uses a monotonic clock.

## Concurrent recovery at the commit boundary

A stage and the enclosing run each get one terminal decision. The ledger
keys it by run ID and stage (or `@run`) and stores the state and SHA-256
of the terminal record. The same SQLite transaction stores the artifact,
updates the run and records the decision. Repeating an identical decision
is harmless. An attempt to change it aborts the transaction. Opening an
older ledger backfills these decisions for existing terminal records.

This is exactly-once **durable outcome** per accepted run and stage. A worker
can repeat computation after a crash and submitting the same parameters
twice still creates two runs. Attempt reservations commit before process
creation. A crash between reservation and launch consumes one attempt,
even if the worker never starts. Cancellation commits before cleanup while
the scheduler lock excludes finalization. The API acknowledges cancellation
after stopping the children. A request interrupted before its commit can
be retried by run ID.

[Two-slot observations](recovery.json) use the same default run as above
alongside seed 7 with 1200 epochs, L2 0.01 and the same 5-second CPU cap.
The clean pair finished in 1415.11 ms. Each row is a separate trial.

| SIGKILL point | Other training job | Dispatch after kill | Both terminal after kill | Pair wall time |
| --- | --- | ---: | ---: | ---: |
| Before model commit | Resumed at epoch 300 | 81.78 ms | 1056.97 ms | 1614.27 ms |
| After score commit | Resumed at epoch 350 | 71.25 ms | 953.41 ms | 1538.03 ms |
| Before score commit | Cancelled after restart | 73.41 ms | 107.18 ms | 689.41 ms |
| Before model commit twice | Retry limit reached | No third attempt | 64.51 ms | 721.20 ms |

The test driver pauses a real scheduler in a test subclass after the
artifact, run and terminal decision have been written inside the open
transaction, or immediately after the scoring tick commits. Another
training process is live. The driver kills the scheduler, reaps the
sibling as a Linux child subreaper and checks the ledger independently
before starting the regular server. Across five kills it observed five
sibling SIGKILL exits within 1.99–2.34 ms and no remaining children.
Dispatch measures kill request to durable retry reservation start,
including reaping, inspection and server startup. The repeated-crash
row measures from the second kill. Pair wall time spans first submission
to both terminal states, including interruptions.

Uncommitted artifacts disappeared before restart. Replaying them matched
the clean digests. The committed score retained its single attempt.
The two recovery trials each matched all eight artifacts and both metric
sets from the clean pair. Cancellation persisted on a further restart.
Two interruptions while finalizing the same model exhausted both active
training jobs, leaving both scores blocked. These tests cover process
death on one Linux host, with one observation per scenario. They do not
simulate power loss or storage device failure.

## Persistence and bounds

A file lock permits one scheduler per ledger. SQLite WAL transactions commit
stage outcomes with canonical JSON blobs. Every artifact read rechecks its
digest. A ready-time FIFO uses run ID then stage name to break ties. Failed
dependencies block descendants. Cancellation stops live children and marks
unfinished stages cancelled. Already committed artifacts survive.

The cap is 256 runs per ledger, one or two single-process slots, 128 MiB of
address space per worker and 1–10 CPU seconds **per attempt** (Linux soft
limit, hard limit one second later). The supervisor also kills attempts over
twice the CPU allowance plus one wall second. Budgets reset per retry.
Unexpected exits and scheduler restarts allow one retry per stage.
Budget failures are terminal. Linux parent-death signaling kills orphaned
workers. Softmax commits a checksummed checkpoint every 50 completed epochs
except the final one. Other stages start over. An interruption can repeat
work since the last committed checkpoint. Checkpoints preserve exact
floating-point weights. A changed worker digest or Python version blocks
continuation. Byte identity is tested on the same runtime and architecture,
and can vary with Python, architecture or system math libraries.

## API and files

Send JSON with Content-Type application/json. Requests are bounded to 1024
bytes. The server accepts the local Host and checks the Origin if supplied.
Run IDs are ledger-local. The recipe fingerprint covers data SHA-256,
worker SHA-256, Python version and normalized parameters.

| Method | Path | Result |
| --- | --- | --- |
| POST | `/api/runs` | Submit `{"seed":42,"epochs":400,"penalty":0.01,"cpu":5}` |
| GET | `/api/runs` | Occupancy, history, attempts, metrics and digests |
| POST | `/api/runs/1/cancel` | Send `{}` to cancel unfinished work |
| GET | `/api/artifacts/<sha256>` | Download a stage JSON artifact |
| GET | `/api/runs/1.zip` | Completed manifest, source data, attribution and all four stage artifacts |
| GET | `/metrics.csv` | All runs, one row per scored model or one per unscored run |

## Verification

```sh
python3 -m unittest -v
python3 -m tests.measure
python3 -m tests.recovery
python3 -m tests.reference
python3 -m tests.browser
```

The first three commands need only the Linux runtime. Run the recovery
harness in its own interpreter so it can reap its isolated process tree. Measurement launches a
temporary server, kills that process and compares actual artifacts. Add
`--export recovered.zip` to keep the recovered run. The independent numerical
check uses NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0 to check held-out
probabilities and metrics within absolute tolerance 10⁻¹² across three parameter
sets. The browser test uses Playwright 1.62.0 and system Chromium 156 with
a fresh isolated context for each viewport. These test dependencies are
optional and are not distributed.

## Attribution

Original software and documentation are available under the [MIT license](LICENSE).
OpenAI Codex generated the implementation and tests. Commit authorship uses
a non-deliverable address. [Wine data and derived partitions](data/README.md)
carry separate CC BY 4.0 terms. Retain the dataset attribution with redistributions.
