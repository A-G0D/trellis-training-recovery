"""Deterministic Wine classification stages. Only the scheduler supplies inputs."""

import ctypes
import json
import math
import os
import random
import resource
import signal
import sys

CLASSES = range(3)


def split(raw, seed):
    rows = []
    for index, line in enumerate(raw.splitlines()):
        label, *x = line.split(",")
        rows.append([index, int(label) - 1, list(map(float, x))])
    rng = random.Random(seed)
    train, test = [], []
    for c in CLASSES:
        group = [r for r in rows if r[1] == c]
        rng.shuffle(group)
        n = round(len(group) / 4)
        test.extend(group[:n])
        train.extend(group[n:])
    return {"train": train, "test": test}


def moments(xs):
    mean = [sum(v) / len(xs) for v in zip(*xs)]
    var = [sum((x - m) ** 2 for x in v) / len(xs) for v, m in zip(zip(*xs), mean)]
    return mean, var


def gaussian(train):
    # As in GaussianNB, a small global fraction keeps constant features finite.
    eps = max(1e-15, 1e-9 * max(moments([x for _, _, x in train])[1]))
    groups = []
    for c in CLASSES:
        xs = [x for _, y, x in train if y == c]
        mu, var = moments(xs)
        groups.append([len(xs) / len(train), mu, [v + eps for v in var]])
    return {"groups": groups}


def normalize(x, mu, scale):
    return [1.0] + [(v - m) / s for v, m, s in zip(x, mu, scale)]


def probabilities(logits):
    peak = max(logits)
    terms = [math.exp(v - peak) for v in logits]
    total = sum(terms)
    return [v / total for v in terms]


def linear(x, weights):
    return probabilities([sum(a * b for a, b in zip(x, w)) for w in weights])


def softmax(train, epochs, penalty, checkpoint=None, save=None):
    mu, var = moments([x for _, _, x in train])
    scale = [math.sqrt(v) or 1.0 for v in var]
    samples = [(normalize(x, mu, scale), y) for _, y, x in train]
    weights = [[0.0] * (len(mu) + 1) for _ in CLASSES]
    start = 0
    if checkpoint:
        start = checkpoint["epoch"]
        weights = [row.copy() for row in checkpoint["weights"]]
    for epoch in range(start + 1, epochs + 1):
        grad = [[0.0] * len(w) for w in weights]
        for x, y in samples:
            for c, p in enumerate(linear(x, weights)):
                diff = p - (c == y)
                g = grad[c]
                for j, v in enumerate(x):
                    g[j] += diff * v
        for w, g in zip(weights, grad):
            for j in range(len(w)):
                w[j] -= 0.2 * (g[j] / len(samples) + (penalty * w[j] if j else 0))
        if save and epoch % 50 == 0 and epoch < epochs:
            save({"epoch": epoch, "weights": weights})
    return {"mu": mu, "scale": scale, "weights": weights}


def predict(model, x):
    if "groups" in model:
        logits = []
        for prior, mu, var in model["groups"]:
            deviance = sum(math.log(v) + (a - m) ** 2 / v for a, m, v in zip(x, mu, var))
            logits.append(math.log(prior) - 0.5 * deviance)
        return probabilities(logits)
    return linear(normalize(x, model["mu"], model["scale"]), model["weights"])


def evaluate(model, test):
    matrix = [[0] * 3 for _ in CLASSES]
    losses, predictions = [], []
    for index, y, x in test:
        p = predict(model, x)
        c = max(CLASSES, key=p.__getitem__)
        matrix[y][c] += 1
        losses.append(-math.log(max(1e-15, p[y])))
        predictions.append([index, y, c, p])
    f1 = []
    for c in CLASSES:
        denom = sum(matrix[c]) + sum(row[c] for row in matrix)
        f1.append(2 * matrix[c][c] / denom if denom else 0)
    return {
        "accuracy": sum(matrix[c][c] for c in CLASSES) / len(test),
        "macro_f1": sum(f1) / 3,
        "log_loss": sum(losses) / len(test),
        "confusion": matrix,
        "predictions": predictions,
    }


def emit(key, value):
    print(json.dumps({key: value}, allow_nan=False), flush=True)


def main():
    # If the parent died before prctl, the parent PID check closes the race.
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(sys.argv[1]):
        return 1
    cpu = int(sys.argv[2])
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    resource.setrlimit(resource.RLIMIT_AS, (128 << 20, 128 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    req = json.load(sys.stdin)
    spec = req["spec"]
    match req["stage"]:
        case "split":
            out = split(req["raw"], spec["seed"])
        case "gaussian":
            out = gaussian(req["train"])
        case "softmax":
            out = softmax(req["train"], spec["epochs"], spec["penalty"],
                          req["checkpoint"], lambda state: emit("checkpoint", state))
        case "score":
            out = {k: evaluate(m, req["test"]) for k, m in req["models"].items()}
        case _:
            raise ValueError("unknown stage")
    emit("result", out)


if __name__ == "__main__":
    sys.exit(main())
