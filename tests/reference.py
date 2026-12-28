"""Optional numerical cross-checks. Run with python -m tests.reference."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from scipy.special import softmax

from tests.test_models import RAW
import worker as w


def check(seed, epochs, penalty):
    data = w.split(RAW, seed)
    train, test = data["train"], data["test"]
    raw = np.loadtxt(RAW.splitlines(), delimiter=",")
    a, b = (raw[[r[0] for r in rows]] for rows in (train, test))
    X, y = a[:, 1:], a[:, 0].astype(int) - 1
    Z, truth = b[:, 1:], b[:, 0].astype(int) - 1
    baseline = GaussianNB().fit(X, y).predict_proba(Z)

    scaler = StandardScaler().fit(X)
    inputs = scaler.transform(X)
    weights = np.zeros((13, 3))
    bias = np.zeros(3)
    for _ in range(epochs):
        residual = softmax(inputs @ weights + bias, axis=1) - np.eye(3)[y]
        weights -= .2 * (inputs.T @ residual / len(y) + penalty * weights)
        bias -= .2 * residual.mean(axis=0)
    candidate = softmax(scaler.transform(Z) @ weights + bias, axis=1)
    for m, p in [(w.gaussian(train), baseline), (w.softmax(train, epochs, penalty), candidate)]:
        s = w.evaluate(m, test)
        pred = p.argmax(axis=1)
        expected = np.column_stack(([r[0] for r in test], truth, pred))
        np.testing.assert_array_equal([r[:3] for r in s["predictions"]], expected)
        np.testing.assert_allclose([r[3] for r in s["predictions"]], p, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(s["confusion"], confusion_matrix(truth, pred))
        np.testing.assert_allclose(
            [s["accuracy"], s["macro_f1"], s["log_loss"]],
            [accuracy_score(truth, pred), f1_score(truth, pred, average="macro"), log_loss(truth, p)],
            rtol=0, atol=1e-12)
    print(f"Verified both classifiers on seed {seed}, epochs {epochs}, L2 {penalty}")


if __name__ == "__main__":
    for case in [(0, 50, 0), (42, 400, .01), (65535, 500, 1)]:
        check(*case)
