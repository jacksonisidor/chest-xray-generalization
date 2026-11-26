"""Recalibration: correct a model's probabilities for a new hospital using a small sample of it.

The model itself isn't changed. Each method is fit on one disease's predictions for a
calibration sample and returns a function that maps the model's scores to corrected
probabilities. Methods are fit on scores (logits, the values before the sigmoid), not on
probabilities, because the corrections are simple there:

    none          sigmoid(z)            no correction
    rate          sigmoid(z + b)        b makes the average prediction equal a known disease rate;
                                        uses the sample's images but not their labels
    shift         sigmoid(z + b)        b fit to the labels: corrects the baseline disease rate
    temperature   sigmoid(a * z)        a fit to the labels: corrects over- or under-confidence
    platt         sigmoid(a * z + b)    both fit to the labels
    isotonic      any increasing curve  fit to the labels; flexible, but needs more data

Every correction is increasing, so the order of the predictions, and with it AUROC, stays the
same. (Isotonic can merge nearby scores into ties, which can change AUROC slightly.)

The choices behind these are in docs/decisions/calibration.md.
"""
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

METHODS = ["none", "rate", "shift", "temperature", "platt", "isotonic"]

# Methods that fit to the sample's labels, and so need at least one positive and one negative
NEEDS_LABELS = {"shift", "temperature", "platt", "isotonic"}

# Limits on a and b. With a handful of positives that a score separates perfectly, the best
# fit is an infinitely steep curve; the limits keep it finite.
SLOPE_BOUNDS = (1e-3, 1e3)
SHIFT_BOUNDS = (-30.0, 30.0)


def to_score(probs, eps=1e-6):
    """Model scores (logits) from probabilities, clipped so 0 and 1 don't become infinite."""
    return logit(np.clip(np.asarray(probs, dtype=float), eps, 1 - eps))


class Recalibration:
    """A fitted correction: call it on scores to get corrected probabilities."""

    def __init__(self, method, a=1.0, b=0.0, isotonic=None):
        self.method = method
        self.a, self.b = a, b
        self._isotonic = isotonic

    def __call__(self, scores):
        scores = np.asarray(scores, dtype=float)
        if self._isotonic is not None:
            return self._isotonic.predict(scores)
        return expit(self.a * scores + self.b)

    def __repr__(self):
        if self._isotonic is not None:
            return f"Recalibration({self.method!r})"
        return f"Recalibration({self.method!r}, a={self.a:.4g}, b={self.b:.4g})"


def fit(method, scores, labels=None, rate=None):
    """Fit one method on one disease's calibration sample.

    scores: model scores for the sample's images (see to_score).
    labels: 1, 0, or NaN (unknown) for the same images; unknown labels are left out.
            Not used by "none" or "rate".
    rate:   the hospital's disease rate, for "rate" only.

    Raises ValueError if a method that fits to labels gets a sample without both
    positives and negatives.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}, expected one of {METHODS}")
    scores = np.asarray(scores, dtype=float)

    if method == "none":
        return Recalibration(method)

    if method == "rate":
        if rate is None or not 0 < rate < 1:
            raise ValueError("'rate' needs a disease rate between 0 and 1")
        # The average prediction rises steadily with b, so there's exactly one b that hits the rate
        b = brentq(lambda b: expit(scores + b).mean() - rate, *SHIFT_BOUNDS)
        return Recalibration(method, b=b)

    labels = np.asarray(labels, dtype=float)
    known = ~np.isnan(labels)
    scores, labels = scores[known], labels[known]
    if len(np.unique(labels)) < 2:
        raise ValueError(f"'{method}' needs both positives and negatives in the sample")

    if method == "isotonic":
        iso = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds="clip")
        return Recalibration(method, isotonic=iso.fit(scores, labels))

    a, b = _fit_logistic(scores, labels, fit_slope=method in ("temperature", "platt"),
                         fit_shift=method in ("shift", "platt"))
    return Recalibration(method, a=a, b=b)


def _fit_logistic(scores, labels, fit_slope, fit_shift):
    """a and b that minimize the cross-entropy of sigmoid(a * score + b); a parameter not fit stays at a=1 or b=0."""
    def loss_and_grad(params):
        a = params[0] if fit_slope else 1.0
        b = params[-1] if fit_shift else 0.0
        s = a * scores + b
        loss = np.mean(np.logaddexp(0, s) - labels * s)
        err = expit(s) - labels
        grad = ([np.mean(err * scores)] if fit_slope else []) + ([np.mean(err)] if fit_shift else [])
        return loss, np.array(grad)

    start = ([1.0] if fit_slope else []) + ([0.0] if fit_shift else [])
    bounds = ([SLOPE_BOUNDS] if fit_slope else []) + ([SHIFT_BOUNDS] if fit_shift else [])
    params = minimize(loss_and_grad, start, jac=True, method="L-BFGS-B", bounds=bounds).x
    return (params[0] if fit_slope else 1.0), (params[-1] if fit_shift else 0.0)
