"""Optional prediction balancing.

Balanced accuracy weights every class equally, and a model trained with class-balanced weights is
already aimed at that. In practice predictions on a new test set can still lean towards some
classes; nudging the predicted class mix towards uniform sometimes recovers a little. `strength`
0 disables it, 1 forces a uniform predicted mix. Treat it as a tunable, not a default: the hidden
test mix is not uniform.
"""

from __future__ import annotations

import numpy as np


def balance(probs: np.ndarray, strength: float = 0.5, n_iter: int = 50) -> np.ndarray:
    if strength <= 0 or len(probs) < 10 * probs.shape[1]:
        return probs
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    bias = np.zeros(probs.shape[1])
    for _ in range(n_iter):
        z = logp + bias
        z = z - z.max(1, keepdims=True)
        q = np.exp(z)
        q /= q.sum(1, keepdims=True)
        bias -= 0.5 * np.log(np.clip(q.mean(0) * probs.shape[1], 1e-6, None))
    z = logp + strength * bias
    z = z - z.max(1, keepdims=True)
    q = np.exp(z)
    return (q / q.sum(1, keepdims=True)).astype(np.float32)
