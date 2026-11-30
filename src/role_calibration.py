"""Temperature and hierarchy fitting for exported role logits."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax


def fit_role_temperatures(l2_val, l1_val, y2_val, vocab, *, bounds):
    """Fit the same joint in-taxonomy/OOT scores used by serving."""
    l2 = np.asarray(l2_val, dtype=np.float64)
    l1 = np.asarray(l1_val, dtype=np.float64)
    targets = np.asarray(y2_val, dtype=np.int64)
    parents = np.asarray(vocab['parent_l1_idx'], dtype=np.int64)
    num_l2, num_l1 = len(vocab['l2_labels']), len(vocab['l1_labels'])
    if l2.shape[1] == num_l2 + 1 and l1.shape[1] == num_l1 + 1:
        parents = np.append(parents, num_l1)
    else:
        l2, l1 = l2[:, :num_l2], l1[:, :num_l1]
    valid = (targets >= 0) & (targets < len(parents))
    l2, l1, targets = l2[valid], l1[valid], targets[valid]
    initial = (1.0, 1.0, 0.45)
    if not len(targets):
        return initial

    def nll(params):
        t2, t1, alpha = params
        joint = log_softmax(l2 / t2, axis=1)
        joint += alpha * log_softmax(l1 / t1, axis=1)[:, parents]
        return float(-log_softmax(joint, axis=1)[np.arange(len(targets)), targets].mean())

    result = minimize(nll, x0=initial, bounds=bounds, method='L-BFGS-B', options={'eps': 1e-5})
    return tuple(map(float, result.x)) if result.success else initial
