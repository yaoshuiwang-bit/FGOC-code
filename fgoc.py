# -*- coding: utf-8 -*-
import numpy as np
from sklearn.cluster import AgglomerativeClustering


def _make_nonnegative(X, eps=1e-12):
    """
    Ensure X is nonnegative.
    If X has negative values, apply column-wise min-max scaling.
    """
    X = np.asarray(X, dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if np.min(X) < 0:
        col_min = X.min(axis=0, keepdims=True)
        col_max = X.max(axis=0, keepdims=True)
        X = (X - col_min) / (col_max - col_min + eps)

    return np.maximum(X, 0.0)


def _column_normalize(X, eps=1e-12):
    """
    Optional initialization:
    w_ij^(0) = x_ij / (max_q x_qj + eps)
    """
    col_max = X.max(axis=0, keepdims=True)
    return X / (col_max + eps)


def _agglomerative_from_distance(distance, K):
    """
    sklearn compatibility:
    newer sklearn uses metric='precomputed',
    older sklearn uses affinity='precomputed'.
    """
    try:
        model = AgglomerativeClustering(
            n_clusters=K,
            metric="precomputed",
            linkage="average",
        )
    except TypeError:
        model = AgglomerativeClustering(
            n_clusters=K,
            affinity="precomputed",
            linkage="average",
        )

    return model.fit_predict(distance)


def fgoc_predict(
    X,
    K,
    gamma=2.0,
    alpha=0.5,
    T=5,
    eta=0.3,
    normalize_columns=True,
    fallback_top1=True,
    eps=1e-12,
    return_intermediate=False,
):
    """
    Factor-Graph-Based Overlapping Clustering.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Input object-attribute matrix.
    K : int
        Number of factor-semantic blocks / output clusters.
        In experiments, usually use K = y_true.shape[1].
    gamma : float
        Contrast amplification parameter.
    alpha : float
        Row-adaptive pruning strength.
    T : int
        Finite structural depth.
    eta : float
        Threshold for decoding overlap membership.
    normalize_columns : bool
        Whether to use optional column max normalization.
    fallback_top1 : bool
        If True, ensure every sample belongs to at least one predicted cluster.
    eps : float
        Numerical stability constant.

    Returns
    -------
    y_pred : ndarray, shape (n_samples, K)
        Binary overlapping membership matrix.
    """

    # ---------- Step 0. Structural factor-graph modeling ----------
    X = _make_nonnegative(X, eps=eps)

    if normalize_columns:
        W = _column_normalize(X, eps=eps)
    else:
        W = X.copy()

    n_samples, n_factors = W.shape
    K = int(min(max(1, K), n_factors))

    # ---------- Step 1-5. Relative-Dominance Filtering + pruning ----------
    for _ in range(T):
        row_max = W.max(axis=1, keepdims=True)

        D = np.zeros_like(W, dtype=float)
        valid_rows = row_max[:, 0] > eps

        # d_ij^(t) = (w_ij^(t) / p_i^(t))^gamma
        D[valid_rows] = (W[valid_rows] / row_max[valid_rows]) ** gamma

        # theta_i^(t) = alpha * mean_j d_ij^(t)
        theta = alpha * D.mean(axis=1, keepdims=True)

        # pruning update
        W = np.where(D + eps >= theta, D, 0.0)

    # ---------- Step 7. Topology extraction ----------
    B = (W > eps).astype(int)

    # If all support disappears, fallback to each sample's strongest feature.
    if B.sum() == 0:
        B = np.zeros_like(W, dtype=int)
        row_best = np.argmax(X, axis=1)
        B[np.arange(n_samples), row_best] = 1

    # Remove empty factor columns before factor clustering.
    active_factors = np.where(B.sum(axis=0) > 0)[0]
    if len(active_factors) == 0:
        active_factors = np.arange(n_factors)

    B_active = B[:, active_factors]
    K_eff = int(min(K, B_active.shape[1]))

    # ---------- Step 8. Factor-block similarity ----------
    # J_pq = |R_p intersection R_q| / (|R_p union R_q| + eps)
    inter = B_active.T @ B_active
    col_sum = B_active.sum(axis=0)
    union = col_sum[:, None] + col_sum[None, :] - inter

    J_active = inter / (union + eps)
    np.fill_diagonal(J_active, 1.0)
    J_active = np.clip(J_active, 0.0, 1.0)

    # ---------- Step 8 continued. Factor semantic blocks ----------
    if K_eff == 1:
        active_labels = np.zeros(B_active.shape[1], dtype=int)
    elif K_eff >= B_active.shape[1]:
        active_labels = np.arange(B_active.shape[1], dtype=int)
    else:
        distance = 1.0 - J_active
        np.fill_diagonal(distance, 0.0)
        active_labels = _agglomerative_from_distance(distance, K_eff)

    factor_labels = np.full(n_factors, -1, dtype=int)
    factor_labels[active_factors] = active_labels

    J = np.zeros((n_factors, n_factors), dtype=float)
    J[np.ix_(active_factors, active_factors)] = J_active

    # ---------- Step 9. Block activation ----------
    A = np.zeros((n_samples, K), dtype=float)

    for k in range(K):
        factor_idx = np.where(factor_labels == k)[0]
        if len(factor_idx) == 0:
            continue
        A[:, k] = B[:, factor_idx].mean(axis=1)

    # ---------- Step 9. Overlap assignment ----------
    y_pred = (A >= eta).astype(int)

    # Avoid empty predicted rows.
    if fallback_top1:
        empty_rows = np.where(y_pred.sum(axis=1) == 0)[0]
        if len(empty_rows) > 0:
            best_k = np.argmax(A[empty_rows], axis=1)
            y_pred[empty_rows, best_k] = 1

    y_pred = y_pred.astype(int)

    if return_intermediate:
        factor_blocks = {
            int(k): np.where(factor_labels == k)[0].astype(int)
            for k in range(K)
        }
        intermediate = {
            "W_T": W,
            "B_T": B,
            "J": J,
            "factor_blocks": factor_blocks,
            "A": A,
            "Z": y_pred,
            "factor_labels": factor_labels,
            "metrics": {},
            "retained_edge_ratio": float(np.count_nonzero(B) / B.size) if B.size else 0.0,
            "avg_support_size": float(B.sum(axis=0).mean()) if B.shape[1] else 0.0,
            "pred_avg_membership": float(y_pred.sum(axis=1).mean()),
        }
        return y_pred, intermediate

    return y_pred


def fgoc_predict_with_diagnostics(
    X,
    K,
    gamma=2.0,
    alpha=0.5,
    T=5,
    eta=0.3,
    return_intermediate=False,
    **kwargs,
):
    """
    Same as fgoc_predict, but also returns a small diagnostic dict.
    Useful for the experiment pipeline.
    """
    result = fgoc_predict(
        X,
        K=K,
        gamma=gamma,
        alpha=alpha,
        T=T,
        eta=eta,
        return_intermediate=return_intermediate,
        **kwargs,
    )

    if return_intermediate:
        y_pred, intermediate = result
    else:
        y_pred = result
        intermediate = {}

    info = {
        "avg_membership": float(y_pred.sum(axis=1).mean()),
        "empty_rows": int(np.sum(y_pred.sum(axis=1) == 0)),
        "nonzero": int(np.count_nonzero(y_pred)),
    }
    if return_intermediate:
        info.update(intermediate)

    return y_pred, info


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_demo = rng.random((20, 8))

    y_pred, info = fgoc_predict_with_diagnostics(
        X_demo,
        K=3,
        gamma=2.0,
        alpha=0.5,
        T=5,
        eta=0.3,
    )

    print("y_pred shape:", y_pred.shape)
    print("unique values:", np.unique(y_pred))
    print("diagnostics:", info)
