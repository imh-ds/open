"""Confirm a discovered network on independent data.

The links kept by ``opennet.explore`` (optionally also the flagged ones) are
frozen. On data used neither for discovery nor link selection, each frozen
target is regressed on the same candidate pool selected during discovery, and
only the frozen links are tested. The recursion is not re-run.

Tests use the calibrated settings from the reference studies:

- ``"ols"``: OLS with HC4 standard errors and a t(n - k) reference. Calibrated
  from N >= 275 (Phase A').
- ``"lightgbm"``: the combined cross-fitted GCM/PCM test,
  min(1, 2 * min(p_GCM, p_PCM)), with K = 10 folds and fold-cluster (CR1)
  variance on a t(9) reference ("G2"). LightGBM settings are Phase B's
  configuration F3. Calibrated from N >= 300 (Phase B).

Shared groups and interactions are not tested: no group or interaction test
has been calibrated yet. They are listed with that reason.

``confirmation_fit`` reports the network's out-of-sample fit on the same new
data: each target's held-out R² from its kept predictors, with the predictors
re-fitted by cross-validation within the new data.

The functions below reproduce Phase B's frozen implementation; the identity is
checked in ``tests/test_confirm.py``.
"""
from __future__ import annotations

import hashlib
import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import solve_triangular

from opennet.explore import ExploreResult

CALIBRATED_FROM = {"ols": 275, "lightgbm": 300}
GCM_FOLDS = 10


# ---------------------------------------------------------------- OLS + HC4

class _UntestableOLS(ValueError):
    """An OLS sample/design cannot support the requested coefficient tests."""


def hc4_pvalues(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Two-sided HC4 slope p-values; see ``hc4_slopes`` for the estimates and standard errors."""
    return hc4_slopes(X, y)[2]


def hc4_slopes(X: np.ndarray, y: np.ndarray):
    """OLS slopes with HC4 standard errors and two-sided p-values: ``(slope, se, p, df)``.

    Slopes and standard errors are in the original units (outcome per unit of each predictor). The tests use an
    intercept and a full-rank QR solve.

    Invalid shapes raise ValueError. Empty/nonfinite samples, unidentified
    designs, nonpositive residual degrees of freedom and unit leverage are
    untestable; no frozen predictor is silently removed to make a test fit.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be two-dimensional and y one-dimensional with matching rows")
    n, p = X.shape
    k = p + 1
    if n == 0:
        raise _UntestableOLS("no complete confirmation rows")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise _UntestableOLS("OLS requires finite predictors and outcome")
    if np.min(y) == np.max(y):
        raise ValueError("HC4 cannot test a constant outcome (no variation)")
    if n <= k:
        raise _UntestableOLS(f"no positive residual degrees of freedom (N = {n}, coefficients = {k})")

    # Affine changes of predictor units preserve slope t statistics and hat
    # values. Scale first to avoid overflow, then center and scale the spread
    # so numerical rank is not decided by the original measurement units.
    magnitude = np.max(np.abs(X), axis=0)
    Z = X / np.where(magnitude > 0, magnitude, 1.0)
    Z = Z - Z.mean(axis=0)
    spread = np.max(np.abs(Z), axis=0)
    Z = Z / np.where(spread > 0, spread, 1.0)
    A = np.column_stack([np.ones(n), Z])
    if np.linalg.matrix_rank(A) < k:
        raise _UntestableOLS("OLS design is rank deficient (including the intercept)")
    Q, R = np.linalg.qr(A, mode="reduced")
    C = solve_triangular(R, Q.T)
    h = np.sum(Q ** 2, axis=1)
    if np.any(1 - h <= np.finfo(float).eps * max(n, k)):
        raise _UntestableOLS("HC4 is undefined for numerically unit leverage")

    # Outcome units cancel in the t statistic. Normalize before squaring so
    # genuine small/large outcome variation does not underflow or overflow.
    scaled_y = y / np.max(np.abs(y))
    scaled_y = scaled_y - scaled_y.mean()
    beta = C @ scaled_y
    e = scaled_y - A @ beta
    w = e ** 2 / (1 - h) ** np.minimum(4.0, h / (k / n))
    variance = (C[1:] ** 2) @ w
    if not np.isfinite(variance).all() or np.any(variance <= 0):
        raise _UntestableOLS("HC4 slope variance must be finite and positive")
    t = beta[1:] / np.sqrt(variance)
    # back to the original units: Z = (X - mean) / (magnitude * spread) and y_scaled = (y - mean) / max|y|
    unit = float(np.max(np.abs(y))) / (np.where(magnitude > 0, magnitude, 1.0) * np.where(spread > 0, spread, 1.0))
    return beta[1:] * unit, np.sqrt(variance) * unit, 2 * stats.t.sf(np.abs(t), n - k), n - k


# ---------------------------------------------------------------- LightGBM GCM/PCM (Phase B, F3, G2)

def _seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(x) for x in parts).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def _fit_predict(Xtr, ytr, Xtests, seed):
    """Use the training mean without predictors; otherwise Phase B's F3 model."""
    if Xtr.shape[1] == 0:
        if len(ytr) == 0 or not np.isfinite(ytr).all():
            raise ValueError("zero-feature nuisance models require nonempty finite training outcomes")
        # Normalize before summation so finite outcomes cannot overflow the mean.
        magnitude = np.max(np.abs(ytr))
        mean = float(magnitude * np.mean(ytr / magnitude)) if magnitude > 0 else 0.0
        return [np.full(len(Z), mean, dtype=float) for Z in Xtests]
    import lightgbm as lgb
    n_tr = len(ytr)
    kw = dict(num_leaves=15, learning_rate=0.05, min_child_samples=max(20, math.ceil(0.01 * n_tr)),
              subsample=0.8, subsample_freq=1, reg_lambda=1.0, n_estimators=1000, num_threads=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=seed)
    perm = np.random.default_rng(seed).permutation(n_tr)
    n_val = math.ceil(0.2 * n_tr)
    val, fit = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    m = lgb.LGBMRegressor(**kw)
    m.fit(Xtr[fit], ytr[fit], eval_set=[(Xtr[val], ytr[val])],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    best = int(m.best_iteration_ or 1000)
    return [m.predict(Z, num_iteration=best) for Z in Xtests]


def _gcm_residuals(X, T, fold, K, dseed, engine="F3", columns=None):
    n, p = X.shape
    columns = range(p) if columns is None else columns
    eT, eX = np.empty((len(columns), n)), np.empty((len(columns), n))
    for row, j in enumerate(columns):
        C = np.delete(X, j, axis=1)
        for k in range(K):
            test = fold == k
            train = ~test
            fT, = _fit_predict(C[train], T[train], [C[test]], _seed(dseed, engine, K, k, "gcmT", j))
            fX, = _fit_predict(C[train], X[train, j], [C[test]], _seed(dseed, engine, K, k, "gcmX", j))
            eT[row, test] = T[test] - fT
            eX[row, test] = X[test, j] - fX
    return eT, eX


def _pcm_products(X, T, half, fold, K, dseed, engine="F3", columns=None):
    n, p = X.shape
    columns = range(p) if columns is None else columns
    out = []
    for h in (0, 1):
        A, B = half == h, half != h
        gA, gB = _fit_predict(X[A], T[A], [X[A], X[B]], _seed(dseed, engine, K, h, "pcm_g", -1))
        fB = fold[B]
        TB = T[B]
        Rh = np.empty((len(columns), int(B.sum())))
        for row, j in enumerate(columns):
            C = np.delete(X, j, axis=1)
            mB, = _fit_predict(C[A], gA, [C[B]], _seed(dseed, engine, K, h, "pcm_m", j))
            hB = gB - mB
            CB = C[B]
            for k in range(K):
                test = fB == k
                train = ~test
                fT, = _fit_predict(CB[train], TB[train], [CB[test]], _seed(dseed, engine, K, h, f"pcmT{k}", j))
                fH, = _fit_predict(CB[train], hB[train], [CB[test]], _seed(dseed, engine, K, h, f"pcmH{k}", j))
                Rh[row, test] = (TB[test] - fT) * (hB[test] - fH)
        out.append((Rh, fB))
    return out


def _stat_cluster(R, fold, K, two_sided=True):
    """Fold-cluster-robust (CR1) t for the mean of R, referred to t(K - 1)."""
    n = R.shape[-1]
    Rbar = R.mean(axis=-1, keepdims=True)
    sums = np.stack([(R - Rbar)[..., fold == k].sum(axis=-1) for k in range(K)], axis=-1)
    V = K / (K - 1) * (sums ** 2).sum(axis=-1) / n ** 2
    t = Rbar[..., 0] / np.sqrt(V)
    return 2 * stats.t.sf(np.abs(t), K - 1) if two_sided else stats.t.sf(t, K - 1)


def _folds(n, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for key, k in (("k10", GCM_FOLDS), ("half", 2)):
        perm = rng.permutation(n)
        f = np.empty(n, dtype=np.int64)
        f[perm] = np.arange(n) % k
        out[key] = f
    return out


def _aligned_fold_ids(row_positions, folds: int, seed: int, purpose: str) -> np.ndarray:
    """Assign folds by stable row positions, independent of target and row order."""
    positions = np.asarray(row_positions)
    if positions.ndim != 1:
        raise ValueError("row positions must be one-dimensional")
    if positions.dtype.kind not in "iu":
        raise ValueError("row positions must be integers")
    if type(folds) is not int or folds < 1:
        raise ValueError("folds must be a positive integer")
    if len(np.unique(positions)) != len(positions):
        raise ValueError("row positions must be unique")
    order = np.argsort(positions, kind="stable")
    ordered_positions = positions[order].astype("<i8", copy=False)
    header = f"{seed}|aligned-folds|{purpose}|".encode()
    digest = hashlib.sha256(header + ordered_positions.tobytes()).digest()
    fold_seed = int.from_bytes(digest[:16], "big")
    rng = np.random.default_rng(fold_seed)
    perm = rng.permutation(len(positions))
    ordered_folds = np.empty(len(positions), dtype=np.int64)
    ordered_folds[perm] = np.arange(len(positions), dtype=np.int64) % folds
    out = np.empty(len(positions), dtype=np.int64)
    out[order] = ordered_folds
    return out


def _aligned_confirmation_folds(row_positions, seed: int) -> dict[str, np.ndarray]:
    """Build LightGBM test folds that match whenever eligible row identities do."""
    return {
        "k10": _aligned_fold_ids(row_positions, GCM_FOLDS, seed, "confirm-k10"),
        "half": _aligned_fold_ids(row_positions, 2, seed, "confirm-half"),
    }


def gcm_pcm_pvalues(X: np.ndarray, T: np.ndarray, folds: dict, dseed: int, columns=None) -> np.ndarray:
    """Combined GCM/PCM p-value per column of X (Phase B, F3 with G2).

    With ``columns`` (indices into X), only those columns are tested, in that
    order. Seeds are keyed by each column's index in X, so the p-values equal
    those of the full computation.
    """
    if columns is not None:
        columns = [int(j) for j in columns]
        if len(set(columns)) != len(columns) or not all(0 <= j < X.shape[1] for j in columns):
            raise ValueError("columns must be distinct indices into X")
    eT, eX = _gcm_residuals(X, T, folds["k10"], GCM_FOLDS, dseed, columns=columns)
    p_gcm = _stat_cluster(eT * eX, folds["k10"], GCM_FOLDS)
    parts = _pcm_products(X, T, folds["half"], folds["k10"], GCM_FOLDS, dseed, columns=columns)
    ps = [_stat_cluster(Rh, fB, GCM_FOLDS, two_sided=False) for Rh, fB in parts]
    p_pcm = np.minimum(1.0, 2 * np.minimum(ps[0], ps[1]))
    return np.minimum(1.0, 2 * np.minimum(p_gcm, p_pcm))


# ---------------------------------------------------------------- confirmation

def frozen_network(result: ExploreResult, include_flagged: bool = False) -> pd.DataFrame:
    """The links to confirm, each with the candidate pool used during discovery.

    The pool includes the discovery result's covariates (tested there) and its
    controls (adjusted for there), so each link is confirmed beyond the same
    variables it was found beyond.
    """
    tiers = ["kept", "flagged"] if include_flagged else ["kept"]
    links = result.links[result.links.tier.isin(tiers)].copy()
    f = result.folds
    pools = (f[(f.contrast == "unique") & ~f.noise].groupby(["depth", "target"]).source
             .apply(lambda s: tuple(dict.fromkeys(s))).to_dict())
    controls = tuple(result.settings.get("controls", ()))
    links["pool"] = [pools[(d, t)] + controls for d, t in zip(links.depth, links.target)]
    return links.reset_index(drop=True)


def _adjust(p: np.ndarray, method: str) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    if method == "holm":
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * p[i]))
            adj[i] = running
    elif method == "bh":
        running = 1.0
        for rank in range(m - 1, -1, -1):
            i = order[rank]
            running = min(running, p[i] * m / (rank + 1))
            adj[i] = min(1.0, running)
    else:
        raise ValueError("correction must be 'holm' or 'bh'")
    return adj


def _confirm(result: ExploreResult, data: pd.DataFrame, engine: str | None = None,
             include_flagged: bool = False, correction: str = "holm", alpha: float = 0.05,
             seed: int = 0, fold_provider=None) -> pd.DataFrame:
    """Test the frozen links of ``result`` on independent ``data``.

    ``engine`` defaults to LightGBM for a LightGBM network and to OLS otherwise
    (an Elastic-Net network is confirmed with OLS + HC4). Rows with a missing
    value in a target or its pool are dropped for that target. Returns one row
    per frozen link, with the raw and adjusted p-value and whether it is confirmed.
    Constant complete-case targets and invalid OLS designs are retained as
    untested, with missing p-values and a reason; other targets are still tested.
    """
    if engine is None:
        engine = "lightgbm" if result.settings.get("engine") == "lightgbm" else "ols"
    if engine not in CALIBRATED_FROM:
        raise ValueError(f"confirmation engine must be one of {tuple(CALIBRATED_FROM)}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    links = frozen_network(result, include_flagged)
    rows = []
    for (depth, target), group in links.groupby(["depth", "target"], sort=False):
        pool = group.pool.iloc[0]
        missing = [c for c in (target, *pool) if c not in data]
        if missing:
            raise ValueError(f"confirmation data lacks columns {missing}")
        frame = data[[target, *pool]].apply(pd.to_numeric, errors="raise").dropna()
        row_positions = frame.index.to_numpy(copy=True)
        n = len(frame)
        X, T = frame[list(pool)].to_numpy(float), frame[target].to_numpy(float)
        note = ""
        if n < CALIBRATED_FROM[engine]:
            note = f"N = {n} is below the calibrated minimum {CALIBRATED_FROM[engine]}"
            warnings.warn(f"{target}: {note}", stacklevel=2)
        untestable_reason = ("outcome has no variation in complete confirmation rows"
                             if n > 0 and np.min(T) == np.max(T) else None)
        if fold_provider is not None and n == 0:
            untestable_reason = "no complete confirmation rows"
        testable = group.kind == "unique"
        if testable.any() and untestable_reason is None:
            if engine == "ols":
                try:
                    slope, se, p_values, dof = hc4_slopes(X, T)
                    p_of = dict(zip(pool, p_values))
                    estimates = {c: (float(b), float(e)) for c, b, e in zip(pool, slope, se)}
                    critical = float(stats.t.ppf(.975, dof))
                    # fully standardized: scale by the sample SDs (n - 1) of the predictor and of the outcome, from
                    # these same complete rows. Standard errors and bounds scale the same way, so beta has B's p.
                    sd_of = dict(zip(pool, X.std(axis=0, ddof=1)))
                    sd_y = float(T.std(ddof=1))
                except _UntestableOLS as exc:
                    untestable_reason = str(exc)
            else:   # only the frozen columns: about 61 LightGBM fits per column
                dseed = _seed(seed, "confirm", depth, target)
                wanted = list(dict.fromkeys(group.source[testable]))
                cols = [pool.index(c) for c in wanted]
                folds = fold_provider(row_positions) if fold_provider is not None else _folds(n, dseed)
                if fold_provider is not None and any(
                    np.sum((folds["half"] == half) & (folds["k10"] == k)) < 1
                    or np.sum((folds["half"] == half) & (folds["k10"] != k)) < 3
                    for half in (0, 1) for k in range(GCM_FOLDS)
                ):
                    untestable_reason = "too few complete confirmation rows for the GCM/PCM fold plan"
                else:
                    p_of = dict(zip(wanted, gcm_pcm_pvalues(X, T, folds, dseed, columns=cols)))
        for _, r in group.iterrows():
            row = dict(depth=depth, target=target, source=r.source, kind=r.kind, explore_tier=r.tier,
                       explore_pass_rate=r.pass_rate, explore_r2=r.r2_median, engine=engine, n=n,
                       pool_size=len(pool), p=np.nan, coef=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan,
                       beta=np.nan, beta_se=np.nan, beta_ci_low=np.nan, beta_ci_high=np.nan,
                       sd_x=np.nan, sd_y=np.nan, note=note)
            if r.kind == "unique":
                if untestable_reason is not None:
                    reason = f"not tested: {untestable_reason}"
                    row["note"] = f"{note}; {reason}" if note else reason
                else:
                    row["p"] = float(p_of[r.source])
                    if engine == "ols":                  # the frozen full-pool OLS slope on the confirmation sample
                        b, e = estimates[r.source]
                        row.update(coef=b, se=e, ci_low=b - critical * e, ci_high=b + critical * e)
                        sx = float(sd_of[r.source])
                        if sx > 0 and sd_y > 0 and np.isfinite(sx) and np.isfinite(sd_y):   # else: left empty
                            k = sx / sd_y
                            row.update(beta=b * k, beta_se=e * k, beta_ci_low=(b - critical * e) * k,
                                       beta_ci_high=(b + critical * e) * k, sd_x=sx, sd_y=sd_y)
            else:
                row["note"] = f"not tested: no calibrated {r.kind} test"
            rows.append(row)
    out = pd.DataFrame(rows, columns=["depth", "target", "source", "kind", "explore_tier", "explore_pass_rate",
                                      "explore_r2", "engine", "n", "pool_size", "p", "coef", "se", "ci_low",
                                      "ci_high", "beta", "beta_se", "beta_ci_low", "beta_ci_high", "sd_x", "sd_y",
                                      "note"])
    tested = out.p.notna()
    out["p_adjusted"] = np.nan
    if tested.any():
        out.loc[tested, "p_adjusted"] = _adjust(out.loc[tested, "p"].to_numpy(), correction)
    out["confirmed"] = out.p_adjusted < alpha
    out.attrs.update(correction=correction, alpha=alpha, links_tested=int(tested.sum()))
    return out


def confirm(result: ExploreResult, data: pd.DataFrame, engine: str | None = None,
            include_flagged: bool = False, correction: str = "holm", alpha: float = 0.05,
            seed: int = 0) -> pd.DataFrame:
    """Test the frozen links of ``result`` on independent ``data``.

    ``engine`` defaults to LightGBM for a LightGBM network and to OLS otherwise
    (an Elastic-Net network is confirmed with OLS + HC4). Rows with a missing
    value in a target or its pool are dropped for that target. Returns one row
    per frozen link, with the raw and adjusted p-value and whether it is
    confirmed. Constant complete-case targets and invalid OLS designs are
    retained as untested, with missing p-values and a reason; other targets
    are still tested. Scalar calls retain target-seeded LightGBM folds.

    Args:
        result: The discovery result whose links are tested. Discovery and
            confirmation must use different rows.
        data: Independent observations (a new sample or the held-out part of a split).
        engine: Learner used for the tests, or ``None`` for the default above.
        include_flagged: Also test flagged links, not only kept ones.
        correction: Multiple-testing adjustment, ``"holm"`` (default) or ``"bh"``.
        alpha: Significance threshold applied to the adjusted p-values.
        seed: Seed for any randomness in the tests.

    Returns:
        A DataFrame with one row per frozen link: raw and adjusted p-values and
        whether it is confirmed.
    """
    return _confirm(result, data, engine, include_flagged, correction, alpha, seed)


def _confirm_with_shared_folds(result: ExploreResult, data: pd.DataFrame, engine: str | None = None,
                               include_flagged: bool = False, correction: str = "holm",
                               alpha: float = 0.05, seed: int = 0, fold_seed: int = 0) -> pd.DataFrame:
    """Batch-only confirmation with folds keyed to stable eligible row positions."""
    provider = lambda row_positions: _aligned_confirmation_folds(row_positions, fold_seed)
    return _confirm(result, data, engine, include_flagged, correction, alpha, seed, provider)


# ---------------------------------------------------------------- one dataset: split, discover, confirm

def split_sample(data: pd.DataFrame, explore_fraction: float = 0.5, seed: int = 0):
    """Randomly split rows once, before any analysis, into discovery and confirmation parts.

    Record ``seed`` with the results so the split can be reproduced.

    Args:
        data: The full dataset as a pandas DataFrame.
        explore_fraction: Share of rows assigned to discovery, strictly between
            0 and 1. Default 0.5.
        seed: Seed for the random row assignment.

    Returns:
        A ``(discovery_rows, confirmation_rows)`` pair of DataFrames that
        keep the original row order and index.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not 0 < explore_fraction < 1:
        raise ValueError("explore_fraction must be in (0, 1)")
    n = len(data)
    n_explore = int(round(explore_fraction * n))
    if n_explore < 1 or n_explore >= n:
        raise ValueError("both parts of the split must have rows")
    order = np.random.default_rng(seed).permutation(n)
    return data.iloc[np.sort(order[:n_explore])], data.iloc[np.sort(order[n_explore:])]


CONFIRMATION_FIT_COLUMNS = ["depth", "target", "n", "network", "network_size", "pool_size",
                            "r2_network_explore", "r2_network", "r2_pool", "share_of_pool"]


def _confirmation_fit(result: ExploreResult, data: pd.DataFrame, folds: int = 10, seed: int = 0,
                      fold_provider=None, allow_untestable: bool = False) -> pd.DataFrame:
    """Out-of-sample fit of the network on independent ``data``.

    For each target selected during discovery, its kept predictors (the
    network) and its whole candidate pool are re-fitted with ``folds``-fold cross-validation within
``data``, using the selected discovery engine, and scored on the held-out rows.
    The predictors were chosen on other data, so the network R² is free of
    selection bias. Rows with a missing value in the target or its pool are
    dropped for that target.
    """
    from dataclasses import replace
    from opennet.explore import ExploreConfig, network_fit
    s = result.settings
    config = replace(ExploreConfig(), folds=folds, tuning_folds=s.get("tuning_folds", 3), seed=seed)
    f = result.folds
    pools = (f[(f.contrast == "unique") & ~f.noise].groupby(["depth", "target"]).source
             .apply(lambda x: tuple(dict.fromkeys(x))).to_dict()) if len(f) else {}
    controls = tuple(s.get("controls", ()))
    rows = []
    for r in result.fit.itertuples():
        pool = pools[(r.depth, r.target)]
        missing = [c for c in (r.target, *pool, *controls) if c not in data]
        if missing:
            raise ValueError(f"confirmation data lacks columns {missing}")
        frame = data[[r.target, *pool, *controls]].apply(pd.to_numeric, errors="raise").dropna()
        row_positions = frame.index.to_numpy(copy=True)
        frame = frame.reset_index(drop=True)
        if fold_provider is None:
            fold_ids = np.arange(len(frame)) % folds
            np.random.default_rng(_seed(seed, "confirmation-fit", r.depth, r.target)).shuffle(fold_ids)
        else:
            fold_ids = fold_provider(row_positions, folds)
        reason = _fit_unavailable_reason(frame, r.target, fold_ids, config) if allow_untestable else ""
        if reason:
            network = tuple(c for c in pool if c in r.network)
            out = dict(network=network, network_size=len(network), pool_size=len(pool),
                       r2_network=np.nan, r2_pool=np.nan, share_of_pool=np.nan)
        else:
            out = network_fit(frame, r.target, pool, r.network, fold_ids, s["engine"], config, r.depth, controls)
        row = dict(depth=r.depth, target=r.target, n=len(frame), network=out["network"],
                         network_size=out["network_size"], pool_size=out["pool_size"],
                         r2_network_explore=r.r2_network, r2_network=out["r2_network"], r2_pool=out["r2_pool"],
                         share_of_pool=out["share_of_pool"])
        if allow_untestable:
            row["note"] = f"not evaluated: {reason}" if reason else ""
        rows.append(row)
    return pd.DataFrame(rows, columns=CONFIRMATION_FIT_COLUMNS + (["note"] if allow_untestable else []))


def _fit_unavailable_reason(frame, target, fold_ids, config) -> str:
    """Explain unsupported batch fit samples without discarding the target."""
    if len(frame) == 0:
        return "no complete confirmation rows"
    y = frame[target].to_numpy(dtype=float)
    if np.min(y) == np.max(y):
        return "outcome has no variation in complete confirmation rows"
    for k in range(config.folds):
        train, test = fold_ids != k, fold_ids == k
        if test.sum() == 0 or train.sum() < config.tuning_folds * 2:
            return "too few complete confirmation rows for the requested cross-validation"
        with np.errstate(over="ignore", invalid="ignore"):
            baseline = np.mean((y[test] - np.mean(y[train])) ** 2)
        if not np.isfinite(baseline) or baseline <= 0:
            return "mean-only prediction error is not finite and positive in every fold"
    return ""


def confirmation_fit(result: ExploreResult, data: pd.DataFrame, folds: int = 10, seed: int = 0) -> pd.DataFrame:
    """Score the selected network on independent data using cross-validation.

For each target selected during discovery, its kept predictors (the network) and its whole
    candidate pool are re-fitted with cross-validation within ``data``, using
    the selected discovery engine, and scored on held-out rows. The predictors were
    chosen on other data, so the network R² is free of selection bias. Rows
    with a missing value in the target or its pool are dropped for that target.
    Scalar calls retain their existing target-seeded fold assignments.

    Args:
        result: The discovery result whose network is scored.
        data: Independent observations.
        folds: Cross-validation folds used within ``data``. Default 10.
        seed: Seed for the fold assignment.

    Returns:
        A DataFrame with one row per target: the confirmation-sample R² of
        its network and of its whole pool.
    """
    return _confirmation_fit(result, data, folds, seed)


def _confirmation_fit_with_shared_folds(result: ExploreResult, data: pd.DataFrame, folds: int = 10,
                                        seed: int = 0, fold_seed: int = 0) -> pd.DataFrame:
    """Batch-only confirmation fit with folds keyed to stable eligible rows."""
    provider = lambda row_positions, n_folds: _aligned_fold_ids(
        row_positions, n_folds, fold_seed, "confirmation-fit"
    )
    return _confirmation_fit(result, data, folds, seed, provider, allow_untestable=True)


class SplitResult:
    """A discovered network from one part of the data, confirmed on the other."""

    def __init__(self, exploration: ExploreResult, confirmation: pd.DataFrame, settings: dict,
                 fit: pd.DataFrame | None = None):
        self.exploration = exploration
        self.confirmation = confirmation
        self.settings = settings
        self.fit = fit if fit is not None else pd.DataFrame(columns=CONFIRMATION_FIT_COLUMNS)

    @property
    def discovery(self) -> ExploreResult:
        """The discovered network (alias for the established ``exploration`` attribute)."""
        return self.exploration

    def summary(self) -> str:
        """Plain-text overview: the split, the discovered network, and each link's confirmation result."""
        s = self.settings
        lines = [f"Split (seed {s['split_seed']}): discovery on {s['n_explore']} rows, "
                 f"confirmed on {s['n_confirm']} rows with {s['confirm_engine']} "
                 f"({s['correction']}-adjusted, alpha {s['alpha']}).",
                 "Discovery:", self.exploration.summary(), "Confirmation:"]
        if s.get("correction_scope") == "all_outcomes":
            lines.insert(1, "Confirmation adjustment covers all selected outcomes: "
                         + ", ".join(s.get("outcomes", ())) + ".")
        elif s.get("correction_scope") == "per_outcome":
            lines.insert(1, "Confirmation adjustment covers this outcome only.")
        if self.confirmation.empty:
            lines.append("  No links to confirm.")
        for _, r in self.confirmation.iterrows():
            if pd.isna(r.p):
                verdict = r.note
            else:
                verdict = (f"{'confirmed' if r.confirmed else 'not confirmed'} "
                           f"(p = {r.p:.3g}, adjusted {r.p_adjusted:.3g})")
            lines.append(f"  {r.source} -> {r.target} ({r.kind}, {r.explore_tier}): {verdict}")
        if len(self.fit):
            lines.append("Network fit on confirmation data (cross-validated R2; D/C = discovery/confirmation):")
            for _, r in self.fit.iterrows():
                if r.get("note", ""):
                    lines.append(f"  {r.target}: {r['note']}")
                    continue
                lines.append(f"  {r.target}: R²_D/C = {r.r2_network_explore:.3f} / {r.r2_network:.3f}; "
                             f"all {r.pool_size} candidates on confirmation data {r.r2_pool:.3f}")
        return "\n".join(lines)


def explore_and_confirm(data: pd.DataFrame, outcome: str, predictors=None, engine: str = "ols", config=None,
                        explore_fraction: float = 0.5, split_seed: int = 0, confirm_engine: str | None = None,
                        include_flagged: bool = False, correction: str = "holm",
                        alpha: float = 0.05, controls=None, covariates=None) -> SplitResult:
    """Split one dataset, discover on one part and confirm frozen links on the other.

    Splitting suits N of about 1,000 or more; with less data both parts lose
    power, and confirming in a new sample is better.

    Args:
        data: The full dataset as a pandas DataFrame.
        outcome: Column name of the outcome.
        predictors: Candidate predictors, or ``None`` for every eligible column.
        engine: Discovery learner: ``"ols"``, ``"elastic_net"`` or ``"lightgbm"``.
        config: A ``DiscoveryConfig``, or ``None`` for the defaults.
        explore_fraction: Share of rows used for discovery. Default 0.5.
        split_seed: Seed for the row split.
        confirm_engine: Learner for confirmation; see ``confirm``.
        include_flagged: Also confirm flagged links.
        correction: ``"holm"`` (default) or ``"bh"``.
        alpha: Significance threshold for adjusted p-values.
        controls: Variables adjusted for in every model but never tested.
        covariates: Variables adjusted for, tested and drawn, never targets.

    Returns:
        A ``SplitResult`` with the ``discovery`` network and its ``confirmation`` table.
    """
    from opennet.explore import explore
    if len(data) < 1000:
        warnings.warn(f"N = {len(data)}: splitting leaves small parts; with under about 1,000 rows, "
                      "exploring on all data and confirming in a new sample keeps more power.", stacklevel=2)
    explore_part, confirm_part = split_sample(data, explore_fraction, split_seed)
    exploration = explore(explore_part, outcome, predictors, engine=engine, config=config, controls=controls,
                          covariates=covariates)
    confirmation = confirm(exploration, confirm_part, engine=confirm_engine, include_flagged=include_flagged,
                           correction=correction, alpha=alpha)
    used = confirmation.engine.iloc[0] if len(confirmation) else (
        confirm_engine or ("lightgbm" if engine == "lightgbm" else "ols"))
    settings = dict(split_seed=split_seed, explore_fraction=explore_fraction, n_explore=len(explore_part),
                    n_confirm=len(confirm_part), explore_engine=engine, confirm_engine=used,
                    include_flagged=include_flagged, correction=correction, alpha=alpha)
    fit = confirmation_fit(exploration, confirm_part, seed=split_seed)
    return SplitResult(exploration, confirmation, settings, fit)
