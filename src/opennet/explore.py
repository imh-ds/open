"""Discovery mode: depth-by-depth recursion with fold-level noise tests.

See explore_report for tables and the graph.

The rows are split into K folds once. For each target at a depth, every fold
fits the engine on the other K - 1 folds with the candidates plus one noise
column per candidate (a row-shuffled copy, unrelated to anything). On the
held-out fold it measures, in R² units of the mean-only model's error:

- ``unique``: R² lost when a column is left out (LOCO);
- ``broad``: R² gained by a column on its own;
- ``group``: R² lost when a dependence component (correlated candidates)
  is left out together.

Noise bar: the ``noise_quantile`` of the noise columns' values for the same
contrast, pooled over all folds of that target. A real column passes a fold
when its value is above the bar. The pass rate across folds gives the tier:
kept (>= ``keep``), flagged (>= ``flag``) or dropped. Kept variables become
the next depth's targets. Flagged and dropped ones stay in the pool.

Every contrast reuses the parameters tuned for that fold's full model, so
real and noise columns are treated identically.

With ``repeats`` R > 1, the whole procedure is run R times per target, each
with its own split into K folds and its own noise columns (repeat 0 uses
``seed`` exactly as R = 1 does). The R x K folds are pooled: one noise bar per
contrast over all of them, and the pass rate is the share of the R x K folds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import warnings
from itertools import combinations
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from opennet.dependence.spearman import score_dependence
from opennet.learners import make_predictor
from opennet.learners.base import Predictor

NOISE_PREFIX = "__noise__"
# Engines validated for discovery mode (validation study run 39184696821).
# Random forest and sklearn gradient boosting were dropped on 2026-10-19; see
# docs/engines.md. New engines are added only after they pass
# the same validation study.
SUPPORTED_ENGINES = ("ols", "elastic_net", "lightgbm")
# Accepted with a warning while they are piloted; not validated.
EXPERIMENTAL_ENGINES = ()
# In the code but not offered: dropped after the pilot and validation study (docs/dropped-engines.md).
BACKEND_ENGINES = ("pls", "svr")
TIERS = ("kept", "flagged", "dropped", "hidden")
# "x noise" is shown only when the noise bar is at least this; below it the
# ratio divides by about zero (e.g. Elastic-Net shrinks noise columns to 0).
RATIO_MIN_BAR = 0.001
DIRECTION_COLUMNS = ["depth", "target", "source", "model", "n_fits", "coef_std", "coef_std_min", "coef_std_max",
                     "coef", "beta", "n_positive", "n_negative", "n_noise", "agreement", "direction",
                     "basis", "ale_net", "ale_range"]
ALE_BINS = 10      # quantile bins of the accumulated local effect profile
FIT_COLUMNS = ["depth", "target", "pool_size", "network_size", "network", "r2_network", "r2_pool",
               "share_of_pool", "folds", "n"]


def _validate_blocks(blocks) -> tuple | None:
    """Normalize declared blocks to ``((name, (member, ...)), ...)``; ``None`` or empty means no blocks.

    A block is a named set of at least two distinct ordinary candidate predictors, disjoint from every other
    block. A singleton is rejected: declare that variable as an ordinary predictor instead.
    """
    if blocks is None:
        return None
    items = tuple(blocks.items()) if isinstance(blocks, dict) else tuple(blocks)
    if not items:
        return None
    out, seen_names, owner = [], set(), {}
    for item in items:
        try:
            name, members = item
        except (TypeError, ValueError):
            raise ValueError("blocks must be a mapping of block name to member names") from None
        if type(name) is not str or not name:
            raise ValueError(f"block name {name!r} must be a nonempty string")
        if name in seen_names:
            raise ValueError(f"duplicate block name {name!r}")
        seen_names.add(name)
        if isinstance(members, (str, bytes)) or not hasattr(members, "__iter__"):
            raise ValueError(f"block {name!r}: members must be a sequence of column names, not {members!r}")
        members = tuple(members)
        if any(type(m) is not str or not m for m in members):
            raise ValueError(f"block {name!r}: members must be nonempty column-name strings")
        if len(set(members)) != len(members):
            raise ValueError(f"block {name!r}: duplicate members")
        if len(members) < 2:
            raise ValueError(f"block {name!r}: a block needs at least two members; "
                             "declare a single variable as an ordinary predictor")
        for m in members:
            if m in owner:
                raise ValueError(f"blocks {owner[m]!r} and {name!r} overlap on {m!r}; blocks must be disjoint")
            owner[m] = name
        out.append((name, members))
    return tuple(out)


def _blocks_in(config, candidates) -> tuple:
    """Declared blocks that apply to ``candidates``; a block only partly inside them is an error."""
    applied = []
    for name, members in config.blocks or ():
        inside = [m for m in members if m in candidates]
        if inside and len(inside) != len(members):
            raise ValueError(f"block {name!r} is only partly among the candidates "
                             f"({sorted(set(members) - set(candidates))} missing); members are assessed together")
        if inside:
            applied.append((name, members))
    return tuple(applied)


@dataclass(frozen=True)
class ExploreConfig:
    """Settings for one discovery run (also exported as ``DiscoveryConfig``).

    Every field has a validated default; most analyses need none of them. Pass an
    instance as ``config=`` to ``discover``, ``analyze`` or any other workflow.
    Invalid values raise ``ValueError`` when the object is created.

    Attributes:
        folds: Number of cross-validation folds (at least 2). Each predictor is
            judged on how many of these folds it beats the noise bar.
        repeats: How many times the whole fold split is repeated (at least 1).
            More repeats make the fold tally steadier but multiply run time.
        keep: Share of folds a predictor must beat the noise bar in to be
            *kept* (solid link; it becomes a target at the next depth). Default 0.80.
        flag: Share of folds needed to be *flagged* (weak lead, dotted link;
            it does not become a target). Must satisfy ``0 < flag <= keep <= 1``.
            Default 0.40.
        noise_quantile: Quantile of the shuffled noise columns' values used as
            the noise bar, in (0, 1). Default 0.95.
        tuning_folds: Inner folds used to tune each learner's hyperparameters
            inside every training set (at least 2).
        dependence_pair: Absolute Spearman correlation at or above which two
            predictors count as correlated and are assessed as a possible
            shared group, in [0, 1]. Default 0.70.
        noise_groups: Number of size-matched sets of noise columns drawn as the
            reference for groups, interactions and blocks (at least 1).
        interactions: Whether to test pairwise interactions. They are reported
            but never promote a variable to the next depth.
        max_interaction_pairs: Most candidate pairs tested for interaction per
            target (0 or more).
        hide_below: Links whose median held-out R² lost is below this are
            marked hidden: not drawn and not promoted. ``None`` turns this off.
            Default 0.001.
        max_depth: Most layers to build, with the outcome at depth 0. ``None``
            (default) has no cap. Targets stopped by the cap are listed in
            ``result.truncation``.
        seed: Integer in [0, 2**32) that fixes the folds and noise columns, so
            a run can be reproduced.
        blocks: Optional a priori measurement blocks, as a mapping of block name
            to a list of two or more member variables, for example
            ``{"spillover": ["WFpos", "FWpos"]}``. Members are assessed jointly
            and stay separate variables. See "Declared blocks" in the method guide.
    """
    folds: int = 10
    repeats: int = 1
    keep: float = 0.80
    flag: float = 0.40
    noise_quantile: float = 0.95
    tuning_folds: int = 3
    dependence_pair: float = 0.70
    noise_groups: int = 10
    interactions: bool = True
    max_interaction_pairs: int = 100
    hide_below: float | None = 0.001
    max_depth: int | None = None
    seed: int = 0
    # Optional a priori measurement blocks, declared before analysis: {name: [member, ...]}. Stored as a
    # tuple of (name, members) pairs so the config stays hashable and JSON-serializable. See _validate_blocks.
    blocks: tuple | None = None

    def __post_init__(self):
        object.__setattr__(self, "blocks", _validate_blocks(self.blocks))
        if type(self.folds) is not int or self.folds < 2:
            raise ValueError("folds must be an integer of at least 2")
        if type(self.repeats) is not int or self.repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if not 0 < self.flag <= self.keep <= 1:
            raise ValueError("need 0 < flag <= keep <= 1")
        if not 0 < self.noise_quantile < 1:
            raise ValueError("noise_quantile must be in (0, 1)")
        if type(self.tuning_folds) is not int or self.tuning_folds < 2:
            raise ValueError("tuning_folds must be an integer of at least 2")
        if not 0 <= self.dependence_pair <= 1:
            raise ValueError("dependence_pair must be in [0, 1]")
        if type(self.noise_groups) is not int or self.noise_groups < 1:
            raise ValueError("noise_groups must be a positive integer")
        if type(self.max_interaction_pairs) is not int or self.max_interaction_pairs < 0:
            raise ValueError("max_interaction_pairs must be a nonnegative integer")
        if self.hide_below is not None and (isinstance(self.hide_below, bool)
                                            or not 0 <= self.hide_below < 1):
            raise ValueError("hide_below must be None or in [0, 1)")
        if self.max_depth is not None and (type(self.max_depth) is not int or self.max_depth < 1):
            raise ValueError("max_depth must be None or a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")


@dataclass(frozen=True)
class ExploreResult:
    """The outcome of one discovery run (also exported as ``DiscoveryResult``).

    Call ``summary()`` for a plain-text overview. The fields are pandas tables
    and dictionaries you can inspect or export:

    Attributes:
        nodes: One row per variable placed in the network: its ``depth`` and ``parents``.
        links: One row per relation: a single predictor, a shared group or an
            interaction, with its tier, fold tally and held-out R² lost.
        pairs: Classification of correlated predictor pairs.
        folds: Every fold-level contrast, for real and noise columns.
        bars: The noise bar for each target and contrast.
        stops: Why each target stopped expanding: ``NOTHING_KEPT``, ``NO_CANDIDATES``
            or ``MAX_DEPTH``.
        settings: The settings the run used, including outcome, engine, N and seed.
        fit: Network fit per target: held-out R² from its kept predictors and
            from its whole candidate pool.
        assessment_ids: Internal provenance for shared multi-outcome runs;
            empty for single runs.
        truncation: Filled only when ``max_depth`` stopped expansion with
            candidates still unassessed; empty otherwise.
        directions: Signed effect of each candidate for OLS and Elastic-Net
            (empty for other engines). It describes the fitted model and is not a
            tested or confirmed sign.
    """
    nodes: pd.DataFrame     # variable, depth, parents
    links: pd.DataFrame     # one row per unique, shared-group or interaction relation
    pairs: pd.DataFrame     # dependence-pair classes (C4)
    folds: pd.DataFrame     # every fold-level contrast, real and noise
    bars: pd.DataFrame      # noise bar per target and contrast
    stops: dict
    settings: dict
    fit: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=FIT_COLUMNS))
    # network fit per target evaluated during discovery: held-out R² from its kept predictors and whole pool
    # Call-local provenance: identical IDs identify one actual cached assessment.
    # Scalar discovery has no shared cache and leaves this mapping empty.
    assessment_ids: dict[tuple[int, str], str] = field(default_factory=dict)
    # Set only when ``max_depth`` ended expansion while candidates were still unassessed: the cap, the capped
    # frontier targets and the candidates they were not assessed against. Empty otherwise. It records an
    # unexecuted assessment, not a failed retention, and says nothing about deeper structure.
    truncation: dict = field(default_factory=dict)
    # Signed effect of every candidate in each target's full-pool model, for linear learners (OLS, Elastic-Net):
    # summarized over the training-fold fits of the discovery sample. Empty for learners without coefficients.
    # It is a description of the fitted model, not a tested or confirmed sign. See ``_summarize_directions``.
    directions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=DIRECTION_COLUMNS))

    def summary(self) -> str:
        """Plain-text overview of the settings and the kept and flagged links at each depth."""
        s = self.settings
        split = f"{s['folds']} folds" + (f" x {s['repeats']} repeats" if s.get("repeats", 1) > 1 else "")
        lines = [f"Outcome: {s['outcome']}  (engine {s['engine']}, N = {s['n']}, {split}; "
                 f"kept >= {s['keep']:.0%}, flagged >= {s['flag']:.0%} of folds above the "
                 f"{s['noise_quantile']:.0%} noise bar)"]
        if s.get("controls"):
            lines.append(f"Adjusted for (controls, in every model, not tested): {', '.join(s['controls'])}")
        if s.get("covariates"):
            lines.append(f"Covariates (in every model, tested, never targets): {', '.join(s['covariates'])}")
        shown = self.links[self.links.tier.isin(["kept", "flagged"])]
        for depth, group in shown.groupby("depth"):
            lines.append(f"Depth {depth}:")
            for _, r in group.iterrows():
                style = "solid " if r.tier == "kept" else "dotted"
                ratio = f", {r.r2_above_noise:+.4f} above noise"
                what = "R2 gained" if r.kind == "interaction" else "R2 lost"
                kind = f"declared block {r.block}, joint evidence only" if r.get("origin") == "declared" else r.kind
                lines.append(f"  [{style}] {r.source} -> {r.target}  ({kind}) passed {r.pass_rate:.0%}, "
                             f"{what} {r.r2_median:.4f}{ratio}")
        flagged_pairs = self.pairs[self.pairs.tier != "dropped"]
        if len(flagged_pairs):
            lines.append("Correlated pairs:")
            for _, r in flagged_pairs.iterrows():
                extra = f" ({r.screened_member} screened by {r.screened_by})" if isinstance(r.screened_member, str) else ""
                lines.append(f"  {r.a} ~ {r.b} -> {r.target}: {r.relation} in {r.rate:.0%} of folds "
                             f"[{r.tier}]{extra}")
        if shown.empty:
            lines.append("No link reached the flagged tier.")
        if len(self.fit):
            lines.append("Discovery network fit (cross-validated R2 from kept predictors and all candidates):")
            for _, r in self.fit.iterrows():
                share = f" ({r.share_of_pool:.0%} of the pool's)" if np.isfinite(r.share_of_pool) else ""
                lines.append(f"  {r.target}: R²_D = {r.r2_network:.3f} from {r.network_size} predictor(s), "
                             f"{r.r2_pool:.3f} from all {r.pool_size}{share}")
        if self.truncation:
            t = self.truncation
            lines.append(f"Depth limit: expansion stopped at max_depth = {t['max_depth']}. "
                         f"{len(t['frontier'])} target(s) at depth {t['depth']} ({', '.join(t['frontier'])}) "
                         f"were not assessed against {len(t['unassessed_pool'])} remaining candidate(s). "
                         "This is an unexecuted assessment, not a failed one: deeper links were not "
                         "searched for, so their absence is not evidence.")
        if self.settings.get("blocks"):
            lines.append("Declared blocks: " + "; ".join(f"{b} = {' + '.join(m)}"
                                                          for b, m in self.settings["blocks"].items())
                         + ". A kept block promotes its members together on its joint result; members' own "
                         "scores are diagnostics in links.csv, not individually supported links, and "
                         "blocks have no group-level confirmation.")
        in_block = self.links.block.notna() if "block" in self.links else pd.Series(False, index=self.links.index)
        hidden = int(((self.links.tier == "hidden") & ~in_block).sum()) if len(self.links) else 0
        if hidden:
            lines.append(f"Hidden: {hidden} relation(s) passed enough folds but have median R2 below "
                         f"{s['hide_below']} (hide_below).")
        return "\n".join(lines)


def tier(rate: float, keep: float, flag: float) -> str:
    eps = 1e-9  # so 8/10 counts as 80%
    if rate >= keep - eps:
        return "kept"
    if rate >= flag - eps:
        return "flagged"
    return "dropped"


def _predictor(engine, outcome: str, seed: int) -> Predictor:
    name = engine.engine_name if isinstance(engine, Predictor) else engine
    if name not in SUPPORTED_ENGINES + EXPERIMENTAL_ENGINES + BACKEND_ENGINES:
        raise ValueError(f"engine {name!r} is not validated for discovery mode; "
                         f"use one of {SUPPORTED_ENGINES}")
    if isinstance(engine, Predictor):
        return engine
    return make_predictor(engine, seed)


def _sub_seed(seed: int, *parts) -> int:
    text = "|".join(str(p) for p in (seed, *parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def _repeat_seed(seed: int, repeat: int) -> int:
    """Repeat 0 uses ``seed`` itself, so ``repeats=1`` is the original procedure."""
    return seed if repeat == 0 else _sub_seed(seed, "repeat", repeat)


def _fold_sets(n: int, config) -> tuple[np.ndarray, ...]:
    """One random split of the rows into ``folds`` per repeat."""
    sets = []
    for r in range(config.repeats):
        fold_ids = np.arange(n) % config.folds
        np.random.default_rng(_sub_seed(_repeat_seed(config.seed, r), "folds")).shuffle(fold_ids)
        sets.append(fold_ids)
    return tuple(sets)


def _validate_model_columns(data: pd.DataFrame, variables) -> None:
    missing = [v for v in variables if v not in data]
    if missing:
        raise ValueError(f"unknown columns: {missing}")
    for v in variables:
        if type(v) is not str or not v or v.startswith(NOISE_PREFIX) or "+" in v or "*" in v:
            raise ValueError(f"variable name {v!r} must be a string without '+', '*' or {NOISE_PREFIX!r}")
        s = data[v]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            raise ValueError(f"variable {v!r} must be numeric")
        if np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"variable {v!r} contains infinity")


def _assessment_data_context(data: pd.DataFrame, columns) -> tuple:
    """Create a call-local identity for the selected rows and model values."""
    columns = tuple(columns)
    frame = data.loc[:, list(columns)]
    row_hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype=np.uint64)
    fingerprint = hashlib.sha256(row_hashes.tobytes()).digest()
    return object(), len(frame), columns, fingerprint


def _fold_signature(fold_ids) -> tuple:
    fold_sets = (fold_ids,) if isinstance(fold_ids, np.ndarray) else tuple(fold_ids)
    return tuple(
        (np.asarray(folds).shape, np.asarray(folds).dtype.str,
         hashlib.sha256(np.ascontiguousarray(folds).tobytes()).digest())
        for folds in fold_sets
    )


def _assessment_cache_key(target, candidates, fold_ids, engine, config, depth,
                          controls, covariates, data_context) -> tuple:
    if isinstance(engine, Predictor):
        engine_key = (type(engine).__module__, type(engine).__qualname__, id(engine))
    else:
        engine_key = engine
    return (
        data_context,
        target,
        tuple(candidates),
        tuple(controls),
        tuple(covariates),
        depth,
        config.seed,
        tuple(asdict(config).items()),
        engine_key,
        _fold_signature(fold_ids),
    )


def _dependence(data: pd.DataFrame, candidates: tuple[str, ...], tau: float):
    """Candidate pairs with |Spearman| >= tau, and their connected components (size >= 2).

    Uses predictor columns only, never the target.
    """
    if len(candidates) < 2:
        return (), ()
    order = {c: i for i, c in enumerate(candidates)}
    edges = tuple(sorted(((*sorted((p.a, p.b), key=order.get), p.score)
                          for p in score_dependence(data[list(candidates)], candidates, tau_dep=tau)
                          if p.candidate), key=lambda e: (order[e[0]], order[e[1]])))
    parent = {c: c for c in candidates}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in edges:
        parent[root(a)] = root(b)
    groups = {}
    for c in candidates:
        groups.setdefault(root(c), []).append(c)
    components = tuple(sorted((tuple(sorted(g, key=order.get)) for g in groups.values() if len(g) > 1),
                              key=lambda g: order[g[0]]))
    return edges, components


def _risk(model: Predictor, params, Xtr, ytr, Xte, yte, columns) -> float:
    if not columns:
        return float(np.mean((yte - ytr.mean()) ** 2))
    m = model.clone()
    m.fit(Xtr[list(columns)], ytr, params)
    pred = np.asarray(m.predict(Xte[list(columns)]), dtype=float)
    if pred.shape != yte.shape or not np.isfinite(pred).all():
        raise ValueError("engine returned invalid held-out predictions")
    return float(np.mean((yte - pred) ** 2))


def _apply_bars(folds: pd.DataFrame, q: float) -> pd.DataFrame:
    folds = folds.copy()
    bars = folds[folds.noise].groupby("contrast").value.quantile(q, interpolation="linear")
    folds["bar"] = folds.contrast.map(bars)
    folds["passed"] = folds.value > folds.bar
    return folds


def _link(depth, target, kind, source, members, g, config, **extra):
    """One relation's tally.

    ``fold_tier`` comes from the fold pass rate alone. ``tier`` is final: a kept
    or flagged relation whose median R² is below ``hide_below`` becomes
    "hidden", is not drawn and promotes nothing.
    """
    rate = float(g.passed.mean())
    bar = float(g.bar.iloc[0])
    med = float(g.value.median())
    fold_tier = tier(rate, config.keep, config.flag)
    final = fold_tier
    if fold_tier != "dropped" and config.hide_below is not None and med < config.hide_below:
        final = "hidden"
    return dict(depth=depth, target=target, source=source, kind=kind, members=tuple(members),
                pass_rate=rate, fold_tier=fold_tier, tier=final, r2_median=med,
                r2_min=float(g.value.min()), r2_max=float(g.value.max()), noise_bar=bar,
                r2_above_noise=med - bar, x_noise=med / bar if bar >= RATIO_MIN_BAR else np.nan, **extra)


PAIR_COLUMNS = ["depth", "target", "a", "b", "spearman", "relation", "rate", "tier", "screened_member",
                "screened_by", "rate_both_proximal", "rate_partner_screening", "rate_shared_redundant"]


def _classify_pairs(folds, edges, depth, target, config):
    """Per-fold relation of each dependence pair, tallied across folds (C4).

    both_proximal: both pass unique. partner_screening: one passes unique and
    the other passes only broad (it is screened by the first).
    shared_redundant: neither passes unique but dropping both passes.
    """
    real = folds[~folds.noise]
    passed = {(r.contrast, r.source, r.fold): bool(r.passed) for r in real.itertuples()}
    n_folds = config.folds * config.repeats   # pooled over repeats
    rows = []
    for a, b, score in edges:
        counts = {"both_proximal": 0, "partner_screening": 0, "shared_redundant": 0}
        screened = {}
        for k in range(n_folds):
            ua, ub = passed[("unique", a, k)], passed[("unique", b, k)]
            ba, bb = passed[("broad", a, k)], passed[("broad", b, k)]
            if ua and ub:
                counts["both_proximal"] += 1
            elif (ua and bb) or (ub and ba):
                counts["partner_screening"] += 1
                member, by = (b, a) if ua else (a, b)
                screened[(member, by)] = screened.get((member, by), 0) + 1
            elif not ua and not ub and passed[("pair", f"{a}+{b}", k)]:
                counts["shared_redundant"] += 1
        order = list(counts)
        relation = max(order, key=lambda r: (counts[r], -order.index(r)))
        rate = counts[relation] / n_folds
        member, by = max(screened, key=screened.get) if relation == "partner_screening" and screened \
            else (None, None)
        rows.append(dict(depth=depth, target=target, a=a, b=b, spearman=score,
                         relation=relation if rate > 0 else "none", rate=rate,
                         tier=tier(rate, config.keep, config.flag) if rate > 0 else "dropped",
                         screened_member=member, screened_by=by,
                         **{f"rate_{r}": c / n_folds for r, c in counts.items()}))
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def _pair_features(xa, xb, train, knots=3):
    """Centered product plus the spline tensor block with the pair's own curves projected out.

    Everything is fitted on the training rows only. Entirely missing training
    columns are filled with zero, matching the engines' empty-column policy.
    """
    from sklearn.preprocessing import SplineTransformer

    def spline(x):
        training = x[train]
        median = np.nanmedian(training) if not np.isnan(training).all() else 0.0
        x = np.where(np.isnan(x), median, x)
        st = SplineTransformer(n_knots=knots, degree=3, knots="quantile", extrapolation="linear",
                               include_bias=False).fit(x[train][:, None])
        z = (x - x[train].mean()) / (x[train].std() or 1.0)
        return st.transform(x[:, None]), z

    A, za = spline(xa)
    B, zb = spline(xb)
    tensor = (A[:, :, None] * B[:, None, :]).reshape(len(xa), -1)
    marginal = np.column_stack([np.ones(len(xa)), A, B])
    projection = np.linalg.lstsq(marginal[train], tensor[train], rcond=None)[0]
    return np.column_stack([za * zb, tensor - marginal @ projection])


def _interactions(Xo, yo, fold_o, active, candidates, noise_of, depth, target, config):
    """Held-out R² gained by a pair's joint term over an additive spline model (C5).

    Engine-independent. In each fold an additive spline ridge model of all
    candidates and noise columns is tuned on the training folds. For each pair,
    a ridge model of its joint term (centered product plus the spline tensor
    with the pair's own curves projected out, with its own cross-validated
    penalty) is fitted to that model's training residuals. The gain is the
    drop in held-out error relative to the mean-only model.

    Real pairs are each kept or flagged source with every other candidate, so
    an interaction partner needs no main effect of its own. Each real pair
    (a, b) has one noise comparator, (a, noise b) or (noise a, b) at random,
    and these are pooled across folds for the bar. Returns fold rows and the
    member tuple of each real pair.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from opennet.pair_validation import PairValidationConfig, _tune
    real = []
    for a in active:
        for c in candidates:
            pair = tuple(sorted((a, c), key=candidates.index))
            if c != a and pair not in real:
                real.append(pair)
    real = tuple(real[:config.max_interaction_pairs])
    if not real:
        return pd.DataFrame(), {}
    flip = np.random.default_rng(_sub_seed(config.seed, "pair-noise", depth, target)).random(len(real)) < .5
    fake = tuple((a, noise_of[b]) if f else (noise_of[a], b) for (a, b), f in zip(real, flip))
    alphas = np.logspace(-2, 4, 13)
    rows = []
    for k in range(config.folds):
        train, test = fold_o != k, fold_o == k
        pv = PairValidationConfig(seed=_sub_seed(config.seed, "pairs", depth, target, k))
        base, _, _ = _tune(Xo[train], yo[train], None, pv)
        fitted = base.predict(Xo)
        res_tr, res_te = yo[train] - fitted[train], yo[test] - fitted[test]
        ref_mse = float(np.mean((yo[test] - yo[train].mean()) ** 2))
        inner = KFold(3, shuffle=True, random_state=_sub_seed(config.seed, "pair-ridge", depth, target, k))
        for i, (ma, mb) in enumerate(real + fake):
            F = _pair_features(Xo[ma].to_numpy(dtype=float), Xo[mb].to_numpy(dtype=float), train)
            scale = StandardScaler().fit(F[train])
            ridge = RidgeCV(alphas=alphas, cv=inner).fit(scale.transform(F[train]), res_tr)
            pred = ridge.predict(scale.transform(F[test]))
            gain = (float(np.mean(res_te ** 2)) - float(np.mean((res_te - pred) ** 2))) / ref_mse
            rows.append(dict(depth=depth, target=target, fold=k, contrast="interaction",
                             source="*".join(m.removeprefix(NOISE_PREFIX) for m in (ma, mb)),
                             noise=i >= len(real), value=gain))
    return pd.DataFrame(rows), {"*".join(p): p for p in real}


def _local_effects(predict, frame: pd.DataFrame, column: str, bins: int = ALE_BINS):
    """Bin-by-bin accumulated local effect of one column: the mean prediction change across each quantile bin.

    Every row is moved from the lower to the upper edge of its own bin with the other columns held at its own
    values, so only combinations of values that occur in the data are used (unlike a partial dependence curve).
    Returns the per-bin changes (outcome units), or None when the column has too few distinct values.
    """
    x = frame[column].to_numpy(dtype=float)
    valid = ~np.isnan(x)
    if valid.sum() < 2 * bins:
        return None
    edges = np.unique(np.quantile(x[valid], np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    index = np.clip(np.searchsorted(edges, x[valid], side="right") - 1, 0, len(edges) - 2)
    rows = frame[valid].reset_index(drop=True)
    lower, upper = rows.copy(), rows.copy()
    lower[column], upper[column] = edges[index], edges[index + 1]
    both = np.asarray(predict(pd.concat([lower, upper], ignore_index=True)), dtype=float)
    delta = both[len(rows):] - both[:len(rows)]
    counts = np.bincount(index, minlength=len(edges) - 1)
    sums = np.bincount(index, weights=delta, minlength=len(edges) - 1)
    return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


def _profile_rows(model, frame: pd.DataFrame, candidates, noise_columns, quantile: float, depth: int, target: str,
                  repeat: int, fold: int) -> list:
    """Direction rows from the average local effect profile of each candidate in a fitted model.

    The profile is evaluated on this fold's training rows. The reference is the package's own: the permuted noise
    columns of the same fitted model. A candidate whose profile moves no more than the ``quantile`` of the noise
    columns' movement is "flat" (sign 0). Otherwise a rise (a climb from one point of the profile to a later one)
    or a fall counts when it exceeds that same noise range: only rising is "increasing" (+1), only falling
    "decreasing" (-1), both "mixed" (9). A small dip inside a long climb is therefore not a fall.
    The profile averages over interactions with other columns, so it does not separate them.
    """
    noise = [e for e in (_local_effects(model.predict, frame, c) for c in noise_columns) if e is not None]
    range_bar = (float(np.quantile([np.ptp(np.concatenate([[0.0], np.cumsum(e)])) for e in noise], quantile))
                 if noise else 0.0)
    rows = []
    for c in candidates:
        effects = _local_effects(model.predict, frame, c)
        if effects is None:
            continue
        path = np.concatenate([[0.0], np.cumsum(effects)])
        spread = float(path.max() - path.min())
        # a rise (or fall) is real when the profile climbs (or drops) from some point to a later one by more than
        # a permuted noise column's whole range ever moves; a small dip inside a long climb is not a fall
        rise = max(float((path[j] - path[:j]).max()) for j in range(1, len(path)))
        fall = max(float((path[:j] - path[j]).max()) for j in range(1, len(path)))
        up, down = rise > range_bar, fall > range_bar
        sign = 9 if (up and down) else 1 if up else -1 if down else 0
        rows.append(dict(depth=depth, target=target, source=c, repeat=repeat, fold=fold, coef_std=np.nan,
                         coef=np.nan, sign=sign, basis="ale", real=sign != 0, ale_net=float(path[-1]),
                         ale_range=spread))
    return rows


def _summarize_directions(rows: list, model: str) -> pd.DataFrame:
    """One row per (depth, target, candidate): the signed effect over the training-fold fits.

    For linear learners (``basis`` "coefficient"), ``coef_std`` is the median standardized coefficient (outcome
    units per SD of the predictor: the predictor is scaled, the outcome is not) and ``coef`` the median per original
    unit; the min and max show the spread over folds. ``beta`` is the fully standardized coefficient, the
    predictor-scaled one divided by the SD of the target in that training fold (median over fits); it is empty
    when that SD is zero. For other learners (``basis`` "ale") the sign comes from the average local effect profile of each fit
    (see ``_profile_rows``): ``ale_net`` is the median net change of the profile across the range of the predictor
    and ``ale_range`` the median distance between its highest and lowest points, in outcome units.
    A fit whose effect lies within what the permuted noise columns of the same fit show (``real`` False) abstains:
    it is counted in ``n_noise`` and neither supports nor opposes a sign, so one fold that wobbles across zero does
    not undo the others. ``direction`` is then taken over the remaining fits: "positive" or "negative" when every
    real fit has that sign, "mixed" when real fits disagree or a profile rises and falls beyond noise, and "zero"
    when no more than half of the fits show a real effect (a sign backed by a minority of folds is not shown). ``agreement`` is the share of real fits
    with the majority sign. Nothing here is a test.
    """
    if not rows:
        return pd.DataFrame(columns=DIRECTION_COLUMNS)
    frame = pd.DataFrame(rows)
    if "sign" not in frame:
        frame["sign"] = np.sign(frame.coef_std).astype(int)
    for column in ("coef_std", "coef", "beta", "ale_net", "ale_range"):
        if column not in frame:
            frame[column] = np.nan
    if "basis" not in frame:
        frame["basis"] = "coefficient"
    if "real" not in frame:
        frame["real"] = frame.sign != 0
    out = []
    for (depth, target, source), g in frame.groupby(["depth", "target", "source"], sort=False):
        n = len(g)
        real = g["real"].to_numpy(dtype=bool) & (g.sign.to_numpy() != 0)
        sign = np.where(real, g.sign.to_numpy(), 0)
        positive, negative, mixed = int((sign == 1).sum()), int((sign == -1).sum()), int((sign == 9).sum())
        noise = n - int(real.sum())
        n_real = n - noise
        if n_real * 2 <= n:
            direction = "zero"             # no sign has a real effect in most folds: nothing stable to show
        elif mixed or (positive and negative):
            direction = "mixed"            # real fits disagree, or a profile rises and falls beyond noise
        else:
            direction = "positive" if positive else "negative"

        def middle(column, how):
            values = g[column].to_numpy(dtype=float)
            return float(how(values)) if np.isfinite(values).any() else np.nan

        out.append(dict(depth=depth, target=target, source=source, model=model, n_fits=n,
                        coef_std=middle("coef_std", np.nanmedian), coef_std_min=middle("coef_std", np.nanmin),
                        coef_std_max=middle("coef_std", np.nanmax), coef=middle("coef", np.nanmedian),
                        beta=middle("beta", np.nanmedian), n_positive=positive, n_negative=negative, n_noise=noise,
                        agreement=(max(positive, negative) / n_real if direction != "zero" else np.nan), direction=direction, basis=g.basis.iloc[0],
                        ale_net=middle("ale_net", np.nanmedian), ale_range=middle("ale_range", np.nanmedian)))
    return pd.DataFrame(out, columns=DIRECTION_COLUMNS)


def network_fit(data: pd.DataFrame, target: str, pool: tuple[str, ...], network: tuple[str, ...],
                fold_ids, engine, config: ExploreConfig, depth: int = 1, controls=()) -> dict:
    """Held-out R² of ``target`` from its network predictors and from its whole pool.

    The predictive counterpart of a fit index ("node predictability"). The
    same folds as discovery are used. In each fold the engine is tuned
    once on the whole pool (without noise columns), and both models reuse those
    settings, as the contrasts do. R² is relative to the training mean, and
    averaged over all folds (and repeats). With no network predictors, the
    network R² is 0. ``controls`` are included in both models (and in neither
    count): the R²s are then from the predictors together with the controls.
    """
    fold_sets = (fold_ids,) if isinstance(fold_ids, np.ndarray) else tuple(fold_ids)
    controls = tuple(controls)
    pool, network = tuple(pool), tuple(c for c in pool if c in set(network))
    X = data[list(pool + controls)].astype(float).reset_index(drop=True)
    y = data[target].to_numpy(dtype=float, na_value=np.nan)
    observed = ~np.isnan(y)
    r2 = {"network": [], "pool": []}
    for r, fold_r in enumerate(fold_sets):
        seed = _repeat_seed(config.seed, r)
        model = _predictor(engine, target, seed)
        for k in range(config.folds):
            train, test = observed & (fold_r != k), observed & (fold_r == k)
            Xtr, Xte = X[train].reset_index(drop=True), X[test].reset_index(drop=True)
            ytr, yte = y[train], y[test]
            inner = KFold(config.tuning_folds, shuffle=True, random_state=_sub_seed(seed, "fit", depth, target, k))
            params = dict(model.clone().tune(Xtr, ytr, inner, "mse"))
            base = _risk(model, params, Xtr, ytr, Xte, yte, ())
            for name, cols in (("network", network), ("pool", pool)):
                r2[name].append(1 - _risk(model, params, Xtr, ytr, Xte, yte, cols + controls) / base)
    net, full = float(np.mean(r2["network"])), float(np.mean(r2["pool"]))
    return dict(depth=depth, target=target, pool_size=len(pool), network_size=len(network),
                network=network, r2_network=net, r2_pool=full,
                share_of_pool=net / full if full > 0 else np.nan, folds=len(r2["pool"]),
                n=int(observed.sum()))


def assess_target(data: pd.DataFrame, target: str, candidates: tuple[str, ...], fold_ids,
                  engine, config: ExploreConfig, depth: int = 1, controls=(), directions: list | None = None):
    """Fold-level contrasts, links and pair classes for one target.

    ``controls`` are in every model but are never left out, tested or given a
    noise copy: every contrast is then "beyond the controls". The broad
    contrast becomes the R² a column adds to the controls alone.

    ``fold_ids`` is one array of fold numbers, or one per repeat. Each repeat
    has its own noise columns and seeds; the folds of all repeats are pooled
    (repeat r's fold k is numbered r * folds + k). Returns (folds, links, pairs).

    When ``directions`` is a list and the learner is linear, the signed coefficient of every candidate in the
    full-pool model (candidates and controls, no noise columns) fitted on each training fold, with the fold's
    tuned settings, is appended to it, one dict per candidate and fold.
    """
    candidates, controls = tuple(candidates), tuple(controls)
    if not candidates or target in candidates:
        raise ValueError("candidates must be nonempty and exclude the target")
    if target in controls or set(controls) & set(candidates):
        raise ValueError("controls must exclude the target and the candidates")
    fold_sets = (fold_ids,) if isinstance(fold_ids, np.ndarray) else tuple(fold_ids)
    if len(fold_sets) != config.repeats:
        raise ValueError("need one fold assignment per repeat")
    noise_of = {c: f"{NOISE_PREFIX}{c}" for c in candidates}
    blocks = _blocks_in(config, candidates)
    in_block = {m for _, members in blocks for m in members}
    # Declared blocks take precedence: their members are left out of automatic grouping, which applies to the
    # remaining ungrouped candidates only.
    edges, groups = _dependence(data, tuple(c for c in candidates if c not in in_block),
                                config.dependence_pair)
    y = data[target].to_numpy(dtype=float, na_value=np.nan)
    observed = ~np.isnan(y)

    rows, designs = [], []
    for r, fold_r in enumerate(fold_sets):
        cfg = replace(config, seed=_repeat_seed(config.seed, r))
        model = _predictor(engine, target, cfg.seed)
        rng = np.random.default_rng(_sub_seed(cfg.seed, "noise", depth, target))
        noise = {noise_of[c]: rng.permutation(data[c].to_numpy(dtype=float, na_value=np.nan))
                 for c in candidates}
        X = pd.concat([data[list(candidates)].astype(float).reset_index(drop=True),
                       pd.DataFrame(noise)] + ([data[list(controls)].astype(float).reset_index(drop=True)]
                                               if controls else []), axis=1)
        noise_cols = tuple(noise)
        columns = candidates + noise_cols            # tested
        model_cols = columns + controls              # in every model
        group_rng = np.random.default_rng(_sub_seed(cfg.seed, "groups", depth, target))
        noise_sets = {m: [tuple(sorted(group_rng.choice(len(noise_cols), m, replace=False)))
                          for _ in range(config.noise_groups)]
                      for m in sorted({len(g) for g in groups} | {len(b) for _, b in blocks})}
        pair_sets = [tuple(sorted(group_rng.choice(len(noise_cols), 2, replace=False)))
                     for _ in range(config.noise_groups)] if edges else []
        designs.append((cfg, X, fold_r))

        for k in range(config.folds):
            train = observed & (fold_r != k)
            test = observed & (fold_r == k)
            if train.sum() < config.tuning_folds * 2 or test.sum() < 1:
                raise ValueError(f"target {target!r}: fold {k} has too few observed rows")
            Xtr, Xte = X[train].reset_index(drop=True), X[test].reset_index(drop=True)
            ytr, yte = y[train], y[test]
            tuner = model.clone()
            inner = KFold(config.tuning_folds, shuffle=True, random_state=_sub_seed(cfg.seed, "tune", k))
            params = dict(tuner.tune(Xtr[list(model_cols)], ytr, inner, "mse"))
            base = _risk(model, params, Xtr, ytr, Xte, yte, ())
            full = _risk(model, params, Xtr, ytr, Xte, yte, model_cols)
            floor = _risk(model, params, Xtr, ytr, Xte, yte, controls) if controls else base
            if base <= 0:
                raise ValueError(f"target {target!r} is constant in held-out fold {k}")
            fold = r * config.folds + k
            if directions is not None and getattr(model, "supports_coefficients", False):
                # the permuted noise columns ride along in the refit: their coefficients are what chance looks
                # like in this fold, so a candidate coefficient inside that range is no evidence of a sign
                refit = model.clone().fit(Xtr[list(model_cols)], ytr, params)
                standardized, raw = refit.coefficients()
                n_c = len(candidates)
                chance = np.abs(standardized[n_c:n_c + len(noise_cols)])
                bar = float(np.quantile(chance, config.noise_quantile)) if len(chance) else 0.0
                y_sd = float(np.std(ytr, ddof=1))
                for i, c in enumerate(candidates):
                    directions.append(dict(depth=depth, target=target, source=c, repeat=r, fold=fold,
                                           coef_std=float(standardized[i]), coef=float(raw[i]),
                                           beta=float(standardized[i]) / y_sd if y_sd > 0 else np.nan,
                                           sign=int(np.sign(standardized[i])), basis="coefficient",
                                           real=bool(abs(standardized[i]) > bar)))
            elif directions is not None:
                # no coefficients (e.g. LightGBM): the average local effect profile of each candidate in the
                # fitted full model, with the model's own permuted noise columns as the reference
                refit = model.clone().fit(Xtr[list(model_cols)], ytr, params)
                directions.extend(_profile_rows(refit, Xtr[list(model_cols)].reset_index(drop=True), candidates,
                                                noise_cols, config.noise_quantile, depth, target, r, fold))

            def add(contrast, source, value, is_noise):
                rows.append(dict(depth=depth, target=target, repeat=r, fold=fold, contrast=contrast,
                                 source=source, noise=is_noise, value=value))

            def lost(drop):
                kept = tuple(x for x in model_cols if x not in drop)
                return (_risk(model, params, Xtr, ytr, Xte, yte, kept) - full) / base

            for c in columns:
                alone = _risk(model, params, Xtr, ytr, Xte, yte, controls + (c,))
                name = c.removeprefix(NOISE_PREFIX)
                add("unique", name, lost({c}), c in noise)
                add("broad", name, (floor - alone) / base, c in noise)
            for a, b, _ in edges:
                add("pair", f"{a}+{b}", lost({a, b}), False)
            for i, idx in enumerate(pair_sets):
                add("pair", f"noise-set-{i}", lost({noise_cols[j] for j in idx}), True)
            for g in groups:
                add(f"group{len(g)}", "+".join(g), lost(set(g)), False)
            for _, g in blocks:                       # joint removal of every member, size-matched noise sets
                add(f"group{len(g)}", "+".join(g), lost(set(g)), False)
            for m, sets in noise_sets.items():
                for i, idx in enumerate(sets):
                    add(f"group{m}", f"noise-set-{i}", lost({noise_cols[j] for j in idx}), True)

    folds = _apply_bars(pd.DataFrame(rows), config.noise_quantile)
    real = folds[~folds.noise]
    links = []
    for c in candidates:
        g = real[(real.contrast == "unique") & (real.source == c)]
        b = real[(real.contrast == "broad") & (real.source == c)]
        links.append(_link(depth, target, "unique", c, (c,), g, config,
                           broad_pass_rate=float(b.passed.mean()), broad_r2_median=float(b.value.median())))
    for grp in groups:
        source = "+".join(grp)
        g = real[(real.contrast == f"group{len(grp)}") & (real.source == source)]
        links.append(_link(depth, target, "shared", source, grp, g, config))
    for name, grp in blocks:
        source = "+".join(grp)
        g = real[(real.contrast == f"group{len(grp)}") & (real.source == source)]
        links.append(_link(depth, target, "shared", source, grp, g, config, block=name, origin="declared"))
    if blocks:
        # Members keep their individual scores as diagnostics (fold_tier, r2_median, ...), but the block's
        # joint result alone governs promotion: a member's own tier is not used to place it.
        owner = {m: name for name, members in blocks for m in members}
        for link in links:
            if link["kind"] == "unique" and link["source"] in owner:
                link["block"] = owner[link["source"]]
                if link["fold_tier"] != "dropped":
                    link["tier"] = "hidden"
    pairs = _classify_pairs(folds, edges, depth, target, config)

    if config.interactions:
        active = {l["source"] for l in links if l["kind"] == "unique" and l["fold_tier"] != "dropped"}
        for l in links:
            if l["kind"] == "shared" and l["fold_tier"] != "dropped":
                active.update(l["members"])
        parts, members = [], {}
        for r, (cfg, X, fold_r) in enumerate(designs):
            part, members = _interactions(X[observed].reset_index(drop=True), y[observed], fold_r[observed],
                                          [c for c in candidates if c in active], candidates, noise_of,
                                          depth, target, cfg)
            if len(part):
                part.insert(2, "repeat", r)
                part["fold"] += r * config.folds
                parts.append(part)
        if parts:
            inter = _apply_bars(pd.concat(parts, ignore_index=True), config.noise_quantile)
            folds = pd.concat([folds, inter], ignore_index=True)
            for source, pair in members.items():
                g = inter[~inter.noise & (inter.source == source)]
                links.append(_link(depth, target, "interaction", source, pair, g, config))
    return folds, pd.DataFrame(links), pairs


def _explore_core(data: pd.DataFrame, outcome: str, predictors=None, engine="ols",
                  config: ExploreConfig | None = None, controls=None, covariates=None,
                  *, fold_ids=None, assessment_cache=None, data_context=None) -> ExploreResult:
    """Build one discovery network, optionally using a batch fold plan/cache."""
    config = config or ExploreConfig()
    if (engine.engine_name if isinstance(engine, Predictor) else engine) in EXPERIMENTAL_ENGINES + BACKEND_ENGINES:
        warnings.warn(f"engine {engine!r} is experimental: it has not passed the validation study, "
                      "so its links are not yet known to be reliable", UserWarning, stacklevel=3)
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    controls = tuple(controls or ())
    covariates = tuple(covariates or ())
    fixed = controls + covariates
    if outcome in fixed or len(set(fixed)) != len(fixed):
        raise ValueError("controls and covariates must be distinct, not overlap and exclude the outcome")
    if predictors is None:
        predictors = tuple(c for c in data.columns if c != outcome and c not in fixed)
    predictors = tuple(predictors)
    if outcome in predictors or len(set(predictors)) != len(predictors):
        raise ValueError("predictors must be distinct and exclude the outcome")
    if not predictors and not covariates:
        raise ValueError("at least one predictor or covariate is required")
    if set(predictors) & set(fixed):
        raise ValueError("a variable cannot be both a predictor and a control or covariate")
    for name, members in config.blocks or ():
        bad = [m for m in members if m not in predictors]
        if bad:
            raise ValueError(f"block {name!r}: {bad} must be candidate predictors (not the outcome, a control, "
                             "a covariate or outside the predictor list)")
    variables = (outcome, *predictors, *covariates, *controls)
    _validate_model_columns(data, variables)
    data = data[list(variables)].reset_index(drop=True)
    if data[outcome].isna().any():
        raise ValueError("the outcome must have no missing values")
    n = len(data)
    if n < config.folds * config.tuning_folds * 2:
        raise ValueError(f"N = {n} is too small for {config.folds} folds")
    if fold_ids is None:
        fold_ids = _fold_sets(n, config)
    else:
        fold_ids = (fold_ids,) if isinstance(fold_ids, np.ndarray) else tuple(fold_ids)
        if len(fold_ids) != config.repeats or any(np.asarray(f).shape != (n,) for f in fold_ids):
            raise ValueError("fold_ids must contain one length-N assignment per repeat")
    if assessment_cache is not None and data_context is None:
        data_context = _assessment_data_context(data, variables)

    depths, parents, stops = {outcome: 0}, {}, {}
    assessment_ids = {}
    all_folds, all_links, all_pairs, all_fit, all_directions = [], [], [], [], []
    frontier, depth = (outcome,), 0
    truncation = {}
    while frontier:
        pool = tuple(v for v in predictors if v not in depths)
        tested = pool + covariates                  # covariates: in every pool, never targets
        if config.max_depth is not None and depth >= config.max_depth:
            stops.update((t, "MAX_DEPTH") for t in frontier)
            if tested:                              # a cap that coincides with an empty pool truncated nothing
                truncation = dict(max_depth=config.max_depth, depth=depth, frontier=list(frontier),
                                  unassessed_pool=list(tested))
            break
        if not tested:
            stops.update((t, "NO_CANDIDATES") for t in frontier)
            break
        depth += 1
        next_parents = {}
        for target in frontier:
            fits = []
            if assessment_cache is None:
                assessment = assess_target(data, target, tested, fold_ids, engine, config, depth, controls,
                                           directions=fits)
            else:
                key = _assessment_cache_key(
                    target, tested, fold_ids, engine, config, depth, controls, covariates, data_context,
                )
                cached = assessment_cache.get(key)
                if cached is None:
                    assessment = assess_target(data, target, tested, fold_ids, engine, config, depth, controls,
                                               directions=fits)
                    cached = (uuid4().hex, tuple(frame.copy(deep=True) for frame in assessment), tuple(fits))
                    assessment_cache[key] = cached
                else:
                    assessment = tuple(frame.copy(deep=True) for frame in cached[1])
                    fits = list(cached[2])
                assessment_ids[(depth, target)] = cached[0]
            all_directions.extend(fits)
            folds, links, pairs = assessment
            kept_alone = set(links.source[(links.kind == "unique") & (links.tier == "kept")])
            # Only automatic groups are suppressed by a kept member; a declared block is judged jointly.
            declared = links.origin.eq("declared") if "origin" in links else pd.Series(False, index=links.index)
            redundant = (links.kind == "shared") & ~declared & links.members.map(
                lambda m: bool(set(m) & kept_alone))
            links = links[~redundant]
            all_folds.append(folds)
            all_links.append(links)
            all_pairs.append(pairs)
            kept = set()
            for _, r in links[(links.tier == "kept") & (links.kind != "interaction")].iterrows():
                kept.update(r.members)
            promoted = kept - set(covariates)
            all_fit.append(network_fit(data, target, tested, tuple(kept), fold_ids, engine, config, depth,
                                       controls))
            if not promoted:
                stops[target] = "NOTHING_KEPT"
            for v in promoted:
                next_parents.setdefault(v, set()).add(target)
        frontier = tuple(v for v in predictors if v in next_parents)
        for v in frontier:
            depths[v] = depth
            parents[v] = tuple(sorted(next_parents[v]))

    nodes = pd.DataFrame([dict(variable=v, depth=d, parents=parents.get(v, ())) for v, d in depths.items()])
    links = pd.concat(all_links, ignore_index=True) if all_links else pd.DataFrame()
    all_pairs = [p for p in all_pairs if len(p)]
    pairs = pd.concat(all_pairs, ignore_index=True) if all_pairs else pd.DataFrame(columns=PAIR_COLUMNS)
    folds = pd.concat(all_folds, ignore_index=True) if all_folds else pd.DataFrame()
    bars = (folds[folds.noise].groupby(["depth", "target", "contrast"]).bar.first().reset_index()
            if len(folds) else pd.DataFrame())
    name = engine.engine_name if isinstance(engine, Predictor) else engine
    settings = dict(outcome=outcome, engine=name, n=n, **asdict(config))
    if not config.blocks:
        settings.pop("blocks")                      # no-block settings stay exactly as before
    else:
        settings["blocks"] = {b: list(m) for b, m in config.blocks}
    if controls or covariates:
        settings.update(controls=list(controls), covariates=list(covariates))
    fit = pd.DataFrame(all_fit, columns=FIT_COLUMNS)
    directions = _summarize_directions(all_directions, name)
    return ExploreResult(nodes, links, pairs, folds, bars, stops, settings, fit, assessment_ids, truncation,
                         directions)


def explore(data: pd.DataFrame, outcome: str, predictors=None, engine="ols",
            config: ExploreConfig | None = None, controls=None, covariates=None) -> ExploreResult:
    """Build the discovery network for ``outcome``, one depth at a time.

    Depth 1 finds the predictors that beat the noise bar for the outcome; each
    kept predictor then becomes a target at the next depth, drawing on the
    variables not yet placed. A dependence group counts only when none of its
    members is kept by itself; a kept group promotes all of its members.
    Interactions are reported but promote nothing.

    Args:
        data: Observations as a pandas DataFrame, one row each. The outcome
            must be numeric and complete.
        outcome: Column name of the outcome (depth 0).
        predictors: Candidate predictor columns, or ``None`` to use every
            other eligible column.
        engine: Learner: ``"ols"`` (default), ``"elastic_net"`` or ``"lightgbm"``.
        config: A ``DiscoveryConfig`` with folds, thresholds, depth cap and
            seed. ``None`` uses the defaults.
        controls: Variables adjusted for in every model but never tested,
            drawn or used as targets.
        covariates: Variables adjusted for and also tested and drawn, but never
            used as targets.

    Returns:
        An ``ExploreResult`` (``DiscoveryResult``) holding the network tables.
    """
    return _explore_core(data, outcome, predictors, engine, config, controls, covariates)


def _explore_with_shared_context(data: pd.DataFrame, outcome: str, predictors, engine,
                                config: ExploreConfig, controls, covariates, fold_ids,
                                assessment_cache, data_context) -> ExploreResult:
    """Batch-only discovery entry point with shared folds and a call-local cache."""
    return _explore_core(
        data, outcome, predictors, engine, config, controls, covariates,
        fold_ids=fold_ids, assessment_cache=assessment_cache, data_context=data_context,
    )
