"""Tables and graph for discovery-mode results (C3, C6).

``write_explore`` saves the result tables, settings, a text summary and the
network graph. ``plot_explore`` draws the graph as a radial tree:

- the outcome in the centre, each depth on a wider ring, and every target's
  predictors fanning outwards from it;
- circular nodes, with edges drawn centre to centre behind them and an
  arrowhead at the rim of the variable being predicted;
- solid edges for kept links and dashed edges for flagged links, with widths
  scaled by held-out R² lost and labelled with it (a check mark when the link
  was confirmed on new data);
- around each target evaluated during discovery, a ring filled in proportion
  to its network fit: held-out R² from its kept predictors (and, with
  confirmation, ``R² (D/C): D / C`` as text);
- shared (substitute) groups as a blue band joining their members, with one
  edge to the target;
- interactions as a fork: solid orange lines from the two predictors meet in a
  small diamond, labelled with the pair ("F·N7"), and one edge runs on to the
  target. Only that last edge is solid (kept) or dashed (flagged), because the
  pairing itself is not uncertain;
- predictors that are only flagged, and never kept, as grey dashed nodes;
- covariates (``explore(covariates=...)``) as tan nodes: in every model, tested,
  never targets. Controls (``controls=...``) are not drawn; the footnote lists
  them.

Display settings live in ``GraphStyle``: node size, edge thickness, label size,
spacing between nodes (more compact or more spread out), which flagged edges and
nodes to show, edge labels and resolution. Pass a style, or the same settings as
keywords: ``plot_explore(result, "g.png", spacing=.8, node_size=1.2)``.

Relations hidden by ``hide_below`` are left out of the graph but stay in the
tables. Flagged interactions are also left out by default
(``show_flagged_interactions``): in the validation study they were mostly
false. They stay in the tables.

An arrow means "this variable predicts that one on held-out data, beyond the
target's other candidates". It shows the direction of prediction in the
analysis, not of causation (reversed arrows can be predictive too), and it is
not a partial correlation.
"""
from __future__ import annotations

import json
import hashlib
import math
import re
import shutil
import stat
import tempfile
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from opennet.explore import ExploreResult

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from opennet.multi_outcome import MultiOutcomeResult


def write_explore(result: ExploreResult, out_dir, *, plot: bool = True,
                  confirmation: pd.DataFrame | None = None,
                  confirmation_fit: pd.DataFrame | None = None,
                  style: "GraphStyle | None" = None, **settings) -> Path:
    """Save the tables, settings, summary and graph.

    ``style`` and ``settings`` (``GraphStyle`` fields such as ``spacing`` or
    ``show_flagged``) control the graph; see ``plot_explore``.

    With ``confirmation`` (from ``opennet.confirm.confirm``), also save it as
    ``confirmation.csv`` and mark confirmed links in the graph. With
    ``confirmation_fit`` (from ``opennet.confirm.confirmation_fit``), save it as
    ``confirmation-fit.csv`` and show it with each target's network fit.

    Reusing a directory replaces generated files and removes optional artifacts
    absent from this export. Unrelated files are preserved. Preparation happens
    before publication; ordinary publication failures restore prior files.
    """
    return _write_export(result, out_dir, plot=plot, confirmation=confirmation,
                         confirmation_fit=confirmation_fit, style=style, graph_settings=settings)


def write_split(split, out_dir, *, plot: bool = True, style: "GraphStyle | None" = None, **settings) -> Path:
    """Save discovery, confirmation and split settings with overwrite recovery.

    See ``write_explore`` for directory reuse behavior.
    """
    return _write_export(split.exploration, out_dir, plot=plot, confirmation=split.confirmation,
                         confirmation_fit=split.fit, style=style, graph_settings=settings, split=split)


_EXPORT_FILES = (
    "nodes.csv", "links.csv", "pairs.csv", "folds.csv", "noise-bars.csv", "fit.csv",
    "settings.json", "summary.txt", "confirmation.csv", "confirmation-fit.csv",
    "network.png", "split-settings.json", "block-members.csv", "effects.csv", "directions.csv",
)


class _ExportRollbackError(OSError):
    """Publication failed and recovery files must remain available."""


def _publish_export(stage: Path, out: Path, managed_files=_EXPORT_FILES) -> None:
    # Check every managed name before changing any destination, including names
    # that this export removes. Never follow a symlink or remove a directory.
    for name in managed_files:
        target = out / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Export destination must be a regular file: {target}")
    backup = stage / ".previous"
    backup.mkdir()
    for name in managed_files:
        if (out / name).exists():
            shutil.copy2(out / name, backup / name)

    changed = []
    try:
        for name in managed_files:
            source, target = stage / name, out / name
            if source.exists():
                source.replace(target)
                changed.append(name)
            elif target.exists():
                target.unlink()
                changed.append(name)
    except OSError as error:
        failures = []
        for name in reversed(changed):
            try:
                if (backup / name).exists():
                    (backup / name).replace(out / name)
                else:
                    (out / name).unlink(missing_ok=True)
            except OSError as restore_error:
                failures.append(f"{name}: {restore_error}")
        if failures:
            raise _ExportRollbackError(
                f"Export failed and could not restore {', '.join(failures)}. "
                f"Recovery backups retained at {backup}"
            ) from error
        raise


def _write_export(result, out_dir, *, plot, confirmation, confirmation_fit,
                  style, graph_settings, split=None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    stage = Path(tempfile.mkdtemp(prefix=".open-export-", dir=root))
    retain_stage = False
    try:
        _prepare_export(result, stage, plot=plot, confirmation=confirmation,
                        confirmation_fit=confirmation_fit, style=style,
                        graph_settings=graph_settings, split=split)
        _publish_export(stage, root)
    except _ExportRollbackError:
        retain_stage = True
        raise
    finally:
        # Only this newly generated directory, directly within the resolved
        # output directory, may be recursively cleaned.
        if not retain_stage and stage.parent == root:
            shutil.rmtree(stage)
    return out


def _block_member_table(result) -> pd.DataFrame:
    """Member-level rows of every declared block: who predicts each member, and each member's own score.

    ``predicts_member`` rows are ordinary links into a member. ``member_diagnostic`` rows are the member's
    own score against the block's target; they never place the member (the block's joint result does).
    """
    columns = ["block", "role", "depth", "source", "target", "tier", "fold_tier", "pass_rate", "r2_median"]
    links = result.links
    if "origin" not in links:
        return pd.DataFrame(columns=columns)
    rows = []
    for b in links[links.origin.eq("declared")].itertuples():
        members = set(b.members)
        for r in links[links.kind.eq("unique")].itertuples():
            if r.target in members:
                role = "predicts_member"
            elif r.source in members and r.target == b.target and r.block == b.block:
                role = "member_diagnostic"
            else:
                continue
            rows.append(dict(block=b.block, role=role, depth=r.depth, source=r.source, target=r.target,
                             tier=r.tier, fold_tier=r.fold_tier, pass_rate=r.pass_rate, r2_median=r.r2_median))
    return pd.DataFrame(rows, columns=columns)


def _prepare_export(result, out, *, plot, confirmation, confirmation_fit,
                    style, graph_settings, split):
    nodes = result.nodes.assign(parents=result.nodes.parents.map(";".join))
    nodes.to_csv(out / "nodes.csv", index=False)
    links = result.links.assign(members=result.links.members.map(";".join))
    if result.assessment_ids:
        links = links.assign(assessment_id=[
            result.assessment_ids.get((int(row.depth), row.target)) for row in result.links.itertuples()
        ])
    links.to_csv(out / "links.csv", index=False)
    from opennet.effects import effects_table
    effects_table(result, confirmation, confirmation_fit).to_csv(out / "effects.csv", index=False)
    if len(getattr(result, "directions", ())):
        result.directions.to_csv(out / "directions.csv", index=False)
    block_table = _block_member_table(result)
    if len(block_table):
        block_table.to_csv(out / "block-members.csv", index=False)
    result.pairs.to_csv(out / "pairs.csv", index=False)
    result.folds.to_csv(out / "folds.csv", index=False)
    result.bars.to_csv(out / "noise-bars.csv", index=False)
    result.fit.assign(network=result.fit.network.map(";".join)).to_csv(out / "fit.csv", index=False)
    exported = dict(result.settings, stops=result.stops)
    if result.truncation:                          # only when max_depth left candidates unassessed
        exported["truncation"] = result.truncation
    (out / "settings.json").write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
    if split is not None:
        (out / "split-settings.json").write_text(json.dumps(split.settings, indent=2) + "\n", encoding="utf-8")
    (out / "summary.txt").write_text((split if split is not None else result).summary() + "\n", encoding="utf-8")
    if confirmation is not None:
        confirmation.to_csv(out / "confirmation.csv", index=False)
    if confirmation_fit is not None:
        confirmation_fit.assign(network=confirmation_fit.network.map(";".join)) \
            .to_csv(out / "confirmation-fit.csv", index=False)
    if plot:
        plot_explore(result, out / "network.png", confirmation=confirmation,
                     confirmation_fit=confirmation_fit, style=style, **graph_settings)


# ---------------------------------------------------------------- graph

NODE_R = 0.42          # node radius (data units)
OUTCOME_R = 0.56
MIN_SEP = 2.9 * NODE_R  # minimum distance between node centres on a ring
RING_STEP = 2.3         # base distance between depth rings
BLOCK_SCALE = 1.45      # a block node is this much larger than an ordinary node


def _body_r(name, roots) -> float:
    """Radius of a node body in data units (before node_size): outcome, declared block, or ordinary."""
    if name in roots:
        return OUTCOME_R
    return BLOCK_SCALE * NODE_R if str(name).startswith("\x00") else NODE_R

INK, MUTED = "#1f2933", "#6b7785"
KEPT, FLAGGED = "#334155", "#94a3b8"
COVARIATE_FILL, COVARIATE_EDGE = "#f5e6cf", "#9a6b2f"
SHARED, INTERACTION, FIT, CONFIRMED = "#2563eb", "#d9480f", "#2f9e44", "#2f9e44"
POSITIVE, NEGATIVE, MIXED_SIGN = "#2b8a3e", "#c92a2a", "#7048e8"
DIRECTION_COLORS = {"positive": POSITIVE, "negative": NEGATIVE, "mixed": MIXED_SIGN}
DIRECTION_MARKS = {"positive": "+ ", "negative": "− ", "mixed": "± "}
DEPTH_FILL = ("#1f2933", "#dbe7f6", "#e3f2e1", "#fbefd5", "#f3e3f1", "#e2f0f1")


@dataclass(frozen=True)
class GraphStyle:
    """Display settings for the network graph. Sizes are multipliers of the defaults.

    - ``node_size``: radius of the circles (and of the fit rings and diamonds).
    - ``edge_width``: thickness of every edge.
    - ``label_size``: every text: node names, edge labels, fit values, legend.
      The default is 1.1 times the original reference size for easier reading.
    - ``fit_label_size``: multiplier for the numeric discovery and confirmation
      R² labels beside target nodes.
    - ``spacing``: distance between nodes. Below 1 is more compact, above 1 more
      spread out. Nodes never overlap, however small it is.
    - ``show_flagged``: draw flagged (dashed) links and the flagged-only nodes
      they bring in. False shows the kept network only.
    - ``show_flagged_interactions``: also draw flagged interactions (off by
      default: in validation they were mostly false).
    - ``show_confirmation``: mark links that passed held-out confirmation with ✓.
    - ``dodge_labels``: check every label against the rendered graph: edge
      labels stay on their own edge where it is free, beside it only when
      it is blocked. Node positions and figure size are unchanged.
    - ``dodge_nodes``: locally rearrange crowded nodes and junctions, and make
      room for labels: lengthen edges too short for their label, push apart
      edges whose labels collide, and spread edges that leave a node together.
      Quiet nodes stay put; coordinates are never scaled as a whole.
    - ``wrap_node_labels``: wrap long node names over multiple lines inside
      the node. This affects node labels only; tables and edge labels keep the
      original text.
    - ``abbreviate_node_labels``: format node labels by shortening long words
      and wrapping them. The full variable names remain in results and tables.
    - ``edge_labels``: "kept" labels solid edges with their R², "all" also dashed
      ones, None labels none. The tables hold every value.
    - ``show_title``: draw the graph title.
    - ``show_r2_legend``: explain the ``R² (D/C)`` pair beside the graph.
    - ``show_footnote``: draw the explanatory graph footnote.
    - ``show_r2``: draw each target's R² (the ring around its node and the
      ``R²`` label). False leaves only the effects, as in a typical path diagram.
      Edge labels (ΔR² and folds passed) are controlled by ``edge_labels``;
      ``effects_table`` gives every value in a table.
    - ``label_outline``: colour of the solid outline drawn around label text
      (edge labels, fit values, interaction pairs), any matplotlib colour.
    - ``label_outline_width``: thickness of that outline in points; 0 turns it off.
    - ``show_direction``: colour each edge by the sign of the predictor's coefficient (OLS,
      Elastic-Net) or average local effect profile (LightGBM) in the target's full model
      on the discovery sample: green and ``+``
      positive, red and ``−`` negative, purple and ``±`` real disagreement (folds with a
      real effect in opposite directions, or a profile that rises and falls). A fold whose
      effect is inside the range of the permuted noise columns abstains and is not counted
      against the others. Edges
      with no sign (a block's own edge, interactions, learners without coefficients) keep
      the normal colour. The sign describes the fitted model; it is not tested or
      confirmed, and it is a conditional association, not a benefit or a cause. On by
      default; ``show_direction=False`` turns it off. ``effects_table`` gives the numbers.
    - ``direction_agreement``: the share of the folds with a real effect that must agree on a
      sign for it to be drawn (default 1: every such fold; folds inside the noise range
      do not count). A descriptive setting, not a test.
    - ``block_detail``: how a declared block is drawn. "summary" (and the default,
      "auto") shows the block as one node; each predictor has one arrow to it,
      labelled with the range of ΔR² over the members it predicts and how many
      (".091–.261 (6 of 6)"), and every predictor-by-member
      value is in a small matrix beside the graph (also saved as
      ``block-members.csv``). "members" draws the block as an outlined container
      holding its members, with one arrow to each member a variable predicts.
    - ``dpi``: resolution of a saved image.
    """
    node_size: float = 1.0
    edge_width: float = 1.0
    label_size: float = 1.1
    spacing: float = 1.0
    show_flagged: bool = True
    show_flagged_interactions: bool = False
    edge_labels: str | None = "kept"
    label_outline: str = "white"
    label_outline_width: float = 5.0
    dpi: int = 170
    show_confirmation: bool = True
    dodge_labels: bool = True
    dodge_nodes: bool = True
    wrap_node_labels: bool = True
    abbreviate_node_labels: bool = True
    fit_label_size: float = 1.25
    show_title: bool = True
    show_r2_legend: bool = True
    show_footnote: bool = True
    show_r2: bool = True
    show_direction: bool = True
    direction_agreement: float = 1.0
    block_detail: str = "auto"

    def __post_init__(self):
        for name in ("node_size", "edge_width", "label_size", "fit_label_size", "spacing"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 5:
                raise ValueError(f"{name} must be a number in (0, 5]")
        for name in ("show_flagged", "show_flagged_interactions", "show_confirmation", "dodge_labels", "dodge_nodes",
                     "wrap_node_labels", "abbreviate_node_labels", "show_title", "show_r2_legend",
                     "show_footnote", "show_r2", "show_direction"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be True or False")
        a = self.direction_agreement
        if isinstance(a, bool) or not isinstance(a, (int, float)) or not .5 < a <= 1:
            raise ValueError("direction_agreement must be a number in (0.5, 1]")
        if self.block_detail not in ("auto", "summary", "members"):
            raise ValueError('block_detail must be "auto", "summary" or "members"')
        if self.edge_labels not in ("kept", "all", None):
            raise ValueError('edge_labels must be "kept", "all" or None')
        from matplotlib.colors import is_color_like
        if not is_color_like(self.label_outline):
            raise ValueError("label_outline must be a matplotlib colour")
        w = self.label_outline_width
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not 0 <= w <= 20:
            raise ValueError("label_outline_width must be a number in [0, 20]")
        if type(self.dpi) is not int or not 50 <= self.dpi <= 1200:
            raise ValueError("dpi must be an integer in [50, 1200]")

    def node_r(self):
        return NODE_R * self.node_size

    def min_sep(self):
        """Minimum distance between centres: the spaced default, never less than clear of overlap."""
        return max(MIN_SEP * self.spacing, 2.4 * self.node_r())


def _style(style, settings) -> GraphStyle:
    return replace(style or GraphStyle(), **settings)


def _r2(v):
    return f"{v:.3f}" if abs(v) >= .001 else ("<.001" if v > 0 else f"{v:.3f}")


def _apa(v):
    """R² in APA style: three decimals, no leading zero (.120, −.004); tiny positives as <.001."""
    if 0 < v < .0005:
        return "<.001"
    text = f"{abs(v):.3f}".lstrip("0")
    return ("−" if v < 0 and text != ".000" else "") + text


def format_node_label(label: str, max_word_length: int = 10, max_line_length: int = 10,
                      abbr_length: int = 5) -> str:
    """Title-case, shorten long words and wrap a graph label without dropping words.

    This is the formatting the graph applies to node names by default. The full
    variable names always remain in the result tables.

    Args:
        label: The variable name to format.
        max_word_length: Words longer than this are shortened at a consonant boundary.
        max_line_length: Line width in characters at which the label wraps onto a new line.
        abbr_length: Target length of a shortened word.

    Returns:
        The formatted label, with line breaks where it wraps.
    """
    if not isinstance(label, str):
        raise TypeError("label must be a string")
    for name, value in (("max_word_length", max_word_length),
                        ("max_line_length", max_line_length), ("abbr_length", abbr_length)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    vowels = set("aeiou")

    def shorten(word):
        if len(word) <= max_word_length:
            return word
        candidates = sorted(range(3, min(7, len(word))),
                            key=lambda n: (abs(n - abbr_length), n))
        for n in candidates:
            if word[n - 1].lower() not in vowels and word[n].lower() in vowels:
                return word[:n]
        return word[:abbr_length]

    label = re.sub(r"[_\s]+", " ", label.strip())
    words = [shorten(word) for word in label.split()]
    formatted = "\n".join(textwrap.wrap(" ".join(words), width=max_line_length,
                                          break_long_words=False, break_on_hyphens=False))
    return formatted.title()


def _label_candidates(name: str, st) -> list[str]:
    """Ways to break a node name over lines, from the usual wrap to narrower ones, most readable first."""
    first = _node_display_label(name, st.wrap_node_labels, st.abbreviate_node_labels)
    found = [first]
    if st.wrap_node_labels:
        for width in (8, 7, 6, 5):
            if st.abbreviate_node_labels:
                text = format_node_label(name, max_word_length=width, max_line_length=width,
                                         abbr_length=min(5, width))
            else:
                text = textwrap.fill(re.sub(r"[_\s]+", " ", str(name).strip()), width=width,
                                     break_long_words=False, break_on_hyphens=False)
            if text not in found:
                found.append(text)
    return found


def _fit_node_labels(ax, fig, items, fs) -> None:
    """Shrink and re-wrap each node name until it sits inside its node (down to a readable floor).

    Runs after the figure is laid out, so sizes come from the rendered text, not an estimate. Of the
    line breaks that fit, the one with the largest type wins; if none fits at the floor, the least overflow.
    """
    if not items:
        return
    renderer = fig.canvas.get_renderer()
    floor = 5.6 * fs
    for item in items:
        artist = item["artist"]
        x0, y0 = ax.transData.transform((item["x"], item["y"]))
        x1, _ = ax.transData.transform((item["x"] + item["rad"], item["y"]))
        limit = abs(x1 - x0) * .9                       # pixels from the centre to the text's corner
        best = None
        for text in item["candidates"]:
            size = item["base"]
            while True:
                artist.set_text(text)
                artist.set_fontsize(size)
                box = artist.get_window_extent(renderer)
                reach = math.hypot(box.width, box.height) / 2
                if reach <= limit or size <= floor:
                    break
                size = max(floor, size - .4)
            fits = reach <= limit
            key = (fits, size if fits else -reach / limit, -text.count("\n"))
            if best is None or key > best[0]:
                best = (key, text, size)
            if fits:
                best = (key, text, size)                # the fuller wording fits at a readable size: keep its words
                break
        artist.set_text(best[1])
        artist.set_fontsize(best[2])


def _node_display_label(name: str, wrap: bool, format_label: bool) -> str:
    """Format a graph-only label without changing its underlying variable name."""
    if format_label:
        formatted = format_node_label(name)
        return formatted if wrap else " ".join(formatted.splitlines())
    label = re.sub(r"[_\s]+", " ", str(name).strip())
    return textwrap.fill(label, width=10, break_long_words=False,
                         break_on_hyphens=False) if wrap else str(name)


def _passes(pass_rate, n_folds):
    """Folds passed out of all folds (repeats included), e.g. "9/10" or "41/50"."""
    return f"{int(round(pass_rate * n_folds))}/{n_folds}"


def _width(r2):
    return float(np.clip(1.2 + 30 * max(r2, 0), 1.0, 6.5))


def _free_angle(angles) -> float:
    """The direction (radians) farthest from every edge leaving a node; straight down when there is room."""
    down = -math.pi / 2
    if not angles:
        return down
    def gap(a):
        return min(abs((a - b + math.pi) % (2 * math.pi) - math.pi) for b in angles)
    if gap(down) >= math.pi / 3:
        return down
    options = [down + k * math.pi / 12 for k in range(24)]
    return max(options, key=lambda a: (round(gap(a), 3), -abs(a - down)))


def _drawn(links: pd.DataFrame, show_flagged: bool, show_flagged_interactions: bool) -> pd.DataFrame:
    if not len(links):
        return links
    drawn = links.tier.eq("kept") | (show_flagged & links.tier.eq("flagged"))
    if not show_flagged_interactions:
        drawn &= ~(links.kind.eq("interaction") & links.tier.eq("flagged"))
    return links[drawn]


def _link_key(row):
    key = (int(row.depth), row.target, row.source)
    return (row.root_outcome, *key) if hasattr(row, "root_outcome") else key


def _tree(result: ExploreResult, links: pd.DataFrame):
    """Each drawn node's ring (depth), parent and whether it is a flagged-only candidate.

    Network nodes hang from their first parent. A flagged-only candidate hangs
    from the target of its deepest drawn link.
    """
    ring = {r.variable: int(r.depth) for r in result.nodes.itertuples()}
    parent = {r.variable: r.parents[0] for r in result.nodes.itertuples() if r.parents}
    candidate = set()
    for r in links.sort_values("depth").itertuples():
        for m in r.members:
            if m not in ring or (m in candidate and int(r.depth) >= ring[m]):
                ring[m], parent[m] = int(r.depth), r.target
                candidate.add(m)
    return ring, parent, candidate


def _radial(outcome, ring, parent, candidate, links, ring_step=RING_STEP):
    """Radial-tree start: each subtree gets an angular sector in proportion to its leaves."""
    order = {}
    for r in links.itertuples():   # siblings in a group or interaction stay next to each other
        for m in r.members:
            order.setdefault(m, len(order))
    children = {}
    for v, p in parent.items():
        children.setdefault(p, []).append(v)
    for p in children:
        children[p].sort(key=lambda v: (v in candidate, order.get(v, len(order)), v))
    leaves = {}

    def count(v):
        leaves[v] = max(1, sum(count(c) for c in children.get(v, [])))
        return leaves[v]

    count(outcome)
    angle = {outcome: 0.0}

    def place(v, lo, hi):
        kids = children.get(v, [])
        total = sum(leaves[c] for c in kids)
        start = lo
        for c in kids:
            width = (hi - lo) * leaves[c] / total
            angle[c] = start + width / 2
            place(c, start, start + width)
            start += width

    place(outcome, 0.0, 2 * math.pi)
    return {v: (ring[v] * ring_step * math.cos(math.pi / 2 - angle[v]),
                ring[v] * ring_step * math.sin(math.pi / 2 - angle[v])) for v in ring}


def _point_segment(p, a, b):
    """Distance from p to segment ab, and the closest point."""
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
    q = a + t * ab
    return float(np.linalg.norm(p - q)), q


def _layout(result: ExploreResult, links: pd.DataFrame, style: GraphStyle | None = None):
    """Node positions: (positions, ring of each node, flagged-only candidates, junctions).

    Each drawn interaction gets a junction (the diamond), laid out as a small node
    of its own: pulled towards its two variables and its target, pushed away from
    everything else, so it settles in open space. ``junctions`` maps
    (depth, target, source) to its position.

    Starts from a radial tree (outcome in the centre, each target's predictors
    fanning outwards) and relaxes it with a spring layout: linked nodes attract
    (kept links more than flagged ones), all nodes repel, the outcome stays in
    the centre. A last pass keeps nodes off edges they are not part of and at
    least ``style.min_sep()`` apart. ``style.spacing`` scales every distance and
    ``style.node_size`` the clearances. Deterministic: no random start.
    """
    style = style or GraphStyle()
    ring_step, k = RING_STEP * style.spacing, 1.9 * style.spacing
    min_sep, clear = style.min_sep(), 1.6 * style.node_r()
    outcome = result.settings.get("outcome") or result.nodes.variable.iloc[0]
    ring, parent, candidate = _tree(result, links)
    start = _radial(outcome, ring, parent, candidate, links, ring_step)
    names = list(start)
    inter = links[links.kind == "interaction"]
    keys = [_link_key(r) for r in inter.itertuples()]
    for key, r in zip(keys, inter.itertuples()):  # start between the pair, a third of the way to the target
        a, b, t = (np.array(start[v]) for v in (*r.members, r.target))
        mid = (a + b) / 2
        spot = mid + (t - mid) / 3
        if np.linalg.norm(spot - t) < .45 * ring_step:   # pair on opposite sides of the target: step aside
            side = np.array([-(b - a)[1], (b - a)[0]])
            spot = t + side / (np.linalg.norm(side) + 1e-12) * ring_step * .7
        start[key] = tuple(spot)
    names = list(start)
    if len(names) == 1:
        return {outcome: (0.0, 0.0)}, ring, candidate, {}
    index = {v: i for i, v in enumerate(names)}
    P = np.array([start[v] for v in names], dtype=float)
    springs = {}
    segments = []
    for r in links.itertuples():
        w = 1.0 if r.tier == "kept" else .7
        if r.kind == "interaction":
            j = index[_link_key(r)]
            for m in r.members:
                springs[tuple(sorted((index[m], j)))] = 1.0
                segments.append((index[m], j))
            springs[tuple(sorted((j, index[r.target])))] = w
            segments.append((j, index[r.target]))
            continue
        for m in r.members:
            key = tuple(sorted((index[m], index[r.target])))
            springs[key] = max(springs.get(key, 0), w)
            segments.append((index[m], index[r.target]))
        for a in range(len(r.members)):
            for b in range(a + 1, len(r.members)):
                key = tuple(sorted((index[r.members[a]], index[r.members[b]])))
                springs[key] = max(springs.get(key, 0), .6 if r.kind == "shared" else .3)
    pin = index[outcome]
    n = len(names)
    temp = .5 * k
    for _ in range(400):
        delta = P[:, None, :] - P[None, :, :]
        dist = np.linalg.norm(delta, axis=-1) + np.eye(n)
        # Separate outcome interactions can start at the same junction position.
        dist = np.maximum(dist, 1e-9)
        disp = (delta / dist[..., None] * (k * k / dist)[..., None]).sum(axis=1)   # repulsion
        for (a, b), w in springs.items():                                       # attraction
            d = P[a] - P[b]
            length = max(float(np.linalg.norm(d)), 1e-9)
            f = w * length * length / k * d / length
            disp[a] -= f
            disp[b] += f
        disp[pin] = 0
        step = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-12
        P += disp / step * np.minimum(step, temp)
        P[pin] = 0
        temp = max(temp * .985, .01)
    for _ in range(60):                       # keep nodes off other edges, and apart
        moved = False
        for i in range(n):
            if i == pin:
                continue
            for a, b in segments:
                if i in (a, b):
                    continue
                d, q = _point_segment(P[i], P[a], P[b])
                if d < clear:
                    away = P[i] - q if d > 1e-9 else np.array([-(P[b] - P[a])[1], (P[b] - P[a])[0]])
                    P[i] += away / (np.linalg.norm(away) + 1e-12) * (clear - d + .02)
                    moved = True
            for j in range(n):
                if j != i:
                    d = P[i] - P[j]
                    gap = float(np.linalg.norm(d))
                    if gap < min_sep:
                        P[i] += (d / (gap + 1e-12) if gap > 1e-9 else np.array([1.0, 0.0])) * (min_sep - gap) / 2
                        moved = True
        P[pin] = 0
        if not moved:
            break
    out = {v: (float(P[index[v], 0]), float(P[index[v], 1])) for v in names}
    junctions = {key: out.pop(key) for key in keys}
    if style.dodge_nodes:
        fitted = {r.target for r in result.fit.itertuples() if r.network_size > 0}
        out, junctions = _dodge_node_positions(out, junctions, links, {outcome}, fitted, style, pinned={outcome})
    return out, ring, candidate, junctions


def _dodge_node_positions(positions, junctions, links, roots, fitted, style, *, pinned=()):
    """Deterministic local rearrangement of the visible graph, not global scaling.

    Reserve actual root/node/ring clearances and a small annotation margin.
    Search nearby positions for nodes obstructing another node or edge, then
    favor fewer crossings and minimal displacement. Quiet nodes stay fixed.
    Curved duplicate edges are sampled for node/edge clearance checks.
    """
    names = [*positions, *junctions]
    if len(names) < 2:
        return dict(positions), dict(junctions)
    index = {name: i for i, name in enumerate(names)}
    original = np.array([positions.get(name, junctions.get(name)) for name in names], dtype=float)
    points = original.copy()
    fixed = {index[name] for name in pinned}
    ns = style.node_size
    radii = np.array([
        (.2 if name in junctions else _body_r(name, roots)) * ns +
        (.35 if name in fitted else .12) * ns for name in names
    ])
    first, second = np.triu_indices(len(names), 1)
    required = np.maximum(style.min_sep(), radii[first] + radii[second])
    edges = []
    for row in links.itertuples():
        if row.kind == "interaction":
            junction = index[_link_key(row)]
            edges.extend((index[member], junction) for member in row.members)
            edges.append((junction, index[row.target]))
        else:
            edges.extend((index[member], index[row.target]) for member in row.members)
    edges = np.array(edges, dtype=int).reshape(-1, 2)
    starts, ends = edges[:, 0], edges[:, 1]
    lanes = np.zeros(len(edges))
    groups = {}
    for i, (a, b) in enumerate(edges):
        groups.setdefault(tuple(sorted((a, b))), []).append(i)
    for members in groups.values():
        for slot, i in enumerate(members):
            a, b = edges[i]
            direction = 1 if str(names[a]) < str(names[b]) else -1
            lanes[i] = (slot - (len(members) - 1) / 2) * .32 * direction
    unrelated = np.ones((len(names), len(edges)), dtype=bool)
    unrelated[starts, np.arange(len(edges))] = False
    unrelated[ends, np.arange(len(edges))] = False
    e1, e2 = np.triu_indices(len(edges), 1)
    separate = ((starts[e1] != starts[e2]) & (starts[e1] != ends[e2]) &
                (ends[e1] != starts[e2]) & (ends[e1] != ends[e2]))
    e1, e2 = e1[separate], e2[separate]
    initial_lengths = np.linalg.norm(original[ends] - original[starts], axis=1)
    samples = np.linspace(0, 1, 9)[None, :, None]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    def evaluate(trial):
        gap = np.maximum(0, required - np.linalg.norm(trial[first] - trial[second], axis=1))
        a, b = trial[starts], trial[ends]
        delta = b - a
        normal = np.stack([-delta[:, 1], delta[:, 0]], axis=1)
        control = (a + b) / 2 + normal * lanes[:, None]
        curve = ((1 - samples) ** 2 * a[:, None] + 2 * (1 - samples) * samples * control[:, None] +
                 samples ** 2 * b[:, None])
        seg_a, seg_d = curve[:, :-1], np.diff(curve, axis=1)
        offset = trial[:, None, None] - seg_a[None]
        fraction = np.clip((offset * seg_d[None]).sum(axis=-1) /
                           np.maximum((seg_d ** 2).sum(axis=-1)[None], 1e-12), 0, 1)
        distance = np.linalg.norm(offset - fraction[..., None] * seg_d[None], axis=-1).min(axis=-1)
        edge_gap = np.maximum(0, radii[:, None] + .07 * ns * style.edge_width - distance) * unrelated
        # Crossings guide local rearrangement; shared endpoints are not crossings.
        crossing = ((cross(delta[e1], a[e2] - a[e1]) * cross(delta[e1], b[e2] - a[e1]) < -1e-9) &
                    (cross(delta[e2], a[e1] - a[e2]) * cross(delta[e2], b[e1] - a[e2]) < -1e-9))
        crowded = np.zeros(len(names))
        np.add.at(crowded, first, gap)
        np.add.at(crowded, second, gap)
        crowded += edge_gap.sum(axis=1)
        # Endpoints can reroute an edge that obstructs a pinned node.
        blocked_edges = edge_gap.sum(axis=0)
        np.add.at(crowded, starts, blocked_edges * .5)
        np.add.at(crowded, ends, blocked_edges * .5)
        for end in (starts[e1[crossing]], ends[e1[crossing]], starts[e2[crossing]], ends[e2[crossing]]):
            np.add.at(crowded, end, .1)
        compactness = (((trial - original) ** 2).sum() +
                       .1 * ((np.linalg.norm(delta, axis=1) - initial_lengths) ** 2).sum())
        score = (int((gap > 1e-7).sum() + (edge_gap > 1e-7).sum()),
                 round(float(4 * (gap ** 2).sum() + (edge_gap ** 2).sum()), 9),
                 int(crossing.sum()), float(compactness))
        return score, crowded

    offsets = [np.array([np.cos(angle), np.sin(angle)]) * step * ns
               for step in (.35, .8, 1.3) for angle in np.arange(12) * np.pi / 6]
    # Bound the refinement work as the visible graph grows.
    remaining = max(144, min(4096, 2_000_000 // max(len(names) * len(edges), 1)))
    for _ in range(8):
        score, crowded = evaluate(points)
        order = sorted(range(len(names)), key=lambda i: (-crowded[i], i))
        moved = False
        for i in order:
            if i in fixed:
                continue
            score, crowded = evaluate(points)
            if crowded[i] <= 1e-7:
                continue
            best_score, best = score, points[i].copy()
            for offset in offsets:
                if remaining == 0:
                    break
                remaining -= 1
                trial = points.copy()
                trial[i] += offset
                candidate_score, _ = evaluate(trial)
                if candidate_score < best_score:
                    best_score, best = candidate_score, trial[i].copy()
            if best_score < score:
                points[i] = best
                moved = True
        if not moved or remaining == 0:
            break
    output = {name: tuple(map(float, points[i])) for i, name in enumerate(names)}
    return ({name: output[name] for name in positions}, {key: output[key] for key in junctions})


def _text_size(text, fontsize):
    """Width and height of (possibly multi-line) text in points, without a figure."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath
    measure, prop = TextToPath(), FontProperties(size=fontsize)
    lines = str(text).split("\n")
    width = max(measure.get_text_width_height_descent(line, prop, ismath=False)[0] for line in lines)
    return width, fontsize * 1.25 * len(lines)


def _curve(a, b, lane, t):
    """Point and unit tangent at t on the (possibly fanned) edge from a to b."""
    normal = np.array([-(b - a)[1], (b - a)[0]])
    control = (a + b) / 2 + normal * lane
    point = (1 - t) ** 2 * a + 2 * (1 - t) * t * control + t ** 2 * b
    tangent = 2 * ((1 - t) * (control - a) + t * (b - control))
    return point, tangent / (np.linalg.norm(tangent) + 1e-12)


def _make_label_room(positions, junctions, specs, links, roots, fitted, style, *, pinned=()):
    """Move nodes so every label fits on its own edge or beside its own node.

    Each label is placed at the best spot along its edge (or around its node),
    sized from its actual text at the figure's scale. Where a label still
    collides, only the nodes involved move: an edge too short for its label is
    lengthened, labels of edges that meet at a node push the edges' other ends
    apart and outwards, and a node in a label's way steps aside. Nodes also stay
    clear of each other and of unrelated edges, and edges leaving a node in
    nearly the same direction are spread apart so they do not run on top of
    each other. Quiet parts of the graph do not move. Deterministic. Returns
    positions, junctions and the label centres.
    """
    names = [*positions, *junctions]
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    P = np.array([positions.get(name, junctions.get(name)) for name in names], dtype=float)
    ns, fs = style.node_size, style.label_size
    fixed = np.array([name in pinned for name in names])
    is_junction = np.array([name in junctions for name in names])
    has_ring = np.array([name in fitted for name in names])
    body = np.array([(.2 if name in junctions else _body_r(name, roots)) * ns for name in names])
    extent = body + np.where(has_ring, .15, .03) * ns
    rim_out = np.where(is_junction, .22 * ns, body + np.where(has_ring, .15, .04) * ns)
    rim_in = body + np.where(has_ring, .22, .04) * ns + .2 * ns
    edges = set()
    for row in links.itertuples():
        if row.kind == "interaction":
            key = _link_key(row)
            if key in index:
                edges.update((index[m], index[key]) for m in row.members)
                edges.add((index[key], index[row.target]))
        else:
            edges.update((index[m], index[row.target]) for m in row.members if m in index)
    E = np.array(sorted(edges), dtype=int).reshape(-1, 2)
    labels = [s for s in specs if (s["kind"] == "node" and s["anchor"] in index) or
              (s["kind"] == "edge" and s["source"] in index and s["target"] in index)]
    if not labels or n < 2:
        return dict(positions), dict(junctions), {}
    outline = style.label_outline_width / 2 + 1.5
    size_pt = np.array([_text_size(s["text"], s["fontsize"] * fs) for s in labels]) + 2 * outline
    owners = [(index[s["source"]], index[s["target"]]) if s["kind"] == "edge" else (index[s["anchor"]],)
              for s in labels]
    obstacles = [np.array([k for k in range(n) if k not in own and not is_junction[k]], dtype=int)
                 for own in owners]
    neighbours = [sorted({int(b) for a, b in E if a == k} | {int(a) for a, b in E if b == k}) for k in range(n)]
    order = sorted(range(len(labels)), key=lambda i: (labels[i]["kind"] != "node", i))   # node labels first
    ts = np.linspace(.15, .85, 15)[:, None]
    angles = -np.pi / 2 + np.arange(12) * np.pi / 6
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    pad = .7 + 1.3 * style.node_r() + .25 * fs
    pair_i, pair_j = np.triu_indices(n, 1)
    need_sep = np.maximum(np.where(is_junction[pair_i] | is_junction[pair_j], 0, style.min_sep()),
                          extent[pair_i] + extent[pair_j] + .1 * ns)
    unrelated = np.ones((n, len(E)), dtype=bool)
    unrelated[E[:, 0], np.arange(len(E))] = False
    unrelated[E[:, 1], np.arange(len(E))] = False
    spread = .35                                         # radians: edges meeting closer than this are spread

    def options(i, P, w, h):
        """Candidate centres, how much room each leaves on its edge (negative: too short), and a preference."""
        if labels[i]["kind"] == "edge":
            s, t = owners[i]
            a, b = P[s], P[t]
            normal = np.array([-(b - a)[1], (b - a)[0]])
            control = (a + b) / 2 + normal * labels[i]["lane"]
            points = (1 - ts) ** 2 * a + 2 * (1 - ts) * ts * control + ts ** 2 * b
            u = 2 * ((1 - ts) * (control - a) + ts * (b - control))
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
            along = np.abs(u[:, 0]) * w + np.abs(u[:, 1]) * h
            slack = np.minimum(np.linalg.norm(points - a, axis=1) - rim_out[s],
                               np.linalg.norm(points - b, axis=1) - rim_in[t]) - along / 2
            return points, slack, .05 * np.abs(ts[:, 0] - .45)
        a = owners[i][0]
        support = (np.abs(directions[:, 0]) * w + np.abs(directions[:, 1]) * h) / 2
        points = P[a] + directions * (extent[a] + support + .05)[:, None]
        if neighbours[a]:
            spokes = np.arctan2(*(P[neighbours[a]] - P[a]).T[::-1])
            gap = np.abs((angles[:, None] - spokes[None] + np.pi) % (2 * np.pi) - np.pi).min(axis=1)
        else:
            gap = np.full(len(angles), np.pi)
        return points, np.ones(len(angles)), .08 * np.maximum(0, .7 - gap)

    def place(P, WH, moves=None):
        """Greedy label placement; with ``moves``, also accumulate corrections. Returns centres and total conflict."""
        centers, boxes, placed, total = {}, np.zeros((0, 4)), [], 0.0
        for i in order:
            w, h = WH[i]
            own, others = owners[i], obstacles[i]
            points, slack, prefer = options(i, P, w, h)
            lo, hi = points - [w / 2, h / 2], points + [w / 2, h / 2]
            near = np.clip(P[others][None], lo[:, None], hi[:, None])
            disc = np.maximum(0, extent[others][None] - np.linalg.norm(P[others][None] - near, axis=-1))
            dx = (np.minimum(hi[:, None, 0], boxes[None, :, 0] + boxes[None, :, 2] / 2) -
                  np.maximum(lo[:, None, 0], boxes[None, :, 0] - boxes[None, :, 2] / 2))
            dy = (np.minimum(hi[:, None, 1], boxes[None, :, 1] + boxes[None, :, 3] / 2) -
                  np.maximum(lo[:, None, 1], boxes[None, :, 1] - boxes[None, :, 3] / 2))
            box = np.where((dx > 0) & (dy > 0), np.minimum(dx, dy), 0)
            score = disc.sum(axis=1) + box.sum(axis=1) + prefer + np.maximum(0, -slack) + 1e3 * (slack < 0)
            k = int(np.argmin(score))
            point = points[k]
            centers[i] = point
            if moves is not None:
                if slack[k] < 0:                          # too short for its label: lengthen the edge
                    s, t = own
                    u = (P[t] - P[s]) / (np.linalg.norm(P[t] - P[s]) + 1e-12)
                    free = [e for e in own if not fixed[e]]
                    for e in free:
                        moves[e] += (u if e == t else -u) * -slack[k] / len(free)
                    total += -slack[k]
                for node, depth in zip(others, disc[k]):
                    if depth > 1e-6:                      # a node in the label's way steps aside
                        d = P[node] - point
                        d = d / (np.linalg.norm(d) + 1e-12)
                        moves[node] += d * depth * .6
                        for o in own:
                            moves[o] -= d * depth * .4 / len(own)
                        total += depth
                for j, depth in zip(placed, box[k]):
                    if depth > 1e-6:                      # two labels collide: move their edges apart
                        d = point - centers[j]
                        d = d / (np.linalg.norm(d) + 1e-12) if np.linalg.norm(d) > 1e-9 else np.array([0., 1.])
                        shared = set(own) & set(owners[j])
                        for group, sign in ((own, 1), (owners[j], -1)):
                            free = [e for e in group if e not in shared and not fixed[e]]
                            for e in free:
                                moves[e] += sign * d * depth * .5 / len(free)
                                for c in shared:          # and outwards, lengthening edges that meet
                                    out = P[e] - P[c]
                                    moves[e] += out / (np.linalg.norm(out) + 1e-12) * depth * .5 / len(free)
                        total += depth
            boxes = np.vstack([boxes, [*point, w, h]])
            placed.append(i)
        return centers, total

    for _ in range(3):                                    # label sizes depend on the figure's scale
        span = np.ptp(P, axis=0) + 2 * pad
        WH = size_pt / (float(np.clip(9.5 / max(span), .6, .95)) * 72)
        for _ in range(60):
            moves = np.zeros_like(P)
            _, total = place(P, WH, moves)
            # nodes stay apart
            d = P[pair_i] - P[pair_j]
            gap = np.linalg.norm(d, axis=1)
            short = np.maximum(0, need_sep - gap)
            d = np.where(gap[:, None] > 1e-9, d / np.maximum(gap, 1e-12)[:, None], [1.0, 0.0])
            share_i = np.where(fixed[pair_j], 1.0, .5)
            share_j = np.where(fixed[pair_i], 1.0, .5)
            np.add.at(moves, pair_i, d * (short * share_i)[:, None])
            np.add.at(moves, pair_j, -d * (short * share_j)[:, None])
            total += short.sum()
            # and off edges they are not part of
            if len(E):
                a, b = P[E[:, 0]], P[E[:, 1]]
                ab = b - a
                frac = np.clip(((P[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12),
                               0, 1)
                q = a[None] + frac[..., None] * ab[None]
                away = P[:, None] - q
                dist = np.linalg.norm(away, axis=-1)
                deficit = np.maximum(0, extent[:, None] + .07 * ns - dist) * unrelated
                away = away / np.maximum(dist, 1e-9)[..., None]
                moves += (away * deficit[..., None]).sum(axis=1)
                total += deficit.sum()
            # edges that leave a node in nearly the same direction spread apart
            for c in range(n):
                ks = neighbours[c]
                if len(ks) < 2:
                    continue
                v = P[ks] - P[c]
                theta = np.arctan2(v[:, 1], v[:, 0])
                for x in range(len(ks)):
                    for y in range(x + 1, len(ks)):
                        diff = (theta[y] - theta[x] + np.pi) % (2 * np.pi) - np.pi
                        if abs(diff) < spread:
                            step = (spread - abs(diff)) * min(np.linalg.norm(v[x]), np.linalg.norm(v[y]))
                            sign = 1 if diff >= 0 else -1
                            for k, side in ((ks[x], -sign), (ks[y], sign)):
                                r = P[k] - P[c]
                                moves[k] += side * np.array([-r[1], r[0]]) / (np.linalg.norm(r) + 1e-12) * step
                            total += step
            if total < 1e-3:
                break
            moves[fixed] = 0
            P += .5 * moves
    centers, _ = place(P, WH)
    out = {name: (float(P[i, 0]), float(P[i, 1])) for i, name in enumerate(names)}
    spots = {labels[i]["key"]: (float(c[0]), float(c[1])) for i, c in centers.items()}
    return ({name: out[name] for name in positions}, {key: out[key] for key in junctions}, spots)


def _draw_block_matrix(ax, name, data, member_fit, n_folds, fs):
    """Predictor-by-member table of a summarized block: held-out R² lost and folds passed per kept link."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle
    members, rows = data["members"], data["rows"]
    top = max([v[0] for _, cells in rows for v in cells.values()] or [1.0])
    for j, m in enumerate(members):
        ax.text(j + .5, -.25, _node_display_label(m, False, True), rotation=40, ha="left", va="bottom",
                fontsize=8.5 * fs, color=INK)
    for i, (source, cells) in enumerate(rows):
        ax.text(-.12, i + .5, _node_display_label(source, False, True), ha="right", va="center",
                fontsize=8.5 * fs, color=INK)
        for j, m in enumerate(members):
            cell = cells.get(m)
            if cell is None:
                ax.add_patch(Rectangle((j, i), 1, 1, fc="none", ec="#e5e7eb", lw=.8))
                continue
            r2, rate, tier_ = cell
            frac = max(r2, 0) / top
            kept = tier_ == "kept"
            ax.add_patch(Rectangle((j, i), 1, 1, fc=to_rgba(KEPT, (.12 + .72 * frac) if kept else .08 + .25 * frac),
                                   ec="white" if kept else KEPT, lw=1.2, ls="-" if kept else (0, (3, 2))))
            ax.text(j + .5, i + .5, f"{_apa(r2)}\n{_passes(rate, n_folds)}", ha="center", va="center",
                    fontsize=7.5 * fs, linespacing=1.15, color="white" if kept and frac > .55 else INK)
    fit_row = len(rows) + .2
    if member_fit:
        ax.text(-.12, fit_row + .5, "R² (D)", ha="right", va="center", fontsize=8 * fs, color=FIT, style="italic")
        for j, m in enumerate(members):
            if m in member_fit:
                ax.text(j + .5, fit_row + .5, _apa(member_fit[m]), ha="center", va="center", fontsize=8 * fs,
                        color=FIT)
    ax.set_xlim(-.1, len(members))
    ax.set_ylim(fit_row + 1.1, -.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{name}: who predicts each member", fontsize=10 * fs, color=SHARED, loc="left", pad=(30 + 3.4 * max(len(_node_display_label(m, False, True)) for m in members)) * fs)
    ax.text(0, fit_row + 1.35, "Each cell: held-out R² lost (folds passed). Blank: not kept. Dashed: flagged.",
            fontsize=7 * fs, color=MUTED, va="top")


def _stadium(a, b, w, steps=24):
    """Outline of the region within ``w`` of segment ab (a circle when a == b)."""
    a, b = np.array(a, float), np.array(b, float)
    axis = b - a
    if float(np.linalg.norm(axis)) < 1e-9:
        t = np.linspace(0, 2 * np.pi, 4 * steps, endpoint=False)
        return a + w * np.stack([np.cos(t), np.sin(t)], axis=1)
    phi = math.atan2(axis[1], axis[0])
    cap_b = np.linspace(phi - np.pi / 2, phi + np.pi / 2, steps)
    cap_a = np.linspace(phi + np.pi / 2, phi + 3 * np.pi / 2, steps)
    return np.vstack([b + w * np.stack([np.cos(cap_b), np.sin(cap_b)], axis=1),
                      a + w * np.stack([np.cos(cap_a), np.sin(cap_a)], axis=1)])


def _stadium_reach(u, axis, half, w) -> float:
    """Distance from a stadium's centre to its outline along unit direction ``u``."""
    u, axis = np.asarray(u, float), np.asarray(axis, float)
    normal = np.array([-axis[1], axis[0]])
    lo, hi = 0.0, half + w + 1.0
    for _ in range(40):
        s = (lo + hi) / 2
        along, across = s * float(np.dot(u, axis)), s * float(np.dot(u, normal))
        outside = math.hypot(along - float(np.clip(along, -half, half)), across) > w
        lo, hi = (lo, s) if outside else (s, hi)
    return (lo + hi) / 2


def _collapse_summary_blocks(result: ExploreResult, links: pd.DataFrame, summary):
    """Replace each summarized block by one node; return (result, links, {node: (name, size)}, matrices).

    The block's link to its target becomes an ordinary link from the block node. Links into members are
    merged into one link per predictor, labelled "k of m". The matrices keep every member-level value.
    """
    blocks = {r.block: dict(members=list(r.members), target=r.target, depth=int(r.depth), pseudo=f"\x00{r.block}")
              for r in links[links.origin.eq("declared")].itertuples() if r.block in summary}
    owner = {m: b["pseudo"] for b in blocks.values() for m in b["members"]}
    matrices = {}
    for name, b in blocks.items():
        rows = {}
        for r in links[(links.kind == "unique") & links.target.isin(b["members"])].itertuples():
            rows.setdefault(r.source, {})[r.target] = (r.r2_median, r.pass_rate, r.tier)
        order = sorted(rows, key=lambda q: (-len(rows[q]), -max(v[0] for v in rows[q].values()), q))
        matrices[name] = dict(members=b["members"], rows=[(q, rows[q]) for q in order])

    nodes = []
    for r in result.nodes.itertuples():
        if r.variable not in owner:
            nodes.append(dict(variable=r.variable, depth=r.depth,
                              parents=tuple(dict.fromkeys(owner.get(q, q) for q in r.parents))))
    for b in blocks.values():
        parents = [q for r in result.nodes.itertuples() if r.variable in b["members"] for q in r.parents]
        nodes.append(dict(variable=b["pseudo"], depth=b["depth"],
                          parents=tuple(dict.fromkeys(owner.get(q, q) for q in parents))))

    out, bundles = [], {}
    for d in links.to_dict("records"):
        if d["kind"] == "interaction" and any(m in owner for m in d["members"]):
            continue                                         # pairs that touch a member appear in the tables only
        if d.get("origin") == "declared" and d.get("block") in summary:
            pseudo = blocks[d["block"]]["pseudo"]
            d.update(kind="unique", source=pseudo, members=(pseudo,), origin="declared-summary")
            out.append(d)
            continue
        if d["kind"] == "unique" and d["target"] in owner:
            pseudo = owner[d["target"]]
            bundles.setdefault((d["depth"], d["source"], pseudo), []).append(d)
            continue
        if d["kind"] == "unique" and d["source"] in owner:
            continue                                         # a member's own score: a diagnostic, not drawn
        d["members"] = tuple(dict.fromkeys(owner.get(m, m) for m in d["members"]))
        d["target"] = owner.get(d["target"], d["target"])
        out.append(d)
    sizes = {b["pseudo"]: len(b["members"]) for b in blocks.values()}
    for (depth, source, pseudo), rows in bundles.items():
        merged = dict(max(rows, key=lambda x: x["r2_median"]))
        low, high = min(x["r2_median"] for x in rows), max(x["r2_median"] for x in rows)
        span_text = _apa(high) if _apa(low) == _apa(high) else f"{_apa(low)}–{_apa(high)}"
        merged.update(target=pseudo, tier="kept" if any(x["tier"] == "kept" for x in rows) else "flagged",
                      label_override=f"{span_text} ({len(rows)} of {sizes[pseudo]})")
        out.append(merged)
    collapsed = pd.DataFrame(out, columns=list(links.columns) + ["label_override"])
    info = {b["pseudo"]: (name, len(b["members"])) for name, b in blocks.items()}
    return (replace(result, nodes=pd.DataFrame(nodes, columns=result.nodes.columns)), collapsed, info, matrices)


def _summary_blocks(links: pd.DataFrame, st: GraphStyle) -> set:
    """Names of the declared blocks drawn in summary form (bundled arrows plus a matrix)."""
    if st.block_detail == "members" or "origin" not in links:
        return set()
    declared = links[links.origin.eq("declared")]
    return {r.block for r in declared.itertuples()}


def _block_layout(result: ExploreResult, links: pd.DataFrame, st: GraphStyle, outcome: str, summary=frozenset()):
    """Lay the graph out with each declared block as one unit; return the usual four values and block shapes.

    The graph is first laid out with every declared block collapsed to a single node, so the block gets one
    position, whatever its size. Its members are then arranged compactly around that position (side by side
    for two, on a ring for three or more, turned so each faces the variables that predict it), enough room is
    reserved for the whole block, and the usual node dodging runs with the members held in place.
    Returns None when no declared block is drawn.
    """
    if "origin" not in links or not links.origin.eq("declared").any():
        return None
    ns, nr = st.node_size, st.node_r()
    foot = nr + .24 * ns                                  # an ordinary node with its fit ring
    blocks = {r.block: dict(members=list(r.members), target=r.target, depth=int(r.depth), pseudo=f"\x00{r.block}")
              for r in links[links.origin.eq("declared")].itertuples()}
    for name, b in blocks.items():           # a summarized block's members carry no fit ring or label: pack tighter
        b["foot"] = nr + (.08 if name in summary else .24) * ns
        b["pad"] = (.1 if name in summary else .14) * ns
        b["spacing"] = 2 * b["foot"] + (.06 if name in summary else .1) * ns
    owner ={m: b["pseudo"] for b in blocks.values() for m in b["members"]}

    # 1. collapsed graph: one node per block, links and parents remapped (duplicates merged)
    rows, placed = [], set()
    for r in result.nodes.itertuples():
        if r.variable in owner:
            continue
        rows.append(dict(variable=r.variable, depth=r.depth,
                         parents=tuple(dict.fromkeys(owner.get(p, p) for p in r.parents))))
    for b in blocks.values():
        parents = [p for r in result.nodes.itertuples() if r.variable in b["members"] for p in r.parents]
        rows.append(dict(variable=b["pseudo"], depth=b["depth"],
                         parents=tuple(dict.fromkeys(owner.get(p, p) for p in parents))))
    kept = {}
    skipped = []
    for d in links.to_dict("records"):
        if d["kind"] == "interaction" and any(m in owner for m in d["members"]):
            skipped.append(d)                             # placed beside its pair afterwards
            continue
        d["members"] = tuple(dict.fromkeys(owner.get(m, m) for m in d["members"]))
        d["source"] = owner.get(d["source"], d["source"]) if d["kind"] == "unique" else (
            d["members"][0] if d.get("origin") == "declared" else d["source"])
        d["target"] = owner.get(d["target"], d["target"])
        if d["kind"] != "interaction" and d["target"] in d["members"]:
            continue
        key = (d["depth"], d["target"], d["kind"], d["members"])
        if key not in kept or d["r2_median"] > kept[key]["r2_median"]:
            kept[key] = d
    collapsed_links = pd.DataFrame(list(kept.values()), columns=links.columns)
    collapsed = replace(result, nodes=pd.DataFrame(rows, columns=result.nodes.columns))
    pos, ring, candidate, junctions = _layout(collapsed, collapsed_links, replace(st, dodge_nodes=False))

    # 2. block shapes and the room they need. Members go in a row when the variables that predict them lie in
    # much the same direction (so those arrows run side by side, not across other members), else on a ring.
    def outside_neighbours(v):
        found = [d["source"] for d in links.to_dict("records")
                 if d["kind"] == "unique" and d["target"] == v and d["source"] in pos]
        found += [d["target"] for d in links.to_dict("records")
                  if d["kind"] == "unique" and d["source"] == v and d["target"] in pos and d["target"] not in owner]
        return found

    for b in blocks.values():
        m = len(b["members"])
        b["centre"] = np.array(pos.pop(b["pseudo"]), float)
        ring.pop(b["pseudo"], None)
        for v in b["members"]:
            ring[v] = b["depth"]
        if b["pseudo"] in candidate:
            candidate.discard(b["pseudo"])
            candidate.update(b["members"])
        t = np.array(pos[b["target"]], float) if b["target"] in pos else np.zeros(2)
        toward = t - b["centre"]
        b["toward"] = toward / (np.linalg.norm(toward) + 1e-12)
        units = []
        for v in b["members"]:
            for q in outside_neighbours(v):
                gap = np.array(pos[q], float) - b["centre"]
                units.append(gap / (np.linalg.norm(gap) + 1e-12))
        dominant = np.mean(units, axis=0) if units else np.zeros(2)
        b["mode"] = "row" if m == 2 or (m >= 3 and float(np.linalg.norm(dominant)) >= .55) else "ring"
        if b["mode"] == "row":
            direction = b["toward"] if m == 2 else dominant / np.linalg.norm(dominant)
            b["axis"] = np.array([-direction[1], direction[0]])
            b["half"] = (m - 1) * b["spacing"] / 2
            b["w"] = b["foot"] + b["pad"]
            b["reach"] = b["half"] + b["w"]                  # bounding radius
        else:
            b["radius_ring"] = b["spacing"] / (2 * math.sin(math.pi / m))
            b["w"] = b["radius_ring"] + b["foot"] + b["pad"]
            b["reach"] = b["w"]
    pinned_names = {outcome}

    def clearance(name):
        return (OUTCOME_R if name == outcome else NODE_R) * ns + .25 * ns

    for _ in range(80):
        moved = False
        for b in blocks.values():                         # room for the arrow into the block's target
            t = np.array(pos[b["target"]], float) if b["target"] in pos else np.zeros(2)
            need = b["reach"] + clearance(b["target"]) + 1.2 * ns
            gap = b["centre"] - t
            dist = float(np.linalg.norm(gap))
            if dist < need:
                b["centre"] = t + (gap / dist if dist > 1e-9 else np.array([0.0, -1.0])) * need
                moved = True
            for v, p in pos.items():                      # other nodes stay clear of the whole block
                if v == b["target"] or v in owner:
                    continue
                gap = np.array(p, float) - b["centre"]
                dist = float(np.linalg.norm(gap))
                need = b["reach"] + foot + .2 * ns
                if dist < need:
                    away = gap / dist if dist > 1e-9 else np.array([1.0, 0.0])
                    if v in pinned_names:
                        b["centre"] = b["centre"] - away * (need - dist)
                    else:
                        pos[v] = tuple(b["centre"] + away * need)
                    moved = True
        others = list(blocks.values())
        for i in range(len(others)):
            for j in range(i + 1, len(others)):
                a, c = others[i], others[j]
                gap = c["centre"] - a["centre"]
                dist = float(np.linalg.norm(gap))
                need = a["reach"] + c["reach"] + .3 * ns
                if dist < need:
                    away = gap / dist if dist > 1e-9 else np.array([1.0, 0.0])
                    a["centre"] = a["centre"] - away * (need - dist) / 2
                    c["centre"] = c["centre"] + away * (need - dist) / 2
                    moved = True
        if not moved:
            break

    # 3. members around the block's centre, each turned toward the variables that predict it
    geometry = {}
    for name, b in blocks.items():
        members, m, centre = b["members"], len(b["members"]), b["centre"]
        t = np.array(pos[b["target"]], float) if b["target"] in pos else np.zeros(2)
        toward = t - centre
        toward = toward / (np.linalg.norm(toward) + 1e-12)
        wants = {}
        for v in members:
            vec = np.zeros(2)
            for d in links.to_dict("records"):
                if d["kind"] == "unique" and d["target"] == v and d["source"] in pos:
                    vec += np.array(pos[d["source"]], float) - centre
                elif d["kind"] == "unique" and d["source"] == v and d["target"] in pos and d["target"] not in owner:
                    vec += np.array(pos[d["target"]], float) - centre
            wants[v] = vec if np.linalg.norm(vec) > 1e-9 else -toward
        if b["mode"] == "row":
            if m == 2:
                direction = toward
            else:                                         # recomputed now the block has settled
                units = [(np.array(pos[q], float) - centre) / (np.linalg.norm(np.array(pos[q], float) - centre) + 1e-12)
                         for v in members for q in outside_neighbours(v)]
                direction = np.mean(units, axis=0) if units else toward
                direction = direction / (np.linalg.norm(direction) + 1e-12)
            b["axis"] = axis = np.array([-direction[1], direction[0]])
            order = sorted(members, key=lambda v: float(np.dot(wants[v], axis)))
            at = {v: centre + axis * (i - (m - 1) / 2) * b["spacing"] for i, v in enumerate(order)}
            a_end, b_end = centre - axis * b["half"], centre + axis * b["half"]
        else:
            desired = {v: math.atan2(wants[v][1], wants[v][0]) for v in members}
            order = sorted(members, key=lambda v: desired[v])
            base = math.atan2(toward[1], toward[0])
            best = None
            for offset in (0.0, math.pi / m):
                for shift in range(m):
                    cost = 0.0
                    for i, v in enumerate(order):
                        slot = base + offset + 2 * math.pi * ((i + shift) % m) / m
                        cost += abs((slot - desired[v] + math.pi) % (2 * math.pi) - math.pi)
                    if best is None or cost < best[0] - 1e-9:
                        best = (cost, offset, shift)
            _, offset, shift = best
            at = {v: centre + b["radius_ring"] * np.array([math.cos(base + offset + 2 * math.pi * ((i + shift) % m) / m),
                                                           math.sin(base + offset + 2 * math.pi * ((i + shift) % m) / m)])
                  for i, v in enumerate(order)}
            a_end = b_end = centre
        for v, p in at.items():
            pos[v] = (float(p[0]), float(p[1]))
        axis = b.get("axis", np.array([1.0, 0.0]))
        half = b.get("half", 0.0)
        geometry[name] = dict(a=a_end, b=b_end, w=b["w"], centre=centre, axis=axis, half=half,
                              label=(centre if b["mode"] == "ring" else
                                     centre - toward * (_stadium_reach(-toward, axis, half, b["w"]) + .14 * ns)),
                              reach=b["reach"], toward=toward)

    # 4. interactions that touch a block member sit between their pair, a third of the way to the target
    for d in skipped:
        a, c = (np.array(pos[v], float) for v in d["members"])
        t = np.array(pos[d["target"]], float)
        mid = (a + c) / 2
        junctions[_link_key(pd.Series(d))] = tuple(mid + (t - mid) / 3)

    if st.dodge_nodes:
        fitted = {r.target for r in result.fit.itertuples() if r.network_size > 0}
        pos, junctions = _dodge_node_positions(pos, junctions, links, {outcome}, fitted, st,
                                               pinned={outcome, *owner})
    return pos, ring, candidate, junctions, geometry


def plot_explore(result: ExploreResult, path=None, *, confirmation: pd.DataFrame | None = None,
                 confirmation_fit: pd.DataFrame | None = None, style: GraphStyle | None = None, **settings):
    """Draw the radial network; return its figure or save to the requested path.

    GraphStyle fields may also be supplied as keyword settings. Confirmation
    tables mark confirmed links and show fit on the independent data.
    """
    return _plot_explore(result, path, confirmation=confirmation, confirmation_fit=confirmation_fit,
                         style=style, **settings)


def _plot_explore(result: ExploreResult, path=None, *, confirmation: pd.DataFrame | None = None,
                  confirmation_fit: pd.DataFrame | None = None, style: GraphStyle | None = None,
                  axes=None, _overlay=None, **settings):
    """Draw the network; save it to ``path`` if given, else return the figure.

    ``style`` is a ``GraphStyle``; ``settings`` override its fields, so
    ``plot_explore(result, spacing=.8, node_size=1.2, show_flagged=False)`` works
    without building one. With ``confirmation`` / ``confirmation_fit`` (from
    ``opennet.confirm``), confirmed links get a check mark and targets their R² on
    the new data.
    """
    st = _style(style, settings)
    ns, ew, fs = st.node_size, st.edge_width, st.label_size
    node_r, outcome_r = st.node_r(), OUTCOME_R * ns
    import matplotlib
    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Polygon, RegularPolygon, Wedge

    # a solid outline around label text keeps it readable over edges
    halo = ([patheffects.withStroke(linewidth=st.label_outline_width, foreground=st.label_outline)]
            if st.label_outline_width > 0 else [])
    links = _drawn(result.links, st.show_flagged, st.show_flagged_interactions)
    if not len(links):
        links = pd.DataFrame(columns=["depth", "target", "source", "kind", "members", "tier", "pass_rate",
                                      "r2_median"])
    outcome = result.settings.get("outcome") or result.nodes.variable.iloc[0]
    summary = _summary_blocks(links, st) if _overlay is None and axes is None else set()
    pseudo_info, matrices, member_fit = {}, {}, {}
    if summary:
        fit_by = {r.target: (r.r2_network, r.network_size) for r in result.fit.itertuples()}
        member_fit = {m: fit_by[m][0] for b in links[links.origin.eq("declared")].itertuples() if b.block in summary
                      for m in b.members if m in fit_by and fit_by[m][1] > 0}
        result, links, pseudo_info, matrices = _collapse_summary_blocks(result, links, summary)
    blocked = _block_layout(result, links, st, outcome) if _overlay is None else None
    if blocked is not None:
        pos, ring, candidate, junctions, block_shapes = blocked
    else:
        block_shapes = {}
        pos, ring, candidate, junctions = (_layout(result, links, st) if _overlay is None
                                          else _outcome_layout(result, links, st, _overlay))
    block_members = {m for r in links.itertuples() if getattr(r, "origin", None) == "declared" and not _overlay
                     for m in r.members}
    roots = set(_overlay["colors"]) if _overlay else {outcome}

    verdict = {}
    if confirmation is not None:
        for c in confirmation.itertuples():
            key = _link_key(c) if _overlay else (int(c.depth), c.target, c.source)
            verdict[key] = None if pd.isna(c.p) else bool(c.confirmed)

    fit = {r.target: r.r2_network for r in result.fit.itertuples()}
    sizes = {r.target: r.network_size for r in result.fit.itertuples()}
    covariates = set(result.settings.get("covariates", ()))
    new = ({r.target: r.r2_network for r in confirmation_fit.itertuples() if pd.notna(r.r2_network)}
           if confirmation_fit is not None else {})
    fit_text = {v: (f"R$^2$ (D/C): {_apa(fit[v])} / {_apa(new[v])}" if v in new
                    else f"R$^2$ (D): {_apa(fit[v])}")
                for v in fit if sizes.get(v, 0) > 0}
    if _overlay:
        fit_text = dict(_overlay["fit_labels"])
    n_folds = int(result.settings.get("folds", 10)) * int(result.settings.get("repeats", 1))
    if not st.show_r2:                                # no node R²: no rings, no R² labels, no R² legend
        fit, sizes, new, fit_text, member_fit = {}, {}, {}, {}, {}

    signs = {}
    if st.show_direction and not _overlay and len(getattr(result, "directions", ())):
        for d in result.directions.itertuples():
            if d.direction in ("positive", "negative"):
                signs[(int(d.depth), d.target, d.source)] = d.direction
            elif d.direction == "mixed":                  # the majority sign counts only when enough fits agree
                majority = ("positive" if d.n_positive > d.n_negative else
                            "negative" if d.n_negative > d.n_positive else None)
                signs[(int(d.depth), d.target, d.source)] = (
                    majority if majority and d.agreement >= st.direction_agreement else "mixed")

    def direction_for(r):
        """The drawn sign of a link: "positive", "negative", "mixed" or None (no sign to show)."""
        if not signs or r.kind != "unique":
            return None
        if r.target in pseudo_info:                       # one arrow standing for several members
            cells = dict(matrices[pseudo_info[r.target][0]]["rows"]).get(r.source, {})
            found = {signs.get((int(r.depth), m, r.source)) for m in cells}
        else:
            found = {signs.get((int(r.depth), r.target, r.source))}
        if not found or None in found:
            return None
        return found.pop() if len(found) == 1 else "mixed"

    def label_for(r):
        override = getattr(r, "label_override", None)
        text = override if isinstance(override, str) else f"{_apa(r.r2_median)} ({_passes(r.pass_rate, n_folds)})"
        mark = DIRECTION_MARKS.get(direction_for(r), "")
        tick = " ✓" if not isinstance(override, str) and st.show_confirmation and verdict.get(_link_key(r)) else ""
        return mark + text + tick

    edge_slots = {}
    if _overlay:
        for r in links.itertuples():
            if r.kind != "interaction":
                for m in r.members:
                    edge_slots.setdefault(frozenset((m, r.target)), []).append(_link_key(r))

    def lane_of(source, relation):
        """How far a fanned edge bows out: 0 for a straight edge."""
        slots = edge_slots.get(frozenset((source, relation.target)), [])
        if len(slots) < 2 or _link_key(relation) not in slots:
            return 0.0
        lane = (slots.index(_link_key(relation)) - (len(slots) - 1) / 2) * .32
        return -lane if str(source) > str(relation.target) else lane

    def labelled(tier_):
        return st.edge_labels == "all" or (st.edge_labels == "kept" and tier_ == "kept")

    spots = {}
    if st.dodge_nodes:                         # make room for every label on its own edge or node
        specs = [dict(kind="node", key=("node", v), anchor=v, text=text,
                      fontsize=7.5 * st.fit_label_size)
                 for v, text in fit_text.items()]
        for r in links.itertuples():
            if not labelled(r.tier) or getattr(r, "origin", None) == "declared":
                continue                           # a members-view block's label is placed on its own edge
            source = _link_key(r) if r.kind == "interaction" else r.members[0]
            specs.append(dict(kind="edge", key=("edge", _link_key(r)), source=source, target=r.target,
                              text=label_for(r), fontsize=8,
                              lane=lane_of(source, r) if r.kind != "interaction" else 0.0))
        fitted = {v for v in fit if sizes.get(v, 0) > 0}
        pos, junctions, spots = _make_label_room(pos, junctions, specs, links, roots, fitted, st,
                                                 pinned=() if _overlay else {outcome, *block_members})
    corners = [p for g in block_shapes.values() for p in _stadium(g["a"], g["b"], g["w"])[::6]]
    xy = np.array(list(pos.values()) + list(junctions.values()) + corners)
    pad = .7 + 1.3 * node_r + .25 * fs
    lo, hi = xy.min(axis=0) - pad, xy.max(axis=0) + pad
    span = hi - lo
    scale = float(np.clip(9.5 / max(span), .6, .95))       # inches per unit
    points = scale * 72                                    # points per unit
    if axes is None and matrices:
        gw, gh = max(6.5, span[0] * scale + .6), max(5.5, span[1] * scale + 1.9)
        dims = [(1.9 + .72 * len(d["members"]) + .09 * max(len(q) for q, _ in d["rows"] or [("", 0)]),
                 .62 * (len(d["rows"]) + 3) + 1.1) for d in matrices.values()]
        mw = max(w for w, _ in dims)                       # matrices go to the graph's right, stacked
        heights = [h for _, h in dims]
        fig = plt.figure(figsize=(gw + mw, max(gh, sum(heights) + 1.0)))
        grid = fig.add_gridspec(1, 2, width_ratios=[gw, mw], wspace=.04)
        ax = fig.add_subplot(grid[0, 0])
        sub = grid[0, 1].subgridspec(len(heights) + 1, 1,
                                     height_ratios=[*heights, max(.1, fig.get_figheight() - sum(heights))],
                                     hspace=.25)
        for i, (name, data) in enumerate(matrices.items()):
            _draw_block_matrix(fig.add_subplot(sub[i]), name, data, member_fit, n_folds, fs)
    elif axes is None:
        fig, ax = plt.subplots(figsize=(max(6.5, span[0] * scale + .6), max(5.5, span[1] * scale + 1.9)))
    else:
        fig, ax = axes.figure, axes
    ax.set_aspect("equal")

    def rim(v, source=None):
        """Distance from a node's centre to where an arrow into it should stop."""
        if v in pseudo_info and source in pos:         # a block is a square: the edge depends on the direction
            u = np.array(pos[source], float) - np.array(pos[v], float)
            u /= np.linalg.norm(u) + 1e-12
            half = BLOCK_SCALE * node_r
            return min(half / max(abs(u[0]), abs(u[1]), 1e-9), 1.38 * half) + .05 * ns
        rad = outcome_r if v in roots else node_r
        return rad + (.22 * ns if v in fit and sizes.get(v, 0) > 0 else .04 * ns)

    annotations = []

    def edge(a, b, tier_, r2, color, label=None, lw=None, head=None, relation=None, member=None):
        """A line from a to b, behind the nodes; with ``head``, an arrowhead that far short of b."""
        label = label if labelled(tier_) else None
        style = "-" if tier_ == "kept" else (0, (4, 2.5))
        shade = color if tier_ == "kept" else _soft(color)
        width = (lw or _width(r2)) * ew
        control = None
        if _overlay:
            source = member if member is not None else relation.source if relation else None
            slots = edge_slots.get(frozenset((source, relation.target)), []) if relation else []
            slot = slots.index(_link_key(relation)) if relation and _link_key(relation) in slots else 0
            if len(slots) > 1:
                # Fan shared edges into distinct curves while retaining the
                # ordinary stroke and separate triangle arrowhead.
                a, b = np.array(a, float), np.array(b, float)
                delta = b - a
                normal = np.array([-delta[1], delta[0]])
                if str(source) > str(relation.target):
                    normal *= -1
                lane = slot - (len(slots) - 1) / 2
                control = (a + b) / 2 + normal * lane * .32

        def curve_at(t):
            return (1 - t) ** 2 * a + 2 * (1 - t) * t * control + t ** 2 * b

        if control is None:
            line, = ax.plot([a[0], b[0]], [a[1], b[1]], color=shade, ls=style,
                            lw=width, solid_capstyle="round", zorder=1.5 if tier_ == "kept" else 1)
        else:
            from matplotlib.path import Path as DrawingPath
            from matplotlib.patches import PathPatch
            curve = DrawingPath([a, control, b], [DrawingPath.MOVETO, DrawingPath.CURVE3, DrawingPath.CURVE3])
            line = ax.add_patch(PathPatch(curve, fill=False, color=shade, ls=style, lw=width,
                                          capstyle="round", zorder=1.5 if tier_ == "kept" else 1))
        if head is not None:
            u = np.array(b, float) - np.array(a, float)
            length = float(np.linalg.norm(u))
            if length > head + .05:
                u /= length
                n = np.array([-u[1], u[0]])
                size = (.15 + .032 * width) * ns                 # the head grows with the line so it stays visible on thick edges
                tip = np.array(b) - u * head
                if control is not None:
                    # Locate the tip at the node's rim and align the original
                    # triangle with the local tangent, not the end-to-end chord.
                    lo_t, hi_t = 0.0, 1.0
                    for _ in range(30):
                        t = (lo_t + hi_t) / 2
                        if np.linalg.norm(curve_at(t) - b) > head:
                            lo_t = t
                        else:
                            hi_t = t
                    t = (lo_t + hi_t) / 2
                    tip = curve_at(t)
                    u = 2 * ((1 - t) * (control - a) + t * (b - control))
                    u /= np.linalg.norm(u) + 1e-12
                    n = np.array([-u[1], u[0]])
                ax.add_patch(Polygon([tip, tip - u * size + n * size * .55, tip - u * size - n * size * .55],
                                     closed=True, fc=shade, ec="none", zorder=2))
        if label:
            t = .55                                    # nearer the outer end, where edges are spread out
            x, y = b[0] + t * (a[0] - b[0]), b[1] + t * (a[1] - b[1])
            if control is not None:
                x, y = curve_at(1 - t)
            if relation is not None and ("edge", _link_key(relation)) in spots:
                x, y = spots[("edge", _link_key(relation))]
            artist = ax.text(x, y, label, fontsize=8 * fs, ha="center", va="center", color=color, zorder=5,
                             path_effects=halo)
            locations = np.linspace(.08, .92, 43)
            samples = (np.array([curve_at(t) for t in locations]) if control is not None else
                       np.array([(1 - t) * np.asarray(a) + t * np.asarray(b) for t in locations]))
            source_name = member if member is not None else getattr(relation, "source", None)
            start_radius = ((outcome_r if source_name in roots else node_r) +
                            (.15 * ns if sizes.get(source_name, 0) > 0 else .04 * ns)
                            if source_name in pos else .22 * ns)
            if source_name in pseudo_info:                # the edge leaves a square block: where depends on direction
                u = np.asarray(b, float) - np.asarray(a, float)
                u = u / (np.linalg.norm(u) + 1e-12)
                half = BLOCK_SCALE * node_r
                start_radius = min(half / max(abs(u[0]), abs(u[1]), 1e-9), 1.38 * half) + .05 * ns
            visible = ((np.linalg.norm(samples - a, axis=1) > start_radius) &
                       (np.linalg.norm(samples - b, axis=1) > (head or 0)))
            annotations.append(dict(text=artist, kind="edge", points=samples, own=line,
                                    visible_points=samples[visible], direction=np.asarray(b) - a))

    for r in links.itertuples():
        target = pos[r.target]
        members = list(r.members)
        color = (KEPT if len(getattr(r, "shared_outcomes", ())) > 1 else
                 _overlay["colors"][r.root_outcome]) if _overlay else None
        if r.kind == "unique":
            edge(pos[r.source], target, r.tier, r.r2_median,
                 color or DIRECTION_COLORS.get(direction_for(r), KEPT), label_for(r),
                 head=rim(r.target, r.source), relation=r)
        elif r.kind == "shared" and getattr(r, "origin", None) == "declared" and r.block in block_shapes:
            # A declared block is one unit: an outline around all its members, and a single edge from the
            # outline to the target. It does not look like separate edges from each member.
            g = block_shapes[r.block]
            ax.add_patch(Polygon(_stadium(g["a"], g["b"], g["w"]), closed=True, fc=_soft(SHARED, .88),
                                 ec=SHARED, lw=1.6, zorder=.4))
            ax.text(*g["label"], r.block, fontsize=7.5 * fs, ha="center", va="center", color=SHARED,
                    zorder=5, style="italic", path_effects=halo)
            toward = np.array(target, float) - g["centre"]
            toward = toward / (np.linalg.norm(toward) + 1e-12)
            start = g["centre"] + toward * _stadium_reach(toward, g["axis"], g["half"], g["w"])   # leave the outline
            edge(start, target, r.tier, r.r2_median, SHARED, None, lw=_width(r.r2_median) * .75,
                 head=rim(r.target), relation=r)
            if labelled(r.tier):                       # beside the arrow, so the label never hides its head
                mid = (start + np.array(target, float)) / 2
                u = np.array(target, float) - start
                u /= np.linalg.norm(u) + 1e-12
                n = np.array([-u[1], u[0]])
                if n[1] < -1e-9 or (abs(n[1]) < 1e-9 and n[0] < 0):
                    n = -n                             # the side facing up (or right), clear of the outcome
                spot = mid + n * .2 * ns
                ax.text(spot[0], spot[1], label_for(r), fontsize=8 * fs, color=SHARED, zorder=5,
                        ha="left" if n[0] > .4 else "right" if n[0] < -.4 else "center",
                        va="bottom" if n[1] > .4 else "top" if n[1] < -.4 else "center", path_effects=halo)
        elif r.kind == "shared":
            pts = np.array([pos[m] for m in members])
            for i in range(len(pts) - 1):              # band joining the members
                ax.plot(pts[i:i + 2, 0], pts[i:i + 2, 1], color=color or SHARED, alpha=.18, lw=.8 * node_r * points,
                        solid_capstyle="round", zorder=.5)
            for i, m in enumerate(members):           # one edge per member, labelled once
                edge(pos[m], target, r.tier, r.r2_median, color or SHARED, label_for(r) if i == 0 else None,
                     lw=_width(r.r2_median) * .75, head=rim(r.target), relation=r, member=m)
        else:
            mark = junctions[_link_key(r)]
            for m in members:                         # the pair: always solid
                edge(pos[m], mark, "kept", 0, color or INTERACTION, lw=1.6)
            edge(mark, target, r.tier, r.r2_median, color or INTERACTION, label_for(r),
                 head=rim(r.target), relation=r)
            fill = (color or INTERACTION) if r.tier == "kept" else _soft(color or INTERACTION, .3)
            ax.add_patch(RegularPolygon(mark, numVertices=4, radius=.2 * ns, orientation=0, fc=fill, ec="white",
                                        lw=1.2, zorder=4))
            # name the pair beside the diamond, on the side away from the target
            away = np.array(mark) - np.array(target)
            away = away / (np.linalg.norm(away) + 1e-12)
            normal = np.array([-away[1], away[0]])
            spot = np.array(mark) + (.14 * ns + .2 * fs) * normal + .12 * ns * away
            artist = ax.text(*spot, "·".join(members), fontsize=7.5 * fs, ha="center", va="center",
                             color=color or INTERACTION, zorder=5, path_effects=halo)
            annotations.append(dict(text=artist, kind="node", anchor=mark, radius=.22 * ns))

    node_labels = []
    neighbours = {}                               # where each node's edges leave it, to place its fit label
    for r in links.itertuples():
        far = [junctions[_link_key(r)]] if r.kind == "interaction" else \
            [pos[m] for m in r.members]
        neighbours.setdefault(r.target, []).extend(far)
        for m in r.members:
            neighbours.setdefault(m, []).append(junctions.get(_link_key(r), pos[r.target]))
    for v, (x, y) in pos.items():
        if v in pseudo_info:                          # a declared block: one square node, dimensions kept apart
            from matplotlib.patches import FancyBboxPatch
            name, size = pseudo_info[v]
            half = BLOCK_SCALE * node_r
            ax.add_patch(FancyBboxPatch((x - half, y - half), 2 * half, 2 * half,
                                        boxstyle=f"round,pad=0,rounding_size={.38 * half}",
                                        fc=DEPTH_FILL[min(ring[v], len(DEPTH_FILL) - 1)], ec=SHARED, lw=2.4,
                                        zorder=3))
            title_text = ax.text(x, y + .2 * half,
                                 _node_display_label(name, st.wrap_node_labels, st.abbreviate_node_labels),
                                 fontsize=8 * fs, ha="center", va="center", zorder=6, color=INK,
                                 fontweight="bold")
            node_labels.append(dict(artist=title_text, x=x, y=y + .2 * half, rad=1.2 * half, base=8 * fs,
                                    candidates=_label_candidates(name, st)))
            ax.text(x, y - .62 * half, f"{size} dims", fontsize=7 * fs, ha="center", va="center", zorder=6,
                    color=SHARED)
            continue
        is_outcome = v in roots
        rad = outcome_r if is_outcome else node_r
        covariate = v in covariates
        grey = v in candidate and not covariate
        fill = (COVARIATE_FILL if covariate else "#f4f5f7" if grey
                else INK if _overlay and is_outcome else DEPTH_FILL[1] if _overlay
                else DEPTH_FILL[min(ring[v], len(DEPTH_FILL) - 1)])
        ax.add_patch(Circle((x, y), rad, fc=fill, ec=COVARIATE_EDGE if covariate else MUTED if grey else INK,
                            lw=.9 if grey else 1.2, ls=(0, (2, 1.5)) if grey else "-", zorder=3))
        if v in fit and sizes.get(v, 0) > 0:           # network-fit ring: share filled = held-out R²
            ax.add_patch(Wedge((x, y), rad + .13 * ns, 0, 360, width=.08 * ns, fc="#e9ecef", ec="none",
                               zorder=3))
            share = float(np.clip(fit[v], 0, 1))
            if share > 0:
                ax.add_patch(Wedge((x, y), rad + .13 * ns, 90 - 360 * share, 90, width=.08 * ns, fc=FIT,
                                   ec="none", zorder=3.5))
        if v in fit_text:
            text = fit_text[v]
            if ("node", v) in spots:               # the spot reserved for it while laying out
                artist = ax.text(*spots[("node", v)], text, fontsize=7.5 * fs * st.fit_label_size, ha="center", va="center",
                                 color=FIT, zorder=5, path_effects=halo)
            else:
                # on the side of the node with the most room between its edges (below if free)
                angle = _free_angle([math.atan2(q[1] - y, q[0] - x) for q in neighbours.get(v, [])])
                dist = rad + .2 * ns + .1 * fs
                artist = ax.text(x + dist * math.cos(angle), y + dist * math.sin(angle), text, fontsize=7.5 * fs * st.fit_label_size,
                                 ha="center" if abs(math.cos(angle)) < .38 else ("left" if math.cos(angle) > 0 else "right"),
                                 va="center" if abs(math.sin(angle)) < .38 else ("bottom" if math.sin(angle) > 0 else "top"),
                                 color=FIT, zorder=5, path_effects=halo)
            annotations.append(dict(text=artist, kind="node", anchor=(x, y), radius=rad + .15 * ns,
                                    fit_label=True))
        label = _node_display_label(v, st.wrap_node_labels, st.abbreviate_node_labels)
        label_width = max(map(len, label.splitlines()))
        if is_outcome:
            size_ = 8.0 if 9 <= label_width <= 10 else 8.5
        else:
            size_ = 9 if label_width <= 4 else max(6, 9 - .45 * (label_width - 4))
        artist = ax.text(x, y, label, fontsize=size_ * fs, ha="center", va="center", zorder=6,
                         color="white" if is_outcome else (MUTED if grey else INK),
                         fontweight="bold" if is_outcome else "normal")
        node_labels.append(dict(artist=artist, x=x, y=y, rad=rad, base=(8.5 if is_outcome else 9) * fs,
                                candidates=_label_candidates(v, st)))

    s = result.settings
    split = f", {s['folds']} folds × {s['repeats']} repeats" if s.get("repeats", 1) > 1 else ""
    title = (f"Separate predictive networks  ·  {s['engine']}, N = {s['n']}" if _overlay else
             f"{s['outcome']}  ·  {s['engine']}, N = {s['n']}{split}")
    if st.show_title:
        ax.set_title(title, fontsize=13 * fs, color=INK, pad=12,
                     loc="center")
    handles = [Line2D([], [], color=KEPT, lw=2.5, label=f"kept (≥ {s['keep']:.0%} of folds)")]
    if st.show_flagged:
        handles.append(Line2D([], [], color=_soft(KEPT), lw=2.5, ls=(0, (4, 2.5)),
                              label=f"flagged (≥ {s['flag']:.0%})"))
    shown = {direction_for(r) for r in links.itertuples()} - {None}
    for name, label in (("positive", "positive sign (+)"), ("negative", "negative sign (−)"),
                        ("mixed", "mixed sign (±)")):
        if name in shown:
            handles.append(Line2D([], [], color=DIRECTION_COLORS[name], lw=2.5, label=label))
    kinds = set(links.kind)                       # list only what is drawn
    block_rows = links.origin.eq("declared") if "origin" in links else pd.Series(False, index=links.index)
    automatic_shared = bool(((links.kind == "shared") & ~block_rows).any())
    if "shared" in kinds and (automatic_shared or _overlay):
        handles.append(Line2D([], [], color=INK if _overlay else SHARED, lw=7, alpha=.3,
                              label="shared group") if _overlay else
                       Line2D([], [], color=SHARED, lw=2.5, label="shared group"))
    declared = "origin" in links and bool(links.origin.eq("declared").any())
    if declared:
        handles.append(Line2D([], [], lw=0, label="shared group named a priori = declared block"))
    if pseudo_info:
        handles.append(Line2D([], [], lw=0, marker="s", markersize=9, markerfacecolor=DEPTH_FILL[1],
                              markeredgecolor=SHARED, markeredgewidth=2, label="declared block (dimensions kept apart)"))
    if "interaction" in kinds:
        handles.append(Line2D([], [], color=INK if _overlay else INTERACTION, lw=2.5, marker="D", markersize=6, markeredgecolor="white",
                              label="interaction (◆ joins the pair)"))
    if any(sizes.get(v, 0) > 0 for v in pos):
        handles.append(Line2D([], [], color=FIT, lw=0, marker="o", markersize=9, markerfacecolor="white",
                              markeredgewidth=2.5, label="ring: held-out R² from kept links"))
    if candidate - covariates:
        handles.append(Line2D([], [], color=MUTED, lw=0, marker="o", markersize=9, markerfacecolor="#f4f5f7",
                              markeredgecolor=MUTED, label="flagged only"))
    if covariates & set(pos):
        handles.append(Line2D([], [], lw=0, marker="o", markersize=9, markerfacecolor=COVARIATE_FILL,
                              markeredgecolor=COVARIATE_EDGE, label="covariate (every model; never a target)"))
    for d in sorted({d for v, d in ring.items() if d > 0 and v not in candidate}) if not _overlay else ():
        handles.append(Line2D([], [], lw=0, marker="o", markersize=9, markeredgecolor=INK,
                              markerfacecolor=DEPTH_FILL[min(d, len(DEPTH_FILL) - 1)], label=f"depth {d}"))
    truncation = {} if _overlay else getattr(result, "truncation", {})
    if truncation:
        handles.append(Line2D([], [], lw=0, label=f"depth-limited at max_depth = {truncation['max_depth']}"))
    if _overlay:
        handles = [Line2D([], [], color=color, lw=2.5, label=name)
                   for name, color in _overlay["colors"].items()] + handles
        if any(len(r.shared_outcomes) > 1 for r in links.itertuples()):
            handles.append(Line2D([], [], color=KEPT, lw=2.5, label="shared by several outcomes (same test)"))
    legend = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.01), ncol=3, frameon=False,
                       fontsize=8.5 * fs, handlelength=2.6, columnspacing=1.6)
    note = ("Arrows point from a predictor to the variable it predicts on held-out data, beyond that "
            "variable's other candidates.\nThey show the direction of prediction in this analysis, not of "
            "causation, and are not partial correlations.\n"
            "Label: held-out ΔR² (R² lost; gained, for interactions) and folds passed, e.g. .120 (9/10)" +
            (" (✓ confirmed on new data)" if verdict and st.show_confirmation else "") + ".")
    if shown:
        profile = (getattr(result, "directions", None) is not None and len(result.directions)
                   and bool((result.directions.basis == "ale").any()))
        note += ("\nColour and ± mark the sign of the predictor's " +
                 ("average local effect (ALE) profile" if profile else "coefficient") +
                 " in the target's full model on the discovery sample;\nit describes that fit, is not tested or "
                 "confirmed, and is a conditional association, not a benefit or a cause." +
                 ("\n± also marks a profile that rises and falls." if profile else ""))
    if declared or pseudo_info:
        note += ("\nA declared block shows joint evidence for its members together; it does not mean each "
                 "member is individually supported, and it is not confirmed as a group.")
    if matrices:
        note += ("\nA block is drawn as one node. An arrow into it gives the range of held-out ΔR² over the "
                 "dimensions the variable predicts, and how many;\neach is measured against that dimension, so "
                 "it is not comparable to the block's own ΔR². The matrix gives every value (block-members.csv).")
    if truncation:
        note += (f"\nDepth limit: nodes at depth {truncation['depth']} were not assessed further because "
                 f"max_depth = {truncation['max_depth']}. That is not a failed retention, and deeper "
                 "links were not searched for.")
    if s.get("controls"):
        note += f"\nAll links adjusted for: {', '.join(s['controls'])}."
    if st.abbreviate_node_labels:
        note += ("\nLong node words are shortened and wrapped; all words are retained "
                 "and tables show the full variable names.")
    if _overlay:
        note += "\nColors identify separate outcome analyses; shared nodes do not imply a common depth or joint model."
        if any(len(r.shared_outcomes) > 1 for r in links.itertuples()):
            note += ("\nDark grey edges are tested once and shared by several outcome analyses; "
                     "the tables list which.")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.axis("off")
    ax._open_label_specs = annotations
    if axes is not None:
        return fig
    fig.tight_layout()
    fig.canvas.draw()                              # place optional notes below the graph legend
    _fit_node_labels(ax, fig, node_labels, fs)
    if st.dodge_labels:
        _dodge_annotations(ax, annotations, st)
    box = legend.get_window_extent().transformed(fig.transFigure.inverted())
    note_y = box.y0 - .012
    if st.show_r2_legend and new:
        fig.text(.5, note_y, r"$R^2$ (D/C): Discovery / Confirmation cross-validated fit",
                 ha="center", va="top", fontsize=8.5 * fs, color=FIT)
        note_y -= .024
    if st.show_footnote:
        fig.text(.5, note_y, note, ha="center", va="top", fontsize=8 * fs, color=MUTED,
                 linespacing=1.5)
    if path is not None:
        # a tight box keeps the title, legend and footnote inside the image at any label size
        fig.savefig(path, dpi=st.dpi, facecolor="white", bbox_inches="tight", pad_inches=.3)
        plt.close(fig)
        return Path(path)
    return fig


def _dodge_annotations(ax, annotations, style):
    """Place measured text in local free space without moving graph nodes.

    Edge labels stay on their own edge, anywhere along its visible part, and
    move beside it only when every spot on it is blocked. Node-fit labels stay
    around their own node. Actual font extents, round nodes and fit rings and
    earlier labels are hard obstacles; crossings with other edges (not the
    label's own) and displacement break ties. No labels or analysis rows are lost.
    """
    if not annotations:
        return
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle, Wedge, RegularPolygon, PathPatch
    from matplotlib.transforms import Bbox

    renderer = ax.figure.canvas.get_renderer()
    transform, inverse = ax.transData, ax.transData.inverted()
    pixels = ax.figure.dpi / 72
    padding = (2 + style.label_outline_width / 2) * pixels
    movable = {id(item["text"]) for item in annotations}
    # nodes and fit rings are round: a label may sit in the corner of their bounding box
    discs = []
    for p in ax.patches:
        if isinstance(p, (Circle, Wedge)):
            center = np.asarray(p.center, float)
            radius = p.radius if isinstance(p, Circle) else p.r
            c = transform.transform(center)
            discs.append((*c, np.linalg.norm(transform.transform(center + [radius, 0]) - c) + 2 * pixels))
    discs = np.array(discs).reshape(-1, 3)
    obstacles = [p.get_window_extent(renderer).padded(2 * pixels).extents
                 for p in ax.patches if isinstance(p, RegularPolygon)]
    obstacles += [text.get_window_extent(renderer).padded(2 * pixels).extents
                  for text in ax.texts if id(text) not in movable]
    drawn = [*ax.lines, *(p for p in ax.patches if isinstance(p, PathPatch))]
    paths = [(id(artist), artist.get_transform().transform_path(artist.get_path())) for artist in drawn]
    boundary = ax.get_window_extent(renderer).padded(-2 * pixels)
    measured = []
    for item in annotations:
        box = item["text"].get_window_extent(renderer)
        center = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
        measured.append((item, center, box.width, box.height))
    # Fit labels have a single owning node; longer edge labels need room next.
    measured.sort(key=lambda row: (row[0]["kind"] != "node", -row[2]))
    leaders, colors = [], []
    for item, original, width, height in measured:
        text = item["text"]
        text.set_ha("center")
        text.set_va("center")
        candidates = [(original, None, False)]
        own = id(item.get("own"))
        if item["kind"] == "edge":
            points = transform.transform(item["points"])
            visible_points = transform.transform(item["visible_points"])
            # on the edge first, anywhere along its visible part
            candidates += [(point, None, False) for point in visible_points]
            for i, point in enumerate(points):
                tangent = points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]
                if np.linalg.norm(tangent) < 1e-9:
                    tangent = transform.transform(item["direction"]) - transform.transform([0, 0])
                normal = np.array([-tangent[1], tangent[0]]) / (np.linalg.norm(tangent) + 1e-12)
                # Project the text rectangle onto the edge's normal.
                clearance = (abs(normal[0]) * width + abs(normal[1]) * height) / 2 + padding + 3 * pixels
                for offset in (clearance, -clearance, clearance + 10 * pixels,
                               -clearance - 10 * pixels, clearance + 22 * pixels, -clearance - 22 * pixels):
                    leader = (visible_points[np.argmin(np.linalg.norm(visible_points - point, axis=1))]
                              if len(visible_points) else None)
                    candidates.append((point + normal * offset, leader, True))
        else:
            anchor = transform.transform(item["anchor"])
            radius = np.linalg.norm(transform.transform(np.asarray(item["anchor"]) + [item["radius"], 0]) - anchor)
            preferred = np.arctan2(*(original - anchor)[::-1])
            clearance_steps = ((0, 4 * pixels, 8 * pixels) if item.get("fit_label") else
                               (0, 8 * pixels, 18 * pixels, 32 * pixels))
            for extra in clearance_steps:
                for step in range(24):
                    angle = preferred + step * np.pi / 12
                    direction = np.array([np.cos(angle), np.sin(angle)])
                    support = (abs(direction[0]) * width + abs(direction[1]) * height) / 2
                    center = anchor + direction * (radius + support + padding + 3 * pixels + extra)
                    leader = anchor + direction * (radius + 2 * pixels) if item.get("fit_label") else None
                    candidates.append((center, leader, False))

        blocked = np.array(obstacles).reshape(-1, 4)
        scored = []
        for center, leader_anchor, beside in candidates:
            box = Bbox.from_bounds(center[0] - width / 2 - padding, center[1] - height / 2 - padding,
                                   width + 2 * padding, height + 2 * padding)
            dx = np.maximum(0, np.minimum(box.x1, blocked[:, 2]) - np.maximum(box.x0, blocked[:, 0]))
            dy = np.maximum(0, np.minimum(box.y1, blocked[:, 3]) - np.maximum(box.y0, blocked[:, 1]))
            overlaps = dx * dy
            visible = Bbox.intersection(box, boundary)
            outside = box.width * box.height - (visible.width * visible.height if visible else 0)
            # an edge label stays on its own edge unless every spot there is blocked;
            # crossing its own edge is not a crossing
            near = np.clip(discs[:, :2], [box.x0, box.y0], [box.x1, box.y1])
            rings = np.maximum(0, discs[:, 2] - np.linalg.norm(discs[:, :2] - near, axis=1))
            outside_count = 0 if item.get("fit_label") else int(outside > 1e-6)
            outside_area = 0 if item.get("fit_label") else max(outside, 0)
            score = (int((overlaps > 1e-6).sum() + (rings > 1e-6).sum()) + outside_count, beside,
                     float(overlaps.sum() + rings.sum() * box.height + outside_area))
            scored.append((score, float(np.linalg.norm(center - original)), center, leader_anchor, box))
        # crossings (the slow part) only break ties among the best spots
        top = min(row[0] for row in scored)
        candidates = (row for row in scored if row[0] == top)
        if item.get("fit_label"):
            # Prefer horizontal spots, then the side with more room in the figure.
            best = min(candidates, key=lambda row: (
                abs(row[2][1] - anchor[1]),
                -min(row[4].x0 - boundary.x0, boundary.x1 - row[4].x1,
                     row[4].y0 - boundary.y0, boundary.y1 - row[4].y1),
                sum(path.intersects_bbox(row[4], filled=False) for key, path in paths if key != own),
                row[1],
            ))
        else:
            best = min(candidates, key=lambda row: (
                sum(path.intersects_bbox(row[4], filled=False) for key, path in paths if key != own), row[1]
            ))
        _, _, center, leader_anchor, box = best
        text.set_position(inverse.transform(center))
        obstacles.append(box.extents)
        if leader_anchor is not None and np.linalg.norm(center - original) > 8 * pixels:
            end = np.clip(leader_anchor, [box.x0, box.y0], [box.x1, box.y1])
            if np.linalg.norm(end - leader_anchor) > 4 * pixels:
                leaders.append(inverse.transform([leader_anchor, end]))
                colors.append(text.get_color())
    if leaders:
        ax.add_collection(LineCollection(leaders, colors=colors, linewidths=.8, alpha=.75, zorder=4),
                          autolim=False)


def _soft(hex_color: str, amount: float = .45) -> str:
    """A lighter tint of a colour, for flagged (dashed) edges."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02x}" for c in rgb)


def plot_outcomes(result: MultiOutcomeResult, layout: Literal["facets", "combined"] = "facets",
                  path: str | Path | None = None, style: GraphStyle | None = None) -> Figure | Path:
    """Plot separate outcome networks as radial facets or an outcome-colored overlay.

    Args:
        result: A ``MultiOutcomeResult`` from ``analyze(outcomes=[...])``.
        layout: ``"facets"`` (default) draws one panel per outcome; ``"combined"``
            overlays all outcomes in one graph, coloured by outcome. The overlay
            combines separate predictive analyses and does not model correlated
            outcome errors.
        path: File to save the figure to. ``None`` returns the matplotlib Figure
            instead. Requires the ``visualization`` extra.
        style: A ``GraphStyle`` controlling sizes, labels and colours.

    Returns:
        The saved ``Path`` when ``path`` is given, otherwise the ``Figure``.
    """
    if layout not in ("facets", "combined"):
        raise ValueError("layout must be 'facets' or 'combined'")
    if not result.by_outcome:
        raise ValueError("at least one outcome network is required")
    st = _style(style, {})
    import matplotlib
    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if layout == "facets":
        count = len(result.by_outcome)
        columns = min(count, 2)
        rows = math.ceil(count / columns)
        panel_style = replace(st, spacing=st.spacing * 1.3)
        widths, heights = [], []
        for split in result.by_outcome.values():
            drawn = _drawn(split.exploration.links, st.show_flagged, st.show_flagged_interactions)
            positions, _, _, junctions = _layout(split.exploration, drawn, panel_style)
            points = np.array(list(positions.values()) + list(junctions.values()))
            span = np.ptp(points, axis=0) + 2 * (.7 + 1.3 * st.node_r() + .25 * st.label_size)
            scale = float(np.clip(9.5 / max(span), .6, .95))
            widths.append(max(7.5, span[0] * scale + 1.5))
            heights.append(max(4.5, span[1] * scale + 2))
        fig, axes = plt.subplots(rows, columns,
                                 figsize=(max(widths) * columns, max(heights) * rows + .7), squeeze=False)
        for ax, split in zip(axes.flat, result.by_outcome.values()):
            _plot_explore(split.exploration, confirmation=split.confirmation,
                          confirmation_fit=split.fit, style=panel_style, axes=ax)
        for ax in list(axes.flat)[count:]:
            fig.delaxes(ax)
        if st.show_title:
            fig.suptitle("Separate predictive outcome networks", fontsize=15 * st.label_size)
        has_confirmation_fit = ("r2_network" in result.fit and result.fit.r2_network.notna().any())
        show_fit_key = st.show_r2_legend and has_confirmation_fit
        bottom = .18 if st.show_footnote and show_fit_key else .14 if st.show_footnote else .10 if show_fit_key else .04
        fig.subplots_adjust(top=.91 if st.show_title else .98, bottom=bottom, hspace=.42, wspace=.2)
        if show_fit_key:
            fig.text(.5, .075, r"$R^2$ (D/C): Discovery / Confirmation cross-validated fit",
                     ha="center", fontsize=8.5 * st.label_size, color=FIT)
        if st.show_footnote:
            fig.text(.5, .035, "Each panel has its own root and depth ordering. Arrows show prediction, not causation.\n"
                     "Edge labels: held-out ΔR² and folds passed. " +
                     ("✓ marks confirmation. " if st.show_confirmation else "") + "Node rings show held-out R².",
                     ha="center", fontsize=9 * st.label_size, color=MUTED)
        if st.dodge_labels:
            fig.canvas.draw()
            for ax in fig.axes:
                _dodge_annotations(ax, ax._open_label_specs, st)
    else:
        fig = _plot_outcome_overlay(result, st)
    if path is not None:
        fig.savefig(path, dpi=st.dpi, facecolor="white", bbox_inches="tight", pad_inches=.3)
        plt.close(fig)
        return Path(path)
    return fig


def _outcome_layout(result, links, st, overlay):
    """Seed a multi-root tree, then reuse the ordinary network relaxation."""
    roots = tuple(overlay["colors"])
    names = dict.fromkeys(roots)
    children = {}
    for r in links.itertuples():
        names.setdefault(r.target, None)
        children.setdefault(r.target, []).extend(r.members)
        for m in r.members:
            names.setdefault(m, None)
    # The invisible layout root is never rendered or included in analysis data.
    hub = "__open_plot_root__"
    while hub in names:
        hub += "_"
    parents = {root: hub for root in roots}
    depths = {root: 1 for root in roots}
    queue = list(roots)
    for target in queue:
        for member in children.get(target, ()):
            if member not in depths:
                parents[member] = target
                depths[member] = depths[target] + 1
                queue.append(member)
    # Malformed/disconnected display-only relations still receive a stable position.
    for name in names:
        if name not in depths:
            parents[name], depths[name] = hub, 1
    nodes = pd.DataFrame([dict(variable=hub, depth=0, parents=())] + [
        dict(variable=name, depth=depths[name], parents=(parents[name],)) for name in names
    ])
    anchors = pd.DataFrame([
        dict(depth=1, target=hub, source=name, members=(name,), kind="unique", tier="kept",
             root_outcome=None) for name in names if parents[name] == hub
    ])
    scaffold = replace(result, nodes=nodes, settings={**result.settings, "outcome": hub})
    pos, ring, _, junctions = _layout(scaffold, pd.concat([links, anchors], ignore_index=True),
                                     replace(st, dodge_nodes=False))
    pos.pop(hub)
    ring.pop(hub)
    if st.dodge_nodes:
        fitted = {r.target for r in result.fit.itertuples() if r.network_size > 0}
        pos, junctions = _dodge_node_positions(pos, junctions, links, set(roots), fitted, st)
    return pos, ring, set(names) - overlay["kept_nodes"], junctions


def _plot_outcome_overlay(result, st):
    """Use the single-network renderer with multiple roots and outcome provenance."""
    import matplotlib.pyplot as plt

    outcomes = tuple(result.by_outcome)
    cmap = plt.get_cmap("tab10" if len(outcomes) <= 10 else "tab20" if len(outcomes) <= 20 else "hsv")
    # Hex colors also work with the ordinary renderer's flagged-edge tinting.
    from matplotlib.colors import to_hex
    colors = {outcome: to_hex(cmap(i if len(outcomes) <= 20 else i / len(outcomes)))
              for i, outcome in enumerate(outcomes)}
    link_tables, fit_tables, confirmations, new_fits = [], [], [], []
    kept_nodes = set(outcomes)
    labels = {}
    for outcome, split in result.by_outcome.items():
        exploration = split.exploration
        link_tables.append(exploration.links.assign(root_outcome=outcome, assessment_id=[
            exploration.assessment_ids.get((int(row.depth), row.target))
            for row in exploration.links.itertuples()
        ]))
        fit_tables.append(exploration.fit.assign(root_outcome=outcome))
        confirmations.append(split.confirmation.assign(root_outcome=outcome))
        new_fits.append(split.fit.assign(root_outcome=outcome))
        kept_nodes.update(exploration.nodes.variable)
        new = {r.target: r.r2_network for r in split.fit.itertuples() if pd.notna(r.r2_network)}
        for r in exploration.fit.itertuples():
            if r.network_size > 0:
                text = (f"R$^2$ (D/C): {_apa(r.r2_network)} / {_apa(new[r.target])}" if r.target in new
                        else f"R$^2$ (D): {_apa(r.r2_network)}")
                labels.setdefault(r.target, []).append((outcome, text))
    fit_labels = {}
    for target, rows in labels.items():
        texts = {text for _, text in rows}
        grouped = {}
        for outcome, text in rows:
            grouped.setdefault(text, []).append(outcome)
        fit_labels[target] = (rows[0][1] if len(texts) == 1 else
                              "\n".join(f"{', '.join(outcomes)}: {text}" for text, outcomes in grouped.items()))
    first = next(iter(result.by_outcome.values())).exploration
    fit = pd.concat(fit_tables, ignore_index=True)
    # No cross-outcome fit is estimated. A ring is drawn only if every analysis
    # reports the exact same fit and size for that target; differing fits stay labeled.
    agreed = []
    for _, group in fit.groupby("target", sort=False):
        if len(group[["r2_network", "network_size"]].drop_duplicates()) == 1:
            agreed.append(group.iloc[0])
    displayed_fit = pd.DataFrame(agreed, columns=fit.columns)
    confirmation = pd.concat(confirmations, ignore_index=True)
    combined = replace(first, links=_merge_shared_links(pd.concat(link_tables, ignore_index=True), confirmation),
                       fit=displayed_fit)
    return _plot_explore(
        combined, confirmation=confirmation,
        confirmation_fit=pd.concat(new_fits, ignore_index=True), style=st,
        _overlay=dict(colors=colors, kept_nodes=kept_nodes, fit_labels=fit_labels),
    )


def _merge_shared_links(links, confirmation):
    """Collapse only proven reuse with identical effects and confirmation state.

    Unknown provenance stays separate. No rounding or averaging is involved;
    the representative row is used only for drawing, with all roots retained.
    """
    verdicts = {_link_key(row): None if pd.isna(row.p) else bool(row.confirmed)
                for row in confirmation.itertuples()}
    records, groups = [], {}
    fields = ("depth", "target", "source", "kind", "tier", "pass_rate", "r2_median", "r2_above_noise")
    for row in links.itertuples(index=False):
        values = row._asdict()
        assessment_id = values.get("assessment_id")
        if isinstance(assessment_id, str) and assessment_id:
            effect = tuple(None if pd.isna(values.get(name)) else values.get(name) for name in fields)
            key = (assessment_id, effect, tuple(row.members), verdicts.get(_link_key(row)))
        else:
            key = (None, len(records))
        if key in groups:
            record = records[groups[key]]
            if row.root_outcome not in record["shared_outcomes"]:
                record["shared_outcomes"] += (row.root_outcome,)
        else:
            groups[key] = len(records)
            records.append({**values, "shared_outcomes": (row.root_outcome,)})
    return pd.DataFrame(records, columns=[*links.columns, "shared_outcomes"])


_MULTI_EXPORT_FILES = ("outcomes-confirmation.csv", "outcomes-fit.csv", "outcomes-settings.json",
                       "outcomes-summary.txt", "outcomes-network.png")


def _check_output_directory(path: Path) -> None:
    if path.is_symlink() or (path.exists() and
                            getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Export directory must not be a symlink or reparse point: {path}")
    if path.exists() and not path.is_dir():
        raise ValueError(f"Export destination must be a directory: {path}")


def save_multi_outcome_analysis(result: MultiOutcomeResult, out_dir: str | Path, *,
                                 plot: Literal[False, "facets", "combined"] = False,
                                 style: GraphStyle | None = None) -> Path:
    """Save per-outcome analyses and aggregate tables, with an optional batch plot.

    Publication recovers per outcome directory and per aggregate file set.
    A failure can leave earlier outcome directories updated. Unrelated files
    and outcome directories from prior batches are preserved.
    """
    if plot is not False and plot not in ("facets", "combined"):
        raise ValueError("plot must be False, 'facets', or 'combined'")
    if not result.by_outcome:
        raise ValueError("at least one outcome network is required")
    out = Path(out_dir)
    _check_output_directory(out)
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    _check_output_directory(root / "outcomes")
    mapping = {}
    for outcome in result.by_outcome:
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", outcome).strip("-_")[:32] or "outcome"
        digest = hashlib.sha256(outcome.encode("utf-8")).hexdigest()[:16]
        folder = f"outcomes/{slug}-{digest}"
        if folder.casefold() in {value.casefold() for value in mapping.values()}:
            raise ValueError("could not assign distinct safe folders to the outcome names")
        _check_output_directory(root / folder)
        mapping[outcome] = folder
    for name in _MULTI_EXPORT_FILES:
        target = root / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Export destination must be a regular file: {target}")
    stage = Path(tempfile.mkdtemp(prefix=".open-multi-", dir=root))
    retain_stage = False
    try:
        result.confirmation.to_csv(stage / "outcomes-confirmation.csv", index=False)
        fit = result.fit
        if "network" in fit:
            fit = fit.assign(network=fit.network.map(";".join))
        fit.to_csv(stage / "outcomes-fit.csv", index=False)
        (stage / "outcomes-settings.json").write_text(
            json.dumps({**result.settings, "outcome_folders": mapping}, indent=2) + "\n", encoding="utf-8")
        (stage / "outcomes-summary.txt").write_text(result.summary() + "\n", encoding="utf-8")
        if plot:
            plot_outcomes(result, layout=plot, path=stage / "outcomes-network.png", style=style)
        for outcome, split in result.by_outcome.items():
            write_split(split, root / mapping[outcome], plot=False)
        _publish_export(stage, root, managed_files=_MULTI_EXPORT_FILES)
    except _ExportRollbackError:
        retain_stage = True
        raise
    finally:
        if not retain_stage and stage.parent == root:
            shutil.rmtree(stage)
    return out
