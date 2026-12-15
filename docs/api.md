# Python API

New to OPEN? Start with the [step-by-step tutorial](tutorial.md).

Import the common workflows from `opennet.api`. Short names are available for the
most common operations:

```python
from opennet.api import DiscoveryConfig, analyze, discover, save_split

result = analyze(data, outcome="Y", config=DiscoveryConfig(max_depth=3))
print(result.summary())
save_split(result, "open-output", plot=False)
```

## Choose the function for your task

| Function in `opennet.api` | Purpose and return value | Descriptive name, still supported |
|---|---|---|
| `discover` | Discover a predictive network; returns `DiscoveryResult` | `explore`, `explore_network`, `discover_network` |
| `confirm` | Test frozen links on independent data; returns a confirmation DataFrame | `confirm_network` |
| `evaluate_fit` | Cross-validate the frozen network's predictive fit on new data; returns a fit DataFrame | `evaluate_confirmation_fit` |
| `discover_and_confirm` | Split one dataset, discover on one part and confirm on the other | `explore_and_confirm` |
| `discover_and_confirm_outcomes` | Run coordinated discovery/confirmation for several outcomes | `explore_and_confirm_outcomes` |
| `analyze` / `analyse` | Split data, discover and confirm; returns `SplitResult` for one outcome or `MultiOutcomeResult` for several | `discover_and_confirm` / `discover_and_confirm_outcomes`; Explore-named forms remain supported |
| `split_sample` | Split data before analysis; returns discovery and confirmation DataFrames | `opennet.confirm.split_sample` |
| `plot_discovery` | Draw the discovery graph; returns a Figure, or a Path when saving to a path | `plot_network`; implementation: `opennet.explore_report.plot_explore` |
| `save_discovery` | Save discovery tables, settings, summary and optional graph; returns a Path | `save_exploration`; implementation: `opennet.explore_report.write_explore` |
| `save_split` | Save a `SplitResult`, including confirmation and split settings; returns a Path | `save_split_analysis` |
| `plot_outcomes` | Draw radial facets or a combined outcome overlay; returns a Figure or Path | `opennet.explore_report.plot_outcomes` |
| `effects_table` | Regression-style table of every link's effect, evidence and confirmation; returns a DataFrame | |
| `model_table` | APA-style table of the stepwise models from a split result; returns a table object with `.data`, `.html` and `.save()` | |
| `save_batch` | Save all outcome analyses and aggregate tables; returns a Path | `save_multi_outcome_analysis` |

`analyze` accepts exactly one of `outcome` or `outcomes`. A string outcome runs
the single-outcome workflow. A one-item list also runs that workflow; a list
with multiple outcome names runs the coordinated multi-outcome workflow:

```python
single = analyze(data, outcome="Y")
several = analyze(data, outcomes=["Y1", "Y2"])
british_spelling = analyse(data, outcomes=["Y1", "Y2"])
```

The Discovery-named and Explore-named functions call the same implementations;
the old names remain supported. The workflow functions accept options such as
`include_flagged` and `correction_scope`. `DiscoveryConfig` / `ExploreConfig`,
`DiscoveryResult` / `ExploreResult`, `SplitResult`, `MultiOutcomeResult` and
`GraphStyle` are available from `opennet.api`.

## Discovery settings (`DiscoveryConfig`)

Every setting has a validated default; most analyses need none. Pass the object
as `config=` to any workflow. `help(DiscoveryConfig)` lists the same fields.

| Setting | Default | What it does |
|---|---|---|
| `folds` | 10 | Cross-validation folds; each predictor is judged by how many it passes |
| `repeats` | 1 | Repeats of the fold split, pooled; steadier tallies, proportionally slower |
| `keep` | 0.80 | Share of folds a predictor must pass to be kept (solid link, becomes a target) |
| `flag` | 0.40 | Share of folds to be flagged (weak lead, dotted link); `0 < flag <= keep <= 1` |
| `noise_quantile` | 0.95 | Quantile of the noise columns used as the noise bar |
| `tuning_folds` | 3 | Inner folds used to tune each learner inside every training set |
| `dependence_pair` | 0.70 | Absolute Spearman correlation at which predictors are treated as a possible shared group |
| `noise_groups` | 10 | Size-matched noise sets used as the reference for groups, interactions and blocks |
| `interactions` | True | Test pairwise interactions (reported, never promoted) |
| `max_interaction_pairs` | 100 | Most pairs tested per target |
| `hide_below` | 0.001 | Links with median R² lost below this are hidden; `None` turns it off |
| `max_depth` | None | Layers to build, outcome = depth 0; `None` has no cap |
| `blocks` | None | Declared measurement blocks: `{name: [member, ...]}` |
| `seed` | 0 | Fixes folds and noise columns for reproducibility |

## Tables, blocks and depth limit

`blocks` in `DiscoveryConfig` declares a priori measurement blocks, for example
`DiscoveryConfig(blocks={"spillover": ["WFpos", "FWpos"]})`. It works in every
workflow, is saved in `settings.json`, marks block rows in `links.csv`
(`block`, `origin="declared"`) and adds `block-members.csv` (who predicts each
member). The graph draws a block as one node with a matrix beside it
(`GraphStyle(block_detail=...)`). See "Declared blocks", and "A block or a
composite score?", in [the method](method.md).

`max_depth` limits how many layers discovery builds (the outcome is depth 0;
`None`, the default, has no cap). It is accepted by every workflow through
`config`, including multi-outcome runs. Targets stopped by the cap have the stop
reason `MAX_DEPTH`, and `result.discovery.truncation` lists them with the
candidates that were not assessed. That differs from a link that was assessed and
not kept; see "Depth limit" in [the method](method.md).

A graph can show only the effects, as in a typical path diagram:
`plot_discovery(result, "network.png", show_r2=False, edge_labels=None)` leaves
out the node R² rings and labels and the edge numbers. `effects_table(result)`
returns the same numbers as a regression-style table, one row per link:
predictor, target, held-out R² lost (ΔR²) and its range, the noise bar, folds
passed, and, for a split result, the confirmation p-values and each target's R²
on the discovery and confirmation samples. It is also saved as `effects.csv`.
For OLS and Elastic-Net it also gives the signed estimate and direction from discovery (and
`directions.csv`), and, for OLS confirmation, the confirmation slope with its HC4 standard
error and 95% interval. `plot_discovery(result, path)` colours edges green and red by sign by default
(`show_direction=False` turns it off). See "Direction of effects" in [the method](method.md).

`model_table(split_result, coefficient="standardized", digits=3, ci="columns")` builds an APA-style table of the
stepwise models: one column group per variable with predictors, upstream first and the final outcome last, with
observations (the confirmation complete cases per model) and R² on the discovery and confirmation samples.
`coefficient="standardized"` (default) shows the fully standardized β, B × SD(predictor) / SD(outcome), and
`"unstandardized"` shows B in original units; the scale is the same throughout a table, and predictor-only scaling
is never labelled β (`effects_table` keeps it as `estimate_std`). `ci="columns"` gives β/B, Lower, Upper and *p*
columns (no asterisks); `ci="stacked"` gives one column per model with asterisks and the interval in parentheses on the
next line (`brackets="square"` for square brackets), under a "β (95% CI)" header row. Discovery-only cells (flagged links, Elastic-Net; no interval or
*p*) are marked † in grey italics. `digits` sets the decimals of every non-whole number. `include="drawn"` (default) shows kept and flagged links, `"kept"` only the links kept in discovery (the solid edges
of the graph), and `"confirmed"` only kept links the confirmation confirmed. A model is a column only if it has at least one displayed predictor, so with `include="kept"` a variable whose links were all flagged, or that sits at the depth cap and was never assessed, is a predictor row only. Predictor rows are ordered by first appearance, scanning the models left to right; those first appearing in the same model are ordered alphabetically by display name. When the discovery and confirmation samples differ in size there are two rows, Observations Discovery and Observations Confirmation. A row of model numbers ("Model 1", "Model 2", ... left to right) sits above the outcome names;
`model_labels=False` removes it and a list or dict sets your own labels (the CSV gets them as an extra header row). The result
has `.data` (strings), `.html`, and `.save("table.html")` or `.save("table.csv")`.

## Discover now, confirm on a new sample

```python
from opennet.api import (
    confirm, discover, evaluate_fit, save_discovery,
)

result = discover(data, outcome="Y", engine="ols")
confirmation = confirm(result, new_sample)
fit = evaluate_fit(result, new_sample)
save_discovery(result, "confirmed-output",
               confirmation=confirmation, confirmation_fit=fit)
```

Use data independent of discovery for both confirmation and confirmation
fit. Shared groups and interactions remain explicitly untested in confirmation.
Predictive fit is a separate cross-validation summary, not another significance
test. See [the method](method.md#confirmation-opennetconfirmconfirm).

## Split one dataset before analysis

```python
from opennet.api import analyze, save_split

split = analyze(data, outcome="Y", split_seed=1)
print(split.summary())
save_split(split, "split-output")
```

`save_split` saves an already computed `SplitResult`; the splitting
happens in `analyze`. Splitting is intended for samples of about
1,000 rows or more; see the [README](../README.md#confirming-links) for context.

## Several outcomes in one call

```python
import pandas as pd
from opennet.api import (
    DiscoveryConfig, analyze, plot_outcomes, save_batch,
)

data = pd.read_csv("my_study.csv")
predictors = [f"X{i}" for i in range(1, 11)]
batch = analyze(
    data,
    outcomes=["Y1", "Y2"],
    predictors=predictors,
    config=DiscoveryConfig(max_depth=3, seed=42),
    split_seed=42,
    correction="holm",
    correction_scope="all_outcomes",
)
print(batch.summary())
y1 = batch.by_outcome["Y1"]       # ordinary SplitResult for this outcome
print(batch.confirmation)         # aggregate table, labeled root_outcome
print(batch.fit)                  # separate fit estimates, labeled root_outcome
plot_outcomes(batch, path="outcome-panels.png")
plot_outcomes(batch, layout="combined", path="outcome-overlay.png")
save_batch(batch, "multi-output", plot="facets")
```

All selected outcomes must be numeric and have no missing values. The data is
split once, and all outcomes use the same discovery configuration and folds.
LightGBM confirmation and confirmation-fit folds align whenever the eligible
complete rows match; predictor
missingness can produce different eligible row sets. Model random streams remain
target-specific. Duplicate DataFrame index labels do not define row identity.

Each outcome has its own candidate pool, promoted variables, depths, parents,
and stop reasons. With `predictors=None`, every selected outcome, control, and
covariate is excluded from the ordinary predictor pool. Explicit predictors
cannot include any selected outcome. A target assessment is reused within the
call only when its entire modeling context matches, including target, ordered
pool, rows and values, folds, depth, controls, covariates, engine and config.
The cache does not persist across calls. Different pools can still give the same
upstream variable different effects.
Each contained discovery exposes `assessment_ids`, keyed by `(depth, target)`.
An ID identifies one assessment within this batch; IDs are not comparable across
separate calls. Scalar discovery runs leave this mapping empty.

`correction_scope="all_outcomes"` adjusts the raw testable p-values across all
outcome networks by default. `"per_outcome"` adjusts each network separately;
those p-values do not represent adjustment across the whole batch. Untestable
rows retain their notes and missing p-values. Holm is the default. Selecting BH
does not establish FDR control for arbitrary dependence among outcomes.
If a batch target has no complete rows, a constant outcome, or too few rows
for its confirmation-fit folds, its fit row retains the sample size and a
`note` explaining why fit was not evaluated, with missing fit values. Unsupported
LightGBM test fold plans likewise retain untested links with a reason.

Facets retain a separate root and depth layout for each outcome. The combined
view uses the same radial tree and spring layout, node styling, fit rings, and
annotated edges as the single-network plot, with multiple outcome roots. It
draws shared variables once and retains outcome colors for overlapping or
reversed edges. Links from the same reused assessment with identical effects and
confirmation status draw once in neutral grey, with the ordinary label; the
legend and footnote explain the dark grey edges, and the tables list which outcomes
share each link. Independent
assessments stay separate even when their printed effect labels match. Multiple
distinct links between a node pair fan into curves with separate triangle
arrowheads; a lone link remains straight. Differing fit estimates are labeled by
outcome rather than averaged. Group and interaction junctions retain their relation types.
It overlays separate predictive analyses; it does not fit a joint model,
estimate cross-outcome residual covariance, or establish causal direction.

Graph fit labels use ``R² (D/C): D / C`` for discovery and confirmation
cross-validated fit, in that order. ``GraphStyle.fit_label_size`` adjusts
their size. The ``show_r2_legend``, ``show_footnote``, and
``show_title`` options control those graph elements independently; the fit
legend is shown only when confirmation fit is available.
In text summaries and prose, report the same pair as ``R²_D/C = D / C``.

`save_batch` defaults to `plot=False`. It writes aggregate
`outcomes-confirmation.csv`, `outcomes-fit.csv`, `outcomes-settings.json`, and
`outcomes-summary.txt`, plus an optional `outcomes-network.png`. Each outcome
has a safe generated folder under `outcomes/`; the settings file maps the exact
original labels to those folders. Folder names include a digest of the exact
label and remain stable when outcomes are reordered. Per-outcome batch
`links.csv` files include `assessment_id`,
and `outcomes-settings.json` maps these IDs to their full outcome memberships
under `assessment_outcomes`. Each outcome's complete links and confirmation
rows remain separate in the exports. Reusing a directory
replaces managed files
and removes a stale aggregate plot when plotting is disabled. Unrelated files
and outcome directories from earlier batches remain. Publication recovers per
outcome directory and per aggregate file set, so a later failure can leave
earlier outcome directories updated.

## Plotting and saving

```python
from opennet.api import GraphStyle, plot_discovery, save_discovery

plot_discovery(result, "network.png", style=GraphStyle(spacing=.8))
save_discovery(result, "tables-only", plot=False)
```

`plot_discovery` draws only the graph. The save functions write tables, settings
and summary, plus a graph by default. Reusing a directory follows the
[documented overwrite behavior](method.md#saving-and-overwriting-exports).
By default, node labels use title case, shorten words longer than 10 characters at a
consonant/vowel boundary, then wrap at word boundaries to a 10-character line
width. No words are dropped; saved results retain the original variable names.
Use `GraphStyle(abbreviate_node_labels=False)` to keep full words and
`GraphStyle(wrap_node_labels=False)` to keep the display on one line. The helper
`opennet.api.format_node_label(label, max_word_length=10, max_line_length=10,
abbr_length=5)` applies the same formatting to a string. All graph text is now
slightly larger by default (`GraphStyle(label_size=1.1)`).
Nodes are also placed adaptively, to make room for labels rather than move
them away. After the initial radial/spring layout, a bounded local search
repositions crowded nodes and interaction junctions to clear nearby nodes, fit
rings and unrelated edges. Then each label is sized from its text and given a
spot on its own edge (or beside its own node). Where a label would still
collide, only the nodes involved move: an edge too short for its label is
lengthened, edges whose labels collide are pushed apart and outwards, a node
in a label's way steps aside, and edges that leave a node in nearly the same
direction are spread so they do not run on top of each other. Quiet parts of
the graph keep their place, and the result is deterministic. The combined view
uses the visible graph, without its invisible layout root. Set
`GraphStyle(dodge_nodes=False)` to use the initial layout alone.

A final pass checks each label against the rendered text, nodes and fit
rings. An edge label stays on its own edge, wherever along it is free; only
when every spot on the edge is blocked does it move beside the edge, with a
thin leader line. Node-fit labels stay next to their own node. This pass does
not move nodes or resize the figure. Very dense graphs can still need more
space or fewer displayed annotations. Set `GraphStyle(dodge_labels=False)` to
skip it.

A checkmark means the link passed confirmation on independent held-out data
after the selected multiple-testing correction. Solid/dashed lines instead
describe discovery-stage fold stability. No checkmark can mean either unconfirmed
or untested; the confirmation table distinguishes them. To hide the symbols
without changing any tests or results:

```python
plot_outcomes(batch, layout="combined", style=GraphStyle(show_confirmation=False))
```

Importing `opennet.api` and saving with `plot=False` require neither matplotlib
nor LightGBM. Plotting requires the visualization extra; selecting LightGBM
requires its extra. Construct `GraphStyle` when plotting is needed: its color
validation also requires matplotlib.
