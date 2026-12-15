# The OPEN method

## Discovery (`opennet.api.discover`; implemented in `opennet.explore.explore`)

**1. Folds.** The rows are split into `folds` (default 10) once, with a fixed
seed. Every regression in the network uses the same folds.

**Repeated splits** (`repeats`, default 1).

- With `repeats` R > 1, each target's regression runs R times, each time with
  its own split into folds and its own noise columns.
- The R × 10 folds are pooled: one noise bar over all of them, and the tiers
  use the share of the R × 10 folds passed.
- Repeat 0 is exactly the `repeats=1` analysis.
- It multiplies the discovery time by R.
- **What it does (study v2-R):** pooling measures each link's pass rate more
  precisely, so the 80% rule becomes a sharper cut-off.
  - False dotted links fall by half or more, false solid links fall further,
    and the exact tier agrees more often across seeds.
  - True links that pass about 50–80% of folds move from kept to flagged, so
    fewer true links are kept. The pre-set stability target was not reached.
- The default stays 1. Use R = 3–5 when a cleaner dotted tier and more
  reproducible exact tiers matter more than the number of solid lines.

**2. Each regression.** For a target and its candidate pool, in every fold:

- One **noise column** is added per candidate: a shuffled copy, with the same
  distribution and no relationship to anything.
- The engine is tuned and fitted on the training folds.
- On the held-out fold, everything is measured in R² units relative to the
  mean-only model:
  - **unique:** R² lost when one column is left out (LOCO);
  - **broad:** R² gained by a column on its own;
  - **group:** R² lost when correlated candidates are left out together.
- Every comparison reuses the full model's tuned settings, so real and noise
  columns are treated identically.

**3. Noise bar and tiers.**

- **Noise bar:** the `noise_quantile` (default 95th percentile) of the noise
  columns' values, pooled over the folds.
- **Passing a fold:** a real column passes when its value is above the bar.
  A predictor with no effect passes about 5% of folds, whatever the number of
  candidates.

| Share of folds passed | Tier | Graph |
|---|---|---|
| ≥ `keep` (80%) | Kept | Solid line |
| ≥ `flag` (40%) | Flagged | Dotted line |
| Lower | Dropped | None |

**4. Hide floor.** A kept or flagged relation whose median R² is below
`hide_below` (default .001, about r = .03) is marked hidden. Hidden relations
are not drawn and promote nothing. Set `hide_below=None` to turn this off.

**5. Correlated predictors** (|Spearman| ≥ `dependence_pair`, default .70).
Each pair is classed per fold, then tallied into the same tiers:

- **both proximal:** each passes on its own;
- **partner screening:** one passes, and the other only helps alone, so it is
  screened by its partner;
- **shared redundant:** neither passes alone, but dropping both does.

A shared group counts only when no member is kept alone. A kept group promotes
all its members.

**6. Interactions.** Each kept or flagged source is paired with every other
candidate.

- **Gain:** the held-out R² gained by the pair's joint term (a centered
  product plus a spline tensor, with its own cross-validated ridge penalty)
  over an additive spline model.
- **Additive model tuning:** within each inner training fold, imputation is
  fitted once and spline features once per knot count, then reused across the
  ridge penalties. The selected complete pipeline is fitted afresh on the
  outer training rows. This preserves the search grid and training boundaries.
- **Noise comparison:** each real pair is compared against a pair with one
  member replaced by its noise twin, using the same bar and tiers.
- **Drawing only:** interactions promote nothing. Kept interactions are drawn.
  Flagged interactions stay in the tables but are left out of the graph by
  default, because in the validation study most of them were false (1.1–1.4
  per dataset). Draw them with `show_flagged_interactions=True`.

**7. Recursion.**

- Kept variables, and members of kept groups, become the next depth's targets.
- They are regressed on every variable not yet placed, including flagged and
  dropped ones. Variables at the same depth never predict each other.
- The recursion stops when no ordinary predictors are promoted, the tested
  pool is empty, or `max_depth` is reached. Kept covariates remain reported
  but do not extend recursion.

**Declared blocks** (`DiscoveryConfig(blocks={"spillover": ["WFpos", "FWpos"]})`, default none).

- A block is a named set of two or more ordinary candidate predictors that you
  declare before the analysis, whatever their correlation. Names must be
  distinct, blocks disjoint, and members cannot be the outcome, a control or a
  covariate. A singleton is rejected: declare it as an ordinary predictor.
- Dimensions stay separate observed variables. Nothing is averaged and no latent
  construct is implied.
- **Joint assessment.** At every target the block's members are removed together
  and the held-out loss is compared with size-matched sets of noise columns,
  as for automatic groups. That reference has not been calibrated for declared
  blocks.
- **Recursion.** A kept block promotes all its members together to one layer.
  They never predict one another (same-layer variables never do), so a block
  cannot form a chain inside itself. Each member is then assessed as a target
  against the same outside pool.
- **Precedence.** The block's joint result alone decides promotion. A member's
  own score is kept in `links.csv` as a diagnostic (`block` column, `tier`
  `hidden`, `fold_tier` unchanged) and never places the member; a member that
  would qualify alone does not rescue a block that fails, and a block can keep
  a member that did not qualify alone. This changes the question asked about
  those variables, from "is each one predictive?" to "is the set predictive?".
  Members are excluded from automatic grouping, which still applies to the
  other candidates.
- A kept block is joint evidence, not a set of individually supported links, and
  has no group-level confirmation (the confirmation table says so). Its joint
  result gives no direction: members may act in opposite ways.
- In the native graph a kept block is **one node** (a rounded square marked
  "k dims"), with one arrow to its target. Each predictor of the members has one
  arrow to the block, labelled "k of m" for how many members it predicts. Every
  predictor-by-member value is in a matrix beside the graph and in
  `block-members.csv` (rows `predicts_member`, plus `member_diagnostic` rows for
  the members' own scores). Members only receive arrows, so nothing is lost by
  collapsing them. Pairs (interactions) that touch a member appear in the
  tables only. `GraphStyle(block_detail="members")` draws the block as an
  outlined container with its members instead; the matrix is then not drawn.
- Without `blocks`, results and settings are identical to before. Code tests
  cover behavior only. False retention of blocks and any group-level inference
  still need a frozen validation study.

**A block or a composite score?** Both are supported, and they answer different
questions.

- **Composite** (average or score the dimensions into one column, then analyze
  it as an ordinary variable). Choose it when the dimensions are indicators of
  one construct and you want one score. It cuts measurement noise, keeps the
  network readable at any number of dimensions, and gets the full validated
  procedure, including confirmation. It assumes the dimensions measure one thing
  and fixes their weights in advance, and it can hide dimensions that act in
  opposite directions. `open` does not build composites; create the column first.
- **Block.** Choose it when the dimensions are thematically coherent but
  different enough that you want to argue for grouping them conceptually while
  analyzing them separately: you want to see which dimension each predictor
  affects, and keep that dimension-level structure in the recursion. In return
  there is no group-level confirmation, and the joint test is not calibrated.
- A block is not a structural equation model. There is no latent variable,
  measurement model or fit index, only a joint predictive test and a grouping.

**Direction of effects** (OLS and Elastic-Net from coefficients, LightGBM from accumulated local effect profiles; `GraphStyle(show_direction=True)`, on by default).

- An edge's thickness and label show **how much** a predictor matters (held-out
  R² lost). Direction is a separate quantity and is reported separately. A
  positive R² loss does not mean a positive coefficient.
- **Discovery sign.** For each target, the full-pool model (every candidate, the
  controls and the permuted noise columns) is refitted on each training fold
  with that fold's tuned settings. `result.directions` summarizes each
  candidate's coefficient over those fits: the median (per original unit and per
  SD of the predictor), its range, and how many fits were positive, negative or
  inside the noise (`n_noise`). **A fold abstains** when the candidate's
  standardized coefficient is no larger than the `noise_quantile` of the noise
  columns' coefficients in that same fold: a coefficient of -0.05 beside
  +0.32 elsewhere is then chance-sized and does not undo the sign. `direction`
  is taken over the remaining folds: "positive" or "negative" when all have that
  sign, "mixed" when folds with a real effect disagree, and "zero" when no more
  than half of the folds show a real effect (a sign backed by a minority of
  folds is not shown). The only added rule is that majority. `agreement` (the share of real folds
  with the majority sign) is given so you can decide, and
  `GraphStyle(direction_agreement=...)` draws a majority sign when at least
  that share agree. Abstaining is not a test of the effect; `n_noise` shows how many folds abstained. This describes the fitted model; it was
  not tested or confirmed. Elastic-Net coefficients are penalized, so they depend
  on the penalty chosen in each fold and a weak predictor can be exactly zero.
- **Confirmation slope.** The OLS confirmation test also reports the frozen
  full-pool slope on the confirmation sample, with its HC4 standard error and a
  95% pointwise interval (`coef`, `se`, `ci_low`, `ci_high`). The adjusted
  p-value is not a simultaneous interval. `effects_table` keeps this slope apart
  from the discovery estimate.
- In the graph, green with `+` is positive, red with `−` negative, purple with `±`
  real disagreement between folds, or a profile that rises and falls; the mark repeats the colour for readers who cannot use it. Edges
  with no sign keep the normal colour: a block's own edge (a joint effect has no
  single sign), interactions, and every edge under a learner without
  coefficients. An arrow into a block is coloured only when the members it
  predicts all have the same sign. A sign describes a conditional association in
  that model; it is not a benefit, an effect on the outcome in the real world, or
  a cause.
- **Learners without coefficients (LightGBM).** A tree model can rise in one range
  and fall in another, so no sign is taken from its importance, average SHAP value,
  a correlation or a linear surrogate. Instead each candidate's **accumulated local
  effect (ALE) profile** is computed from the fitted full-pool model on each
  training fold: every row is moved from the lower to the upper edge of its own
  decile bin with its other values held fixed (so only combinations that occur in
  the data are used), and the mean prediction change per bin is accumulated across
  the predictor's range. Judged against the package's own noise reference, the
  permuted noise columns in the same fitted model: a profile that moves no more
  than the noise columns' `noise_quantile` of movement is "zero"; otherwise a climb
  (or drop) from one point of the profile to a later one counts when it exceeds that same
  noise range: only climbing is "positive", only dropping "negative", and if it
  does both it is "mixed". A small dip inside a long climb is not a drop. `ale_net` is the net
  change over the range and `ale_range` the distance between its highest and
  lowest points, in outcome units. Limits: the profile averages over interactions
  (a predictor whose effect flips with another has a flat or mixed profile, not
  its conditional effects), it is evaluated on each fold's training rows, and
  folds overlap, so a consistent sign across folds is not independent evidence.
  A fold whose profile is within the noise range abstains as above; a real
  positive effect still shows "mixed" if one fold's profile rises and falls beyond
  noise, and `direction_agreement` can relax that. No cutoff or directional guarantee has been
  validated, and a sign here is a description of the fitted model, not a test.

**Standardized coefficients and model tables** (`model_table`, `effects_table`).

- **Fully standardized β** scales both sides: B × SD(predictor) / SD(outcome). Confirmation uses the sample
  standard deviations (n − 1) of the same complete rows as the HC4 slope; standard errors and interval bounds are the
  slope's multiplied by the same factor, which equals refitting on z-scored variables, so β has the p-value of B.
  Discovery uses the SD of the target in each training fold, with the median over the fold fits. A coefficient scaled
  only by the predictor (`estimate_std`, outcome units per SD of the predictor) is not a β and is not labelled one.
- **Conventions.** Confirmation rows are the complete cases of a model's target and its pool, so n differs by model.
  Intervals are 95% pointwise t intervals, and p-values are multiplicity-adjusted (not simultaneous intervals).
  A zero standard deviation leaves β empty; the cell is blank, not a fabricated number.
- **Blank cells** mean "not kept as a predictor in that model". They are not evidence that the variable was outside
  the pool the procedure assessed, and they are not a zero effect.
- **Discovery-only cells** (flagged links, and Elastic-Net, whose coefficients are penalized) are marked † in grey
  italics, show the median fold-fit coefficient on the same scale as the rest of the table, and have no interval or
  p-value. They are not confirmed holdout estimates and are never mixed across the standardized and unstandardized
  scales. For reproducibility, the split seed and fraction are in the result's settings; `model_table(...).conventions`
  lists these conventions in the table's own words.

**Depth limit** (`DiscoveryConfig(max_depth=...)`, default `None`: no cap).

- The outcome is depth 0. With `max_depth=4`, variables placed at depth 4 stay
  in the network, and no model is fitted to look for depth-5 predictors.
- A target that ended this way has stop reason `MAX_DEPTH`. That means an
  assessment was **not run**. It is not a link that was assessed and failed
  retention (`NOTHING_KEPT`), and a variable not reached is not shown to be
  irrelevant. Earlier assessments are identical to an uncapped run.
- When the cap left candidates unassessed, the result carries `truncation`
  (cap, frontier targets and the candidates not assessed). It also appears in
  `summary()`, in `settings.json` as `truncation` and in the native graph's
  legend and footnote. It is absent when no cap was reached.
- The cap is a choice about the scope of the inquiry. It does not show that
  deeper structure is absent, and four is only an example: no cap value has been
  validated as a default. Declare it before an analysis, or report it as a
  post-result amendment.

**Controls and covariates** (`discover(..., controls=..., covariates=...)`).

- **Controls** are in every target's model at every depth. They are never left
  out, tested, given a noise copy, drawn or used as targets. Every contrast is
  then "beyond the controls", and the broad contrast becomes the R² a column
  adds to the controls alone.
- **Covariates** are in every target's pool at every depth and are tested like
  any candidate: noise copy, noise bar, tiers. They are drawn when they pass,
  but never promoted, so they never become targets and never leave a pool.
- When only covariates remain, the current targets are still evaluated against
  them, subject to `max_depth`. An analysis may also start with only covariates
  (`predictors=[]` or no other columns). Controls alone do not form a tested
  pool; at least one ordinary predictor or covariate is required.
- Without either, a variable is an ordinary candidate. If kept, it becomes a
  target and leaves the pools of deeper depths.
- Confirmation tests each frozen link beyond the same controls and covariates.
  Network fit includes the controls in both models.
- Both default to none, which leaves every result unchanged.

**Missing values.** Rows with a missing outcome are not allowed. Missing
predictor values are median-imputed within each training fold. Rows with a
missing deeper target are left out of that target's folds.

If a predictor has no observed values in a training fold, its missing values
are filled with zero, matching the engines' empty-column imputation policy.
Interaction features use this same fallback for both real and noise columns.
Observed held-out values are retained when transformed, and never determine
the training imputation value, centering, scaling, spline knots or projection.

## Confirmation (`opennet.confirm.confirm`)

Testing links on the data that selected them inflates their significance, so
confirmation always uses independent data:

- **One dataset:** split it at random before any analysis (50/50 or 60/40), and
  record the seed. Discover on one part and confirm on the other. This suits
  N ≥ about 1,000; below that, both parts lose power.
- **Smaller samples:** discover on all the data and confirm in a new sample.

**In code:**

- `opennet.confirm.split_sample(data, explore_fraction, seed)` returns the two
  parts.
- `opennet.api.discover_and_confirm(data, outcome, ..., split_seed=...)` runs
  the whole procedure and returns the discovery, the confirmation table and
  the split settings.
- `save_split` saves them.
- With a new sample, call `opennet.confirm.confirm(result, new_sample)`.

**Procedure:**

1. **Freeze.** The discovery-stage network's kept links (or kept and flagged, with
   `include_flagged=True`) are frozen, together with the candidate pool each
   target was analyzed with during discovery.
2. **Fit, don't discover.** On the confirmation data, each frozen target is
   fitted on its saved pool, and only the frozen links are tested. The recursion
   is not re-run.
3. **Tests:**
   - **OLS + HC4** (t reference): calibrated from N ≥ 275.
   - **LightGBM:** the combined GCM/PCM test (Bonferroni of the two), with
     K = 10 cross-fitting folds and fold-cluster variance on a t(9) reference.
     Calibrated from N ≥ 300.
   - Networks discovered with Elastic-Net are confirmed with OLS + HC4.
4. **Multiple testing:** p-values are adjusted across the frozen links with
   Holm (default) or Benjamini–Hochberg.
5. **Not yet tested:** shared groups and interactions are listed as not tested,
   because no calibrated test exists for them yet. They remain discovery-stage
   results, even after confirmation.

**Constant confirmation targets.** If a target has exactly the same value in
every complete row for that target and its frozen pool, `confirm` retains its
unique links as untested: `p` and `p_adjusted` are missing, `confirmed` is false,
and `note` explains the lack of outcome variation. Other targets are still
tested. This safeguard applies to both confirmation engines and does not
exclude genuinely varying outcomes just because their scale is small. Direct
calls to `hc4_pvalues` reject a constant outcome with `ValueError`.

**Unidentifiable OLS confirmation designs.** OLS also marks a target's unique
links as untested when no complete rows remain, values are nonfinite, the
predictors and intercept are rank deficient, residual degrees of freedom are
not positive, or HC4 cannot produce a finite positive slope variance. HC4 is
undefined when a row has leverage numerically equal to one; these designs are
also untested. Notes preserve any small-sample warning, and valid targets
continue to be tested. The frozen adjustment pool is preserved: predictors
are never silently discarded to make a test possible. Direct `hc4_pvalues`
calls raise `ValueError` for these designs.

For identifiable designs, HC4 uses a centered and scaled QR solve instead of
inverting the normal equations. Predictor and outcome units cancel in the
slope t statistics; rescaling avoids unnecessary overflow, underflow and rank
failures due to measurement units. This preserves the calibrated statistic
within floating point precision and does not expand its validation range.

**One-predictor LightGBM pools.** Removing the tested predictor can leave a
GCM or PCM nuisance regression with no predictors. In that case its prediction
is the mean of the supplied training outcomes, repeated for each evaluation
row. No evaluation outcomes enter that mean, and no LightGBM model is fitted
for that nuisance regression. This also supports terminal one-predictor pools
in a recursive network. Nonempty nuisance designs retain the frozen Phase B
implementation. This software support does not expand the empirically
calibrated study range.

**Why LightGBM uses different settings in discovery and confirmation.**

- **Discovery** refits the engine many times per target: every fold, every
  left-out column and every noise column. It uses a fast LightGBM (100 trees,
  a 4-point tuning grid), whose behaviour was checked in the validation study.
- **Confirmation** must use exactly the configuration whose p-values were
  calibrated in Phase B (F3: up to 1,000 trees with early stopping). Changing it
  would lose that calibration.
- Using F3 in discovery would multiply its runtime. Each setting is the one
  validated for its job.

## Coordinating multiple outcomes

`opennet.api.discover_and_confirm_outcomes` runs one independent recursive network
per selected numeric outcome on a shared discovery/confirmation split. It
excludes other selected outcomes from each predictor pool. Each network keeps
its own recursion state. Discovery fold assignments are shared; LightGBM
confirmation and confirmation-fit folds are keyed to stable row positions, so matching
eligible row sets receive the same folds. Different eligible sets receive
reproducible folds. Target-specific model/randomization sub-seeds are retained.

Exact duplicate target assessments can be reused within a batch. Reuse requires
the same target, ordered candidates, rows and values, folds, depth/seed context,
controls, covariates, engine, and configuration. A shared variable reached with
a different pool or depth is evaluated separately. Shared splits and reuse do
not force effects or R² values to agree across outcomes.

The default confirmation family includes every testable frozen link across
all outcome networks, with Holm adjustment applied to their raw p-values.
Per-outcome adjustment is available explicitly. Untestable links remain in the
tables and are excluded from adjustment. Correlated outcomes can induce
dependent tests; choosing BH does not establish FDR control for arbitrary
dependence. Software regression tests verify orchestration and arithmetic,
not statistical calibration of this new multi-outcome workflow.
Batch targets with empty, insufficient, or constant complete-case samples
retain an explicit unavailability note and missing fit values rather than
aborting the other outcome analyses.

This orchestration does not estimate a joint multivariate model or correlations
among outcome errors. Each selected outcome must be complete; predictors may
still produce different complete-case confirmation samples. The existing
limitations for grouped/repeated observations and engine calibration remain.
Facets show each network separately; a combined graph is a provenance-colored
overlay with no single global depth ordering. A link from one assessment reused
across outcomes is drawn once in neutral when its exact effect and confirmation
status agree. Its label reads like any other; the legend and footnote explain
the neutral edges, and exports retain the assessment ID and full outcome
membership. Numerical equality alone does not
merge independent assessments, and the underlying per-outcome results are
preserved. See the
[API examples](api.md#several-outcomes-in-one-call).

## What the results mean

**Arrows are predictive, not causal.**

- The graph is a radial network with the outcome in the centre. Each arrow
  points from a predictor to the variable it predicts, as in a regression path
  diagram.
- An arrow X → T means that X predicts T beyond the other candidates in T's
  pool, on held-out data. It shows the direction of prediction in this
  analysis, not of causation. It does not mean that X causes T.
- **Reversed arrows can be predictive too.** In study v2, a noisy copy of a
  variable predicted its source (P_A → A), and downstream variables predicted
  their own causes once the intermediate variable had been placed. Predictive
  direction and causal direction differ.
- An arrow is also not a partial correlation, as in a GGM network: the claim
  is one-sided, about predicting T given T's pool.
- Depth is predictive distance from the outcome, not a causal or temporal order.
  A depth-2 variable predicts a depth-1 variable; it is not shown to act through
  it (mediation).
- Confirmation tests the same predictive claim on new data. It does not make the
  claim causal.

**The fold tally is a rule, not a probability.**

- The 10 folds share most of their training data (each pair of training sets
  overlaps by about 89%). "Kept in 9 of 10 folds" is therefore not 9 independent
  replications, and the tally is not a p-value or an error rate.
- How often the rule keeps false links is known from simulation
  ([validation-evidence.md](validation-evidence.md)): about 0.01–0.07 kept false
  links per dataset in the validation study.
- Formal error control comes only from confirmation on independent data.

## Network fit

SEM fit indices (CFI, RMSEA, chi-square) compare a model's implied covariance
matrix with the observed one. OPEN is a chain of predictive regressions, not a
model of the joint covariance, so these indices do not apply. Fitting OPEN's
network as a linear path model would misfit for structural reasons, because
OPEN deliberately omits paths among same-depth variables. It would also ignore
nonlinear engines.

OPEN instead reports **predictive fit**, the counterpart of node predictability
in network analysis:

- **Discovery** (`result.fit`, `fit.csv`). For each target evaluated during
  discovery:
  - *network R²:* held-out R² from its kept predictors, the solid lines;
  - *pool R²:* held-out R² from all its candidates;
  - *share:* the network R² as a share of the pool R².

  Both are computed on the discovery folds, with the engine tuned once per
  fold on the whole pool. The network R² is optimistic, because the same data
  chose the predictors.
- **Confirmation** (`opennet.confirm.confirmation_fit`, `SplitResult.fit`,
  `confirmation-fit.csv`). The same R²s on independent data. Each target's
  kept predictors are re-fitted by 10-fold cross-validation within the new
  data, so the predictors were chosen elsewhere and the network R² carries no
  selection bias. This is the closest analogue of "the model fits new data".

In the graph, a green ring around each target evaluated during discovery is
filled in proportion to its discovery network R². With confirmation fit available,
the adjacent label uses `R² (D/C): D / C`, where D is discovery cross-validated
fit and C is confirmation cross-validated fit. The graph key explains this by
default; `GraphStyle` can hide the key, explanatory footnote, or title, and can
increase the fit-label size independently.
In prose and text summaries, write `R²_D/C = D / C` for the same ordered pair.

## Saving and overwriting exports

`save_discovery` and `save_split` can reuse an output directory. Each export
replaces the generated tables, settings and summary. `links.csv` includes its
column headers even when there are no links. Optional files absent from the new
export are removed: `confirmation.csv`, `confirmation-fit.csv`, `network.png`
and `split-settings.json`. Other files and directories are preserved. A directory
or symbolic link at a generated filename is rejected.

Tables, metadata and the requested graph are prepared before existing files are
changed. A serialization or rendering failure leaves the previous export
intact. Publication failures attempt to restore the previous generated files;
if restoration also fails, the error identifies retained recovery backups.
This does not provide a transaction across files for concurrent readers or
writers, or protection against a process crash during publication.

## Scope and assumptions

- **Outcome:** continuous, with no missing values.
- **Predictors:** numeric. Dummy-code categorical predictors before the
  analysis.
- **Missing predictor values:** median-imputed within each training fold. This
  is reasonable when few values are missing and missingness is unrelated to the
  values. With more missing data, impute beforehand (for example, multiple
  imputation).
- **Confirmation** uses complete rows only (listwise deletion) for each target
  and its pool.
- **Validated range:**
  - The validation studies cover 10–25 candidates, depth up to 3, and
    discovery samples of 300–1,000.
  - They include independent, correlated (including noisy copies of true
    predictors), skewed and 5-point Likert predictors, with linear and curved
    effects.
  - Confirmation was checked end to end on split samples of 500 and 1,000
    rows.
  - Larger pools and networks are extrapolation.
- **Known limits:**
  - With OLS or Elastic-Net on curved data, a link can be found and confirmed
    because it stands in for an effect the linear model cannot represent.
    Prefer LightGBM when effects may be curved.
  - Elastic-Net can keep links between two variables that share a parent in
    the pool.
  - The split between kept and flagged depends on `seed` for links near the
    80% line. Whether a true link is kept *or* flagged is stable (86–97% agree
    across seeds), so read the two tiers together and look at the pass rate.
    Confirmation on independent data decides.
  - With Elastic-Net, the penalty shrinks weak columns, including every noise
    column, to exactly zero. The noise bar is then about 0, and floating-point
    differences between machines (about 10⁻⁹) can decide whether a column with
    R² ≈ 0 passes a fold. Results can then differ slightly between machines,
    almost always for links with R² = 0, which are hidden and never drawn
    (study v2-R: 13 tier changes in 115,469 links, one of them a flagged
    interaction, which is hidden by default). OLS and LightGBM are unaffected.

## Defaults

| Setting | Default |
|---|---|
| `folds` | 10 |
| `repeats` | 1 |
| `keep` | 0.80 |
| `flag` | 0.40 |
| `noise_quantile` | 0.95 |
| `hide_below` | 0.001 |
| `dependence_pair` | 0.70 |
| `interactions` | True |
| `max_interaction_pairs` | 100 |
| `tuning_folds` | 3 |
| `noise_groups` | 10 |
| `max_depth` | None |
| `blocks` | None (none declared) |
| `seed` | 0 |
