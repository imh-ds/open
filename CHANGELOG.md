# Release notes

## Unreleased

- **Declared blocks.** `DiscoveryConfig(blocks={...})` groups variables you
  declare a priori. Members are assessed jointly, promoted together, and drawn
  as one node with a member matrix. No group-level confirmation; the joint test
  is not yet calibrated.
- **Depth limit reporting.** With `max_depth`, targets stopped by the cap are
  listed in `result.discovery.truncation` and marked `MAX_DEPTH`, separate from
  links that were assessed and not kept.
- **Direction of effects.** OLS and Elastic-Net results carry signed effects
  (`result.directions`, `directions.csv`); OLS confirmation also reports the
  slope with an HC4 standard error and 95% interval. LightGBM signs come from
  accumulated local effect profiles judged against the noise columns. Edges are
  coloured by sign by default (`show_direction=False` turns it off).
- **Tables.** New `effects_table` (one row per link, also saved as
  `effects.csv`) and `model_table` (APA-style stepwise-model table with
  standardized β by default, two interval layouts, `include=` and HTML/CSV
  export).
- **Plotting.** `show_r2=False` and `edge_labels=None` draw a path-diagram-style
  graph; labels are fitted to avoid overlap.
- **Documentation.** Docstrings now describe every `DiscoveryConfig` setting and
  the arguments and return values of the main functions; the README gains
  sections on tables, blocks, a glossary and limits.

- The package is renamed `opennet`, for both the distribution and the import
  (`from opennet.api import ...`). The previous import
  name, `open`, hid Python's built-in `open()`, and `open` is taken on PyPI.
  The distribution name `open-predictive-expansion` is retired. Archived study
  results and frozen protocols keep the old module paths they were run with.

## 0.1.0.dev0 — developer preview

This is the first developer preview of OPEN, an exploratory, outcome-centered
predictive network method.

- Explore recursive predictive networks with OLS, Elastic-Net, or LightGBM.
- Confirm frozen links on independent data or a held-out part of one dataset.
- Analyze multiple outcomes in one call, retaining a separate network for each.
- Export tables and settings, and optionally plot single or multiple networks.
- Install plotting and LightGBM support as optional extras.

This is a development release. Review the [method guide](docs/method.md) and
[validation evidence](docs/validation-evidence.md) before interpreting results.
The method is predictive and exploratory; arrows do not establish causation.
