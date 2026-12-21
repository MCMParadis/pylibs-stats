# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0]

### Added

- **Quantization-aware histogram bins**, opt-in: `--bin-width-rule
  quantized` on `run-pipeline`, `run-pipeline-batch` and
  `add-bootstrap-config` (`bin_width_rule=` in the api and DSL;
  `pylibs-stats bin-width-rules` lists the rules). A feature built from raw
  detector counts takes whole-number values, while the default width,
  `range / 150`, usually does not: some bins then hold one integer level and
  others two, and narrow distributions show a regular comb that says
  nothing about the sample. `quantized` detects the step the values lie on,
  rounds the width up to a multiple of it and puts the edges halfway
  between levels, so every bin holds the same number of levels. The
  histogram can then hold fewer than 150 bins (or one more), and the legend
  shows the new width. Its last bin can reach past the range's upper limit
  by less than one bin, and every value inside it is counted, so that bin
  is as complete as the others. Values not on a lattice -- every ratio feature, for
  instance -- get the default bins unchanged.

  A ratio feature's 2D distribution follows the same rule with one
  difference: Pearson-CR and d-KL compare the numerator's and the
  denominator's histograms bin by bin, so each quantized side keeps exactly
  150 bins, still starting at its own minimum. A side that needs fewer is
  padded with empty bins after its data. In the one case a side needs 151
  -- a range of exactly 150 steps -- its top level is left out of the 2D
  histograms rather than the width doubling. Panel B's joint-density plot
  and marginal bars use the 1D-style bins over each side's display window,
  so they lose the comb without gaining an empty band.

  Only metrics computed from a histogram move: the mode, the counts at
  mean/median/mode, the counts Gini, the 1D Shannon entropy and the fitted
  Gaussian in 1D; the 2D Gini, the 2D Shannon entropy, Pearson-CR and d-KL
  in 2D. d-KL moves most: under `equal`, a side with fewer levels than bins
  leaves every other bin empty, and the divergence measured that comb. Mean,
  median, standard deviation, both Gini (values) and c-KL metrics do not
  move. The default rule, `equal`, is 1.2.0's binning bit for bit and enters no
  stored hash, so no existing result goes stale. Switching rule recomputes
  only the 1D distributions on the next run; for a bootstrap config the
  rule is part of the run's identity, as the range method is.

### Deprecated

- The two removals 1.2.0 announced for this release are postponed to
  1.4.0: the `window="skew"|"full"` keyword of `compute_distribution_1d`
  (use `bin_range_method`), and the legacy metric name `"Gini index"`
  (use `"1D Gini index (values)"`), which also keeps a 1.1.0 project's
  regressions stored under that name readable. Both still work and still
  warn; the warnings now name 1.4.0.

### Fixed

- **Report axes no longer claim the values are normalized.** Every value
  axis read "Normalized intensity / a.u.", but nothing in pylibs-stats
  normalizes a feature, and a ratio or a transform is not an intensity at
  all. A bare peak's map colourbar and histogram axis now read "Intensity /
  a.u." (the net peak intensity, in raw detector counts), a ratio feature's
  "Intensity ratio" (it has no unit), and any other composite -- a log/exp
  transform, a sum -- "Feature value". The diagnostic spectra read
  "Intensity / a.u.".
- The Gaussian fit no longer raises when its starting width falls outside
  its own bounds; it starts from the nearest feasible width instead. A
  feasible start, which every `equal`-binned fit had, is unchanged.

## [1.2.0]

### Changed

- **The 1D Gini index is split in two, because one name covered two
  different quantities.** `"Gini index"` was computed over a feature's raw
  per-scan values, while it was documented elsewhere as the inequality
  across the histogram's bin counts. Both are meaningful and
  neither is "the" Gini index of a feature, so each now says which
  population it is computed over.

  | 1.1.0 | 1.2.0 | computed over |
  |---|---|---|
  | `Gini index` | `1D Gini index (values)` | every finite per-scan value |
  | — | `1D Gini index (counts)` | the 1D histogram's bin counts |
  | `2D Gini index` | `2D Gini index` | the joint histogram's non-zero bins |

  **Migration.** The old name keeps resolving until 1.3.0, wherever a name
  is used: `distribution.metrics["Gini index"]`, a `--metric` argument, a
  stored attribute read back from a 1.1.0 project, and a regression stored
  under the old name as a results-store path segment -- so a 1.1.0
  project's existing fits still appear in correlations and reports rather
  than leaving an empty column. Such a fit predates the current definition,
  so `compute_correlations` names it in its summary warning; re-run
  `compute_regressions` to refit it. The bin-counts Gini has no 1.1.0
  counterpart and stays empty until you do. Using it warns when your
  own code or arguments supplied the name, and logs at INFO when it merely
  came off disk, which is not something you can edit. `Distribution1D.gini`
  is unchanged in meaning and does not warn; `.gini_counts` is new. Change
  `"Gini index"` to `"1D Gini index (values)"` to keep 1.1.0's numbers, or
  to `"1D Gini index (counts)"` for the inequality across the histogram's
  bin counts.

- **`gini_index` now rejects negative input, not just a negative result.**
  `[-1, 2]` returned 1.5 and `[-0.5, 0.2, 3, 4]` returned 0.61, neither a
  Gini coefficient of anything, and both went into stored results for the
  log-ratio features. Such a value is now NaN, logged at INFO. On the
  bundled dataset this turns the values-Gini of the four log-ratio features
  entirely NaN, so those cells become unfittable by construction rather than
  producing a meaningless fit.

- **A regression cell's permutation p-value no longer depends on what else
  was swept.** Each cell seeded its permutation test from a positional index
  into (columns x metrics x features), so adding a metric -- or simply
  registering another feature in an existing project -- silently re-rolled
  every stored p-value on the next sweep. The seed is now a digest of the
  cell's own identity. **p-values from 1.1.0 will not reproduce exactly**;
  the methodology is unchanged, only which permutations are drawn, and they
  will not move again for an unrelated reason.

- **Every stored result now records what computed it, and is reprocessed
  when that changes.** Each metric carries a version and a hash; the hash
  covers the binning only where the metric depends on it, so `Mean` is
  untouched by a change of bins while `1D Shannon entropy` is not.
  Distributions, bootstrap runs and regressions store that stamp.

  **Migration.** On the first 1.2.0 run, every 1D feature of an existing
  project recomputes once -- the values-Gini went to version 2 and the
  bin-counts Gini has no stored value at all. 2D distributions are
  untouched. A bootstrap run resets rather than recomputing per metric: its
  `completed` flag is one bit for a whole iteration, so a partial refresh
  would mix definitions within one sampling distribution. Such a run still
  READS before you re-run it.

- **Sample paths are stored absolute, and a project is movable.** A
  relative path only meant something next to the directory it was typed in.
  `registry.json` no longer stores the project's own root, so a project
  directory can be copied as a whole; the loader uses the directory it
  actually opened. Use `pylibs-stats project relocate-samples` to repoint
  raw files after a move, which a failing run now names.

- **The default project location is decided in one place.** Resolution
  order: an explicit `--root`/`project_root`, then
  `PYLIBS_STATS_PROJECTS_DIR/<name>`, then `<repo>/projects/<name>` when
  running from a git checkout, then `./projects/<name>`. **Behaviour
  change:** run from a git checkout with no `--root`, a project now resolves
  under the repository rather than the current working directory.

- **`pack`/`pack-snapshot` manifests record the package's git state, not the
  caller's.** `git_sha`/`git_dirty` described whatever repository the
  command was launched from, which for a project outside the repo was an
  unrelated repository or none. The keys keep their names and now describe
  the installed package; the full environment record sits beside them.

### Added

- **A registry of bin range methods** (`pipeline/bin_range.py`), each with a
  version, its constants and a hash: `skewness_adaptive` (the default, and
  bit-identical to 1.1.0's `window="skew"`), `medcouple`, `tukey`,
  `mean_8std`, `median_8std` and `full`. Choose one with
  `--bin-range-method` on `run-pipeline`, `run-pipeline-batch` and
  `add-bootstrap-config`; `pylibs-stats bin-range-methods` lists them. For a
  bootstrap config the method is part of the run's identity, so two methods
  get two bootstrap ids. One results store holds one method per feature at a
  time -- to compare methods side by side, use separate projects or
  `api.compute_distribution`.
- **`medcouple`**, the Hubert & Vandervieren skewness estimator, computed
  without building its O(n^2) kernel: 10^6 values in about two seconds.
- **`api.compute_distribution(values, ...)`** returns the whole metric
  vocabulary for a plain array, with no project involved -- for simulation
  studies and notebooks.
- **`api.project_hashes` / `pylibs-stats project hash [--json]`**: the
  identity of a project's inputs, definitions and stored results, including
  one derived hash per (sample, feature, metric) cell, independent of where
  the project lives. Intended as a pipeline runner's cache key; see the
  README for a Snakemake sketch.
- **Provenance.** `registry.json` gains `schema_version: 2` and a
  deduplicated record of every environment that wrote to it (package
  version, git sha/branch/dirty of the package source, Python and dependency
  versions, platform). Samples gain `raw_sha256`/`raw_size`, and a raw file
  changed in place is refused rather than mixed with results derived from
  its earlier bytes.
- The bootstrap CSV export carries each metric's version in its header.
- A warning when a project is loaded from an NFS/SMB mount, where `flock`
  may not be honoured across hosts.

### Deprecated

- `window="skew"|"full"` on `compute_distribution_1d`, in favour of
  `bin_range_method="skewness_adaptive"|"full"`. Same bounds, removed in
  1.3.0.
- The metric name `"Gini index"`, as above. Removed in 1.3.0.

### Removed

- `whisker` from `compute_distribution_1d`/`compute_distribution_2d`. It had
  no caller anywhere in the project, and it was a constant that moved the
  histogram's bounds without moving any hash -- exactly the silent drift
  this release exists to close. It now lives in `skewness_adaptive`'s
  recorded constants.

### Unchanged

- Every other stored number. A fixture of 30458 values from the bundled
  dataset is reproduced exactly, and the only differences the test allows
  are the three above, each declared with a reason.

## [1.1.0]

### Changed

- **The import package, the command and the log file are renamed.** Another
  LIBS package is published under a name that collided with ours, so the
  project's own identity moves to `pylibs-stats` throughout. This is a
  breaking change for anyone importing the package or calling the command.

  | | before | after |
  |---|---|---|
  | import package | `pylibs` | `pylibs_stats` |
  | command | `pylibs` | `pylibs-stats` |
  | façade module | `pylibs.core.api` | `pylibs_stats.core.api` |
  | per-project log file | `pylibs.log` | `pylibs_stats.log` |

  **Migration, in three lines.** Replace `pylibs.` with `pylibs_stats.` in
  your imports, replace the `pylibs` command with `pylibs-stats` in your
  scripts, and reinstall so the old console script is removed. Nothing else
  changes: the DSL verbs, every function signature and all computed results
  are untouched.

  **Existing projects keep working, unchanged.** No stored artefact ever
  carried the package name: `registry.json`, the pack and snapshot manifests
  and the zarr attributes hold none, so a project or snapshot written by an
  earlier version loads as it did. The only visible difference is that a
  project processed by both will hold two log files, the old `pylibs.log`
  beside the new one. Nothing reads either back.

  No `pylibs` alias or shim is left behind. The collision is the reason for
  the rename, so keeping the old name available would preserve exactly what
  it is meant to remove. The distribution name was already `pylibs-stats`
  and is unchanged, as is the GitHub repository.

- **New logo.** Reports carry the new wordmark on their cover page, and the
  README shows it in a light and a dark variant.

## [1.0.2]

### Fixed

- **The drawn confidence band now uses `band_df`, as documented.** Grouped
  inference stored `band_df = n_groups - 2` and the documentation said the
  band used Student's t at that figure, but `confidence_band_half_width`
  derived its degrees of freedom from `n - 2` and the report passed the
  acquisition count, so nothing in the drawing path ever read `band_df`. For
  the bundled example the band was drawn with t at 19 degrees of freedom
  instead of 5, making it about 19% too narrow.

  `confidence_band_half_width` now takes the degrees of freedom explicitly.
  The `1 / n` term still uses the acquisition count: `residual_std` is per
  unit weight and `ssxx` is the weighted sum of squares, so the total weight
  behind the fit is every acquisition, and only the degrees of freedom are
  the sample count. The drawn band now equals ordinary least squares on the
  sample means exactly.

  The fitted line, Pearson r, R², MAE and every p-value are unchanged.
  Regressions stored before 1.0.1 carry no `band_df` and keep the previous
  behaviour. Regressions stored by 1.0.1 already carry `band_df`, so they
  are drawn correctly without being recomputed.

## [1.0.1]

Two performance fixes to parallel execution. Neither changes what is
computed: results are bit-for-bit identical at every worker count, and the
checkpoint invariant that a result reaches disk before its completion flag is
unchanged.

### Fixed

- **Worker startup no longer costs one serial import per worker.** A pool's
  read-only inputs used to travel as `ProcessPoolExecutor` `initargs`, which
  the parent pickles into each new worker's `spawn` pipe one worker at a
  time. A payload above the pipe buffer blocked the parent until that child
  drained it, and the child could not drain it until it had imported the
  package, so startup grew linearly with the worker count. The inputs now go
  out of band through a state file and the pipe payload is a path, so the
  parent never blocks and workers import concurrently. Measured on the
  bundled example data, a bootstrap run of 1000 iterations went from 5.29 s
  at 8 workers to 1.81 s at 16; a 175-feature pipeline run went from 16.56 s
  at 16 workers to 2.32 s.

- **`.libs` reading no longer loads the whole archive.** The members are
  stored uncompressed, so `data` is now memory-mapped at its offset inside
  the file and `iter_window` faults in one batch at a time, the way the
  `.ELE` reader streams. Values, dtype and `capdata` behaviour are unchanged;
  a compressed `data` member still falls back to being read whole.

- **A pipeline run builds one worker pool, not one per step.** The 1D and 2D
  distribution steps now share a single pool for the whole `run_pipeline`
  call, so per-worker startup is paid once rather than twice. Batch
  processing already used a single pool across samples and is unchanged.
  The sequential path still builds no pool at all.

### Changed

- **The permutation p-value can no longer be zero.** `compute_regressions`
  estimated it as the fraction of shuffled refits with a strictly lower
  residual MAE than the real fit, which reports 0 whenever no shuffle beats
  the data. A permutation test cannot resolve a p-value below its own
  permutation count, so that 0 claimed more than the test supports. The
  estimator is now the standard corrected form

      p = (b + 1) / (n_permutations + 1)

  where `b` counts the shuffled refits whose MAE is at most the real one's,
  ties included. The unpermuted pairing is itself one of the arrangements
  being tested, which puts a floor of `1 / (n_permutations + 1)` on the
  result (Phipson & Smyth 2010). At the default 10000 permutations that floor
  is 1.0e-04.

  Every interface prints p through the new `api.format_p_value`, which
  renders a value sitting on the floor as `p < 1.0e-04` rather than as an
  estimate, and everything above it in scientific notation. Nothing else in
  the regression or correlation computation changed.

  **Stored regressions computed before this release are stale.** The
  regression and correlation layers are not hash-guarded, so nothing
  invalidates them automatically. In an existing project, re-run
  `compute_regressions`, then `compute_correlations`, then any report or
  `apply_regressions` that reads them. Old values are recognisable: a stored
  `p_value` of exactly 0.0 can only have come from the previous estimator,
  though a small non-zero value is indistinguishable between the two.

- **Group-level inference, on by default.** Acquisitions sharing a
  `sample_name`, such as the three ablation layers of one pellet, are not
  independent evidence about that pellet's composition. Treating each as its
  own regression point is pseudoreplication: it narrows the confidence band
  and shrinks the p-value without anything more having been measured.

  `compute_regressions` now takes `group_by_sample_name`, defaulting to
  True, with `--no-group-by-sample-name` on the command line. The fitted
  line, Pearson r, R² and MAE are **unchanged**, still pooled least squares
  over every acquisition. What changes is what counts as independent:

  - the confidence band comes from the acquisition-count-weighted regression
    on the per-sample means, at `n_groups - 2` degrees of freedom. Because
    the property value is constant within a sample, that weighted fit
    reproduces the pooled line exactly, in balanced and unbalanced designs
    alike, so the band stays centred on the line drawn. The weighting
    assumes each sample mean's precision is proportional to its acquisition
    count and therefore ignores between-sample variance when counts differ;
    with equal counts it reduces to the unweighted means regression.
  - the permutation test moves property values between whole samples, every
    acquisition of a sample carrying its sample's permuted value.
  - when `n_groups!` fits within `n_permutations`, every arrangement is
    enumerated rather than sampled, and the p-value is the exact share of
    arrangements whose refit MAE is at most the real one's, the identity
    included. The bundled example has 7 samples, so its 5040 arrangements
    are enumerated exactly.

  Grouping is a no-op when no sample name repeats. Seeding is unchanged and
  stays per fit cell, independent of the worker count.

  Each regression now stores `grouped`, `n_groups`, `n_acquisitions`,
  `balanced`, `permutation_mode`, `n_permutations_used`, `band_df` and
  `inference_version`, so results from before and after this release can be
  told apart. Calibration figures and the command-line listing state both
  counts, as "n = 7 samples (21 acquisitions)", and how the p-value was
  obtained. **Regressions stored by 1.0.0 must be recomputed**, as noted for
  the p-value change above.

- **The raster frame is settled once, at ingest.** Some instruments write
  `HeightPixels`/`WidthPixels` as the number of intervals between pixels
  rather than the number of pixels, so a 400x400 scan arrives as 399x399.
  `SpectrumStatsStep` now resolves the frame against the sample's own scan
  count and stores the resolved pair, keeping the original as
  `HeightPixelsHeader`/`WidthPixelsHeader` so the correction is auditable.

  Every consumer then reads one trustworthy value. Two of them failed
  silently before: `local` bootstrap resampling drew blocks from a wrongly
  shaped raster, and a valid `PixelAssignmentMatrix` was dropped for
  disagreeing with the header. Feature and applied-regression maps failed
  loudly, with "Can't reshape N values".

  **A mask now outranks a disagreeing header.** It carries one set cell per
  scan, which is checkable against the scan count, while the header is the
  part known to be unreliable, so the mask defines the frame instead of
  being discarded. A header that cannot be reconciled either way is stored
  unchanged with a warning, rather than failing a sample whose other results
  are fine. A project processed before this release must be re-run to gain
  the resolved frame, the same rule masks already follow.

### Added

- `compute_distribution_1d` takes `window`, choosing what range the
  histogram bins span: `"skew"` (the default, unchanged behaviour) uses the
  robust skew-adjusted fence, and `"full"` spans the finite data's own
  minimum to maximum, binning every value and dropping none. For a quantity
  whose range is meaningful rather than estimated, such as a probability on
  [0, 1], the rare extremes can be the interesting ones and the fence is
  exactly what discards them. Metrics computed from raw values are identical
  either way. An unknown value raises the new `DistributionError`.

- `CheckpointWriter` batches finished iterations, writing a batch of result
  rows and only then that batch's completion flags. Each write crosses
  zarr's synchronous wrapper once per call rather than once per iteration.
  An interruption between the two still leaves every iteration in the batch
  pending, never falsely complete. `run_bootstrap` takes a
  `checkpoint_batch_size` parameter, defaulting to 50; passing 1 restores the
  previous write-per-iteration behaviour. Chunk size stays 1, so shard
  processes can still write interleaved indices without contending.

- `WorkerPool`, a reusable `spawn` pool that several `execute` calls can
  submit into. `execute` takes an optional `pool` argument; callers that omit
  it get the previous behaviour of a private pool per call.

- Tests covering both guarantees: that an interrupted flush leaves results
  written and nothing flagged, that batched and unbatched writes produce
  identical arrays, and that one pipeline run constructs exactly one pool
  while the sequential path constructs none.

- `benchmarks/`, a reproducible parallel-execution benchmark over the bundled
  example data. See its README.

- **A public writer for the `.libs` format**, so data in any other format can
  be converted into a processable sample with no proprietary step:
  `api.write_libs`, the `pylibs-stats write-libs` command, and the `WRITELIBS` DSL
  verb. Spectra may be an array, a memory map, or an iterable of row blocks;
  blocks stream straight into the archive, so converting a scan larger than
  memory costs one block of RAM. Geometry comes from a raster shape or from
  per-pixel coordinates, and `order="raster"` (the default) converts plain
  row-major input into the serpentine order the format stores.
  `api.load_csv_matrix` and `api.load_array` read the CSV and NumPy inputs the
  CLI accepts. `float32` storage is supported alongside `float64`.

- **A written specification for the format**, `docs/libs_format.md`: the
  members and their dtypes, the serpentine scan order, every `params` field
  with what it unlocks, and how to read a file with NumPy alone. A README
  section covers supported inputs and conversion.

- `examples/conversion/`, worked ENVI, FITS and CSV-matrix conversions. The
  ENVI and FITS examples use `spectral` and `astropy`, which are optional and
  used only there -- no new dependency reaches `pylibs-stats`.

### Unchanged

- The `spawn` start method, every chunk size, and all computation.

## [1.0.0]

First public release.
