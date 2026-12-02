# Wafer Yield Optimization & DoE

Advanced Python for Machine Learning (25CS03HT0301)
Integrated Cross-Unit Assignment
Assignment 40
Name: Paridhi Srivastava    Roll no.: CSE-A10-B2-18

## What the project is about

In a chip fab, the poly-silicon etch step has four settings: chuck temperature, chamber pressure, RF power and gas flow. Wrong settings show up much later as fewer good dies and
as patterns on the wafer map (bad centre, bad edge ring, scratches, small clusters). Each etch chamber also drifts between maintenance (PM) cycles.

Real fab data is confidential, so `generate_data.py` makes a fake data set in which the true yield formula is known. That way we can check whether the analysis finds the right answer.

## How to run

Needs Python 3.10 or newer, and Java 17 or newer (for Spark).

```
pip install -r requirements.txt
python generate_data.py
python unit1_pipeline.py
python unit2_doe.py
python unit3_numpy.py
python unit4_storage_plots.py
python unit5_spark.py
python unit5_deeplearning.py
```

Run them in this order, because each file uses the files saved by the one before.
Everything is created by the run: `data/` (raw data, HDF5 file, Parquet table) and
`outputs/` (figures, results, model). The seed is 40, so numbers repeat on the same
computer; deep learning numbers can change a little on another computer.

## Files

| file | unit | what it does |
|---|---|---|
| `generate_data.py` | - | fake data and the shared settings |
| `unit1_pipeline.py` | I | classes `Lot`, `Wafer`, `DieMap`, `ChamberSensor`, the `WaferMapAlignmentError` exception, pandas merge |
| `unit2_doe.py` | II | Patsy formula with `**3`, `anova_lm`, scikit-learn model and set-point search |
| `unit3_numpy.py` | III | radial mask with broadcasting, `ufunc.outer` for Moran's I, Numba `@vectorize` |
| `unit4_storage_plots.py` | IV | HDF5 structured arrays, `@njit` template matching, contour and response-surface plots |
| `unit5_spark.py` | V | PySpark job with a broadcast join, uses the wheel |
| `unit5_deeplearning.py` | V | FastAI `vision_learner` and the PyTorch fusion model |
| `yieldaudit-src/` | V | source of the wheel |
| `dist/` | V | the built wheel `yieldaudit-0.3.1-py3-none-any.whl` |

To rebuild the wheel: `python -m build --wheel yieldaudit-src --outdir dist`

## Data

48 lots of 25 wafers = 1200 wafers, from two fabs (FAB-N1 and FAB-N2) with four chambers
each (CH-A to CH-D). Each wafer is a 32 x 32 grid with 732 dies. CH-C is made worse on
purpose (it is 55 days past PM, noisier, drifting RF power).

The DoE uses the first 3 lots of FAB-N1: 16 corner runs x 4 replicates + 11 centre points
= 75 wafers in random order. The other wafers are normal production.

Some problems are added on purpose so the error handling has something to catch: about 1 %
of die maps are shifted by two columns, and some sensor traces have missing values.

## Unit notes

**Unit I.** `DieMap` raises `WaferMapAlignmentError` when a map is shifted or has the wrong
shape. `ChamberSensor` raises `SensorTraceError` when more than 20 % of a channel is
missing; short gaps are filled by interpolation. Bad wafers are written to
`outputs/results/quarantine.csv`. The final table comes from four pandas merges (recipe,
sort yield, sensor summary, tool info, labels) and the wafers with a bad die map are dropped.

**Unit II.** The formula `yield_pct ~ (temp_c + pressure_c + rf_power_c + gas_flow_c)**3`
gives 15 columns (intercept, 4 main effects, 6 two-way, 4 three-way). It is fitted on the 64
corner runs and `anova_lm` shows which terms matter (`doe_anova.csv`). A scikit-learn
pipeline (degree 3 polynomial + one-hot chamber/fab + RidgeCV, checked with GroupKFold by
lot) predicts yield. The best set-points come from a grid search followed by L-BFGS-B
(`optimal_setpoints.csv`). If a best value lies at the edge of the tested range, a
confirmation run is needed before changing a real recipe.

**Unit III.** Radial distance and zone masks use broadcasting (a row of shape (1, 32)
against a column of shape (32, 1)). `np.subtract.outer` gives all die-to-die distances,
which become the weights for Moran's I. Random failures give a value near 0 and clustered
patterns give a clearly higher value. `murphy_yield` and `poisson_d0` are Numba `@vectorize`
functions, checked against a plain NumPy version.

**Unit IV.** The HDF5 file has one group per fab with a structured-array index, gzip
compressed wafer maps and chamber traces. `@njit(parallel=True)` compares every wafer with a
centre and an edge-ring template. Figures are saved in `outputs/figures/`.

**Unit V.** The Spark job reads the sensor traces from Parquet (partitioned by fab), checks
the schema, builds features per wafer, joins the small tool table with a broadcast join and
computes a rolling RF offset per chamber. `catalyst_plan.txt` should contain
`BroadcastHashJoin`. The `yieldaudit` wheel is passed to Spark with `spark.submit.pyFiles`.
Spark only puts `.py`, `.zip`, `.egg` and `.jar` files on the Python path, so the job copies
the wheel with a `.zip` name (a pure Python wheel is a zip file). Deep learning classifies
the five defect patterns, validating on the newest 20 % of lots: FastAI ResNet-18 (not
pretrained) against a small PyTorch model that joins a CNN on the wafer map with an MLP on
the recipe and Spark sensor features.

## Results

Fill this in after running the project (see `outputs/results/` and `outputs/figures/`):

* Which DoE terms were significant:
* Best set-points and predicted yield:
* Moran's I by pattern:
* Spark chamber health result:
* Deep learning accuracy and macro-F1 (both models):

## Limitations

* The data is synthetic, not from a real fab.
* Spark runs in `local[2]` only, not on a cluster.
* There are few scratch and local-cluster wafers in validation, so those scores are noisy.
* ResNet-18 is trained from scratch so that it works offline; pretrained weights would
  probably do better.


