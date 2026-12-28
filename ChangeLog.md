# Version 2.2.0 (in development)

## 🧠 Models and training

- Added `DeepRbfRegressor` and `DeepRbfClassifier`. Each Gaussian layer learns centers in the preceding layer's activation space. The linear readout can use all hidden layers or only the last layer.
- Added `RbfTransformer` to reuse fitted RBF features with other scikit-learn estimators. Automatic layer bandwidths use training data only.
- Added `OlsRbfRegressor` and `OlsRbfClassifier`. Orthogonal least squares selects centers by incremental explained target energy. Inspect `center_indices_` and `error_reduction_ratios_`. The candidate pool, tolerance and center limit control cost and network size.
- Added `GradientRbfRegressor` and `GradientRbfClassifier`. Variable projection solves for output weights at each L-BFGS-B step. Analytic gradients update centers and log widths. The fit records objective history, iteration count and convergence status.
- Added `center_search_radius` to NIA training. A positive value enables bounded center offsets alongside widths and optional L2 regularization. Fixed centers remain the default and reuse precomputed distances.
- Replaced explicit matrix inversion with least-squares solves. Positive integer and NumPy scalar penalties now enable regularization. Invalid widths, penalties, search bounds and unsupported objectives fail early.
- Fixed the NIA regularization flag so the winning penalty affects both fitness and the final readout. DBSCAN now returns one mean per non-noise cluster and reports an empty clustering.

## 🎯 Validation and reproducibility

- NIA training reserves 20% for validation by default and stratifies classification splits. Set `validation_fraction=None` to select on training data as in 2.1. Supply `transformer` to fit preprocessing on internal training rows. The final readout uses all supplied rows with the selected basis held fixed.
- Added `Data.split_train_validation_test` with fractions relative to the original dataset. `split_train_test(inplace=False)` returns a split without overwriting stored data.
- Reinitialize center finders and optimizers on each fit. Respect seed zero, explicit finder seeds and seeded pipeline steps. Optimizer settings and caller-owned objects remain unchanged.
- Isolated candidate evaluation for sequential, swarm, threaded and process execution. Parallel-capable optimizers can evaluate candidates without sharing mutable network weights. Different update modes may produce different trajectories.
- `NiaRbfTuner` now accepts a cloneable estimator or pipeline, named nested parameters and custom CV splits. Each candidate reuses the same folds. Every fold fits a fresh clone. Custom splits must have disjoint train and validation rows. For an implicit estimator with no center-count search, the smallest training fold caps the default center count. The tuner records the raw mean validation score and refits the winner. `SequenceVar` supports architecture search.

## 📐 Estimator API and metrics

- Restored scikit-learn estimator tags, cloneable constructors, fitted checks and feature validation. Standard, advanced and NIA models work with `Pipeline`, cross-validation and grid search. Fitted attributes use trailing underscores with aliases for existing access patterns.
- Regression `score` now reports scikit-learn R². Use the PerMetrics name `R2S` to request squared Pearson correlation. Regression supports multiple targets, including in CV scoring and CSV prediction exports.
- Classifiers restore original labels, handle single-row predictions and return normalized, uncalibrated softmax probabilities in `classes_` order. Regressors no longer expose `predict_proba`.
- Updated metric discovery for PerMetrics 2.2.0 with 55 regression and 28 classification objective names including aliases. Probability metrics receive probabilities in binary and multiclass tasks. Multiclass label metrics default to weighted averaging. Metric dictionaries accept per-metric options.
- Added training shape for adjusted R² and residual standard error. The sklearn scoring adapter negates losses and preserves mixed-case names such as `MedAE`.
- Fixed Yeo-Johnson transformation and inversion, fitted Box-Cox parameters and scaler cloning. Pass two-dimensional data to `DataTransformer` or use `Data.scale` for vectors.
- Refit models saved by earlier versions before comparing predictions. Internal fitted state and score semantics have changed.

## 📚 Documentation, packaging and CI

- Added version navigation and self-contained release guides for 1.0.0, 2.0.0 and 2.1.0. Archived API signatures come from the corresponding Git tags. Normal builds work with a shallow clone.
- Added guides for training, validation, parallel execution, scoring and migration. Fixed links, workflow badges and examples. The examples use local datasets and keep test data outside model selection.
- Support Python 3.8 and later, MEALPY 3.1.0 and later, and PerMetrics 2.2.0 and later. Removed obsolete NumPy and pandas upper bounds. Included runtime requirements in the source distribution.
- Test Python 3.8 through 3.14 on pushes to main and development branches, pull requests and releases. CI runs estimator checks, examples, documentation tests, internal link checks, archived API verification, wheel installation and package metadata checks. Publishing requires a matching release tag and successful checks.

---------------------------------------------------------------------


# Version 2.1.0

+ Updated the `setup` file.  
+ Updated `mealpy` dependency to version **3.0.2**.  
+ Updated `citation.cff` and `MANIFEST.in` files.  
+ Improved documentation, examples, and test cases.  
+ Updated the following modules: `metrics`, `preprocessor`, and `scaler`.  
+ Fixed a bug in `get_optimizer_by_class` within the `base_rbf` and `rbf_tuner` modules.  
+ Renamed the parameter `optim_paras` to `optim_params`.  
+ Removed the `obj_weights` parameter from `NiaRbfRegressor`.  
+ Added new parameters to the following classes: `NiaRbfRegressor`, `NiaRbfClassifier`, and `NiaRbfTuner`:  
  - `lb`, `ub`, `mode`, `n_workers`, and `termination`.  
+ Fixed missing `classes_` attribute in `RbfClassifier`, `NiaRbfClassifier`, and `AdvancedRbfClassifier`.  
+ Added **pretty-printing** support for all classes.

---------------------------------------------------------------------

# Version 2.0.0

+ Rename the title of framework
+ Rename the parameter for `score`, `scores` function.
+ Fix bug OneHotEncoder class
+ Update `standard_rbf` module with: `RbfRegressor` and `RbfClassifier` classes.
+ Add `advanced_rbf` module with: `AdvancedRbfNet`, `BaseAdvancedRbf`, `AdvancedRbfRegressor`, and `AdvancedRbfClassifier` classes
+ Update `nia_rbf` module with: `NiaRbfRegressor` and `NiaRbfClassifier` for regression and classification problems.
+ Update `rbf_tuner` module with: `NiaRbfTuner` class.
+ Add `center_finder` and `kernel` modules for `advanced_rbf` module.
+ Update documentation, examples, test cases.
+ Update citation, changelog, readme.

---------------------------------------------------------------------

# Version 1.0.0

+ Add InaRbfTuner class
+ Update docs for all classes
+ Update examples and documents
+ Add ChangeLog.md

---------------------------------------------------------------------


# Version 0.2.0 

+ Add NiaRbfClassifier class
+ Add traditional RBF model: RbfRegressor and RbfClassifier
+ Update examples, tests and docs
+ Add Github workflow


---------------------------------------------------------------------

# Version 0.1.0 (First version)

+ Add infors (CODE_OF_CONDUCT.md, MANIFEST.in, LICENSE, README.md, requirements.txt, CITATION.cff)
+ Add helpers modules (`metrics`, `scaler`, `validator`, and `preprocessor`)
+ Add NiaRbfRegressor class
+ Add examples and tests folders
