# Customer churn prediction: accuracy, dependence and decision costs

**MAST6100 — Machine and Deep Learning | Individual project | University of Kent**

## Executive summary

This project compares ordinary and ridge logistic regression, a support vector machine (SVM), random forest (RF) and a deep neural network (DNN) for telecom customer churn prediction in R. The investigation evaluates probability prediction, discrimination, calibration, robustness to dataset dependence and hypothetical retention decision costs.

The original nested cross-validation selected the DNN by log-loss. It also achieved the lowest log-loss on the protected test partition (0.090909), although its advantage over RF and SVM was not conclusive under the original bootstrap assumptions. A subsequent development-only investigation identified strong repetition in the original row ordering at multiples of 50. When entire periodic groups and identical predictor profiles were kept together, all five classifiers deteriorated and ridge logistic regression became the strongest probability predictor. The DNN's log-loss increased from 0.122491 to 1.271309 under this fixed-specification comparison.

**The central conclusion is that the apparent advantage of complex classifiers depends materially on the validation design.** The original test results are preserved, but should not be interpreted as established performance on independent new customers. Ridge regression is a candidate for further independent validation, not a retrospectively selected or validated deployment model.

## Research objectives and dataset

The research investigates whether nonlinear and deep learning classifiers improve on logistic regression, whether their advantages persist under different dependence assumptions, and how predicted probabilities can inform cost-sensitive classification.

The [Iranian Churn dataset](https://doi.org/10.24432/C5JW3Z), from the UCI Machine Learning Repository, describes telecom usage over a 12-month period. According to the [source documentation](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset), predictors summarise the first nine months and churn is recorded at month 12, providing a three-month prediction horizon.

| Dataset characteristic | Value |
|---|---:|
| Observations | 3,150 |
| Original predictors | 13 |
| Churners | 495 (15.71%) |
| Non-churners | 2,655 (84.29%) |
| Missing or non-finite values | 0 |
| Duplicate complete rows beyond first occurrence | 300 |
| Retained primary predictors | 10 |
| Development observations | 2,523 (395 churners) |
| Protected test observations | 627 (100 churners) |

Age is redundant with Age Group. Status and Customer Value are excluded from the primary predictor set because of possible outcome-proxy concerns and insufficient information about the derivation of Customer Value; this is a conservative modelling choice, not evidence of confirmed leakage. Their predictive contribution is investigated separately. Seven observations have Charge Amount equal to 10, outside the documented range of 0–9; these are retained without arbitrary recoding. Identical records are retained because common customer identity cannot be established.

The original data are preserved in [`data/raw/Customer Churn.csv`](data/raw/Customer%20Churn.csv) under the Creative Commons Attribution 4.0 International licence (CC BY 4.0). Data quality checks and exploratory results are recorded in `R/01_data_quality.R` and `R/04_eda.R`.

## Principal findings

### Original development and protected test evaluation

The following table reports the original nested grouped cross-validation results and the subsequent evaluation of the frozen full-development models. Log-loss was the primary selection criterion. Lower log-loss and Brier score, and higher ROC-AUC and average precision, indicate better performance on the corresponding criteria.

| Model | Nested CV log-loss | Test log-loss | Test Brier | Test ROC-AUC | Test average precision |
|---|---:|---:|---:|---:|---:|
| Prevalence baseline | 0.434019 | 0.438855 | 0.134061 | 0.500000 | 0.159490 |
| Ordinary GLM | 0.223743 | 0.230388 | 0.071530 | 0.933245 | 0.775045 |
| Ridge GLM | 0.222346 | 0.237600 | 0.073253 | 0.927571 | 0.760051 |
| SVM | 0.139492 | 0.092880 | **0.025860** | 0.992846 | **0.964574** |
| Random forest | 0.127151 | 0.099814 | 0.028199 | **0.992884** | 0.961616 |
| DNN | **0.123299** | **0.090909** | 0.028023 | 0.990987 | 0.957782 |

At the fixed threshold of 0.5, the DNN identifies 88 of 100 test churners, with 11 false positives (96.33% accuracy and 92.96% balanced accuracy). SVM has the lowest Brier score and highest average precision; RF has the highest ROC-AUC.

The prespecified DNN-minus-RF test log-loss difference is −0.008905, with a paired grouped bootstrap 95% percentile interval of [−0.027725, 0.011806]. The corresponding secondary DNN-minus-SVM difference is −0.001971, with interval [−0.016219, 0.015175]. Both intervals include zero; neither establishes superiority or equivalence. The DNN-minus-GLM secondary intervals favour DNN, conditional on the original bootstrap assumptions and without multiplicity adjustment.

![Paired grouped bootstrap intervals for test log-loss differences](figures/23_test_logloss_differences.png)

*Negative differences favour DNN. RF is the prespecified primary comparator. The intervals depend on the assumption of independent predictor-profile groups, which is questioned by the subsequent dependence investigation.*

Full results: [development comparison](results/glm_svm_rf_dnn_comparison.csv), [test comparison](results/test_model_comparison.csv), [paired differences](results/test_paired_differences.csv), [test ROC curves](figures/20_test_roc.png), [precision-recall curves](figures/21_test_precision_recall.png) and [reliability diagrams](figures/22_rf_dnn_reliability.png).

## Dataset dependence and robustness

The post-evaluation development-only investigation examines the original row positions rather than the renumbered development subset. At a separation of 50 rows, 107 of 2,014 comparable pairs have identical retained predictor profiles, and 127 match on at least nine of ten predictors. Churn outcomes agree in 98.06% of these pairs, compared with 73.99% agreement expected from their marginal class proportions (descriptive Cohen's kappa = 0.9256).

| Original row offset | Comparable pairs | Identical profiles | At least nine predictors equal | Outcome agreement | Kappa |
|---:|---:|---:|---:|---:|---:|
| 49 | 1,996 | 0 | 0 | 77.61% | 0.1315 |
| 50 | 2,014 | 107 | 127 | 98.06% | 0.9256 |
| 51 | 1,990 | 1 | 3 | 76.58% | 0.1074 |
| 100 | 1,951 | 1 | 31 | 98.67% | 0.9495 |
| 150 | 1,930 | 1 | 13 | 98.29% | 0.9351 |
| 200 | 1,902 | 4 | 30 | 98.48% | 0.9422 |

![Row-offset diagnostics of periodic dependence](figures/26_dependence_lag_diagnostics.png)

Grouping by position within each 50-row cycle yields 35 positions with no churners and seven with only churners. All 50 positions are represented across all five original development folds. Of 1,481 pairs at lag 50 that cross original validation folds, 1,454 share the same outcome (98.18%). The pattern raises concerns about statistical dependence beyond exact predictor duplication. It does not establish a common customer identity, a particular data-generation mechanism or fabrication. Row position is used only as a grouping diagnostic, never as a predictor.

### Alternative validation design

Connected components preserve both identical predictor profiles and periodic positions. Seventeen original profile groups span multiple positions; combining both restrictions produces 43 alternative groups from 2,262 development profile groups. The largest component contains 391 observations, including 154 churners. Five alternative folds are constructed using group sizes and class counts, without selecting on model performance. Exact class balance is impossible with these intact components; validation prevalence ranges from 11.02% to 26.32%. All outer folds and their training-side SVM calibration folds contain both classes.

The five final specifications are refitted under both the original and alternative folds, without retuning. Preprocessing and SVM calibration remain training-side and group-aware. This fixed-specification comparison is separate from the original nested CV and evaluates sensitivity to the grouping assumption; neither scheme constitutes independent validation of the original hyperparameter selection procedure.

| Model | Original fixed CV log-loss | Alternative log-loss | Increase | Original pooled AUC | Alternative pooled AUC |
|---|---:|---:|---:|---:|---:|
| Prevalence baseline | 0.434019 | 0.443724 | 2.24% | 0.4867 | 0.3853 |
| Ordinary GLM | 0.223743 | 0.454437 | 103.11% | 0.9299 | 0.8154 |
| Ridge GLM | 0.222188 | **0.364788** | 64.18% | 0.9346 | **0.8298** |
| SVM | 0.136560 | 0.448046 | 228.10% | 0.9741 | 0.5959 |
| Random forest | 0.127725 | 0.482042 | 277.40% | 0.9815 | 0.7475 |
| DNN | **0.122491** | 1.271309 | 937.88% | **0.9827** | 0.7572 |

![Fixed-specification model performance under alternative grouping](figures/28_dependence_model_comparison.png)

Ridge is the only classifier with lower alternative log-loss than the fold-specific prevalence baseline, improving upon it by 17.79%. Its Brier skill is 22.25%, while the DNN's is −24.56%. DNN loss is approximately 10.38 times its original fixed-specification value. Its alternative fold losses range from 0.376048 to 2.306048 despite low final training objectives. This is consistent with poor transfer to withheld periodic groups, not proof that model complexity alone causes the deterioration.

SVM calibration slopes are substantially smaller under alternative grouping, and no churners are classified as positive at threshold 0.5. Pair-weighted within-fold AUC also deteriorates for every fitted classifier; ordinary GLM leads that measure under alternative grouping (0.8363, compared with ridge at 0.8242). The prevalence baseline has AUC 0.5 within each fold, but its pooled AUC differs because training prevalence varies between folds.

The observed deterioration reflects a combination of grouping, training composition, class prevalence and calibration differences. The comparison is exploratory and is not a causal estimate of leakage bias. The original holdout remains protected from tuning but independence beyond identical profiles is not established. The original bootstrap intervals may understate uncertainty if dependence extends across the resampled profile groups.

Full results: [lag diagnostics](results/dependence_lag_summary.csv), [position summary](results/dependence_position_summary.csv), [alternative fold composition](results/dependence_fold_balance.csv), [fixed-specification comparisons](results/dependence_model_comparison.csv), [pooled scores](results/dependence_model_pooled_scores.csv), [position figure](figures/27_dependence_position_groups.png) and [fold-level losses](figures/29_dependence_fold_logloss.png).

## Commercial decision analysis

Probability prediction and the decision to target a customer are distinct objectives. A post-evaluation exploration uses only the original archived development out-of-fold (OOF) predictions. With false-positive cost normalised to one and false-negative cost equal to r, total misclassification cost is `r × FN + FP`. Under calibrated probabilities, constant error costs and zero cost for correct classifications, the theoretical decision threshold is `1 / (1 + r)`.

| Model | 1:1 | 2:1 | 5:1 | 10:1 |
|---|---:|---:|---:|---:|
| Ordinary GLM | 250 | 406 | 654 | 802 |
| Ridge GLM | 242 | 383 | 613 | 769 |
| SVM | 145 | 184 | 300 | 460 |
| Random forest | **128** | **140** | **242** | 389 |
| DNN | 134 | 190 | 273 | **346** |

*Observed total costs under theoretical thresholds of 0.5, 0.3333, 0.1667 and 0.0909, respectively.* RF leads three scenarios; DNN leads the 10:1 scenario, with 11.05% lower observed cost than RF. These thresholds are determined by assumed costs rather than optimised against the observed outcomes, avoiding the additional selection optimism of empirical threshold fitting.

| Model | 1:1 | 2:1 | 5:1 | 10:1 |
|---|---:|---:|---:|---:|
| Ordinary GLM | 247 | 402 | 637 | 753 |
| Ridge GLM | 240 | 376 | 601 | 759 |
| SVM | 129 | 175 | 282 | 408 |
| Random forest | **109** | **139** | **204** | **266** |
| DNN | 131 | 186 | 247 | 327 |

*Empirical minimum observed costs.* The exact search over distinct probability cutoffs produces optimistic, sample-specific minima, not validated future costs. RF's empirical cost at 5:1 is 17.41% below DNN's. Its larger empirical improvements in several scenarios are consistent with imperfect calibration of its smoothed vote probabilities; sampling variation and selection optimism may also contribute.

![Hypothetical misclassification cost curves](figures/25_threshold_decision_cost.png)

*Markers indicate empirical minima; vertical lines indicate the fixed and theoretical thresholds. Vertical scales differ between panels.* These scenarios assume hypothetical costs, not observed retention profitability, intervention effectiveness or campaign budgets. Moreover, the decision analysis inherits the original grouping limitations. No new threshold is applied to the protected test data. See [scenario results](results/threshold_cost_scenarios.csv) and [threshold-dependent performance](figures/24_threshold_sensitivity_specificity.png).

## Statistical methodology

### Original validation and evaluation

The initial design groups identical retained predictor profiles before the stratified development–test split. Nested five-fold grouped cross-validation uses five inner folds for tuning and five outer folds for performance estimation. Transformations and standardisation are fitted using the relevant training partitions only. Development-wide exploratory analysis informs the candidate specifications; nested estimates are not wholly independent of these design choices.

Log-loss is the primary criterion, with numerical clipping at 1e-15. Brier score, Brier skill, ROC-AUC and average precision provide complementary evaluations; classification metrics use a fixed threshold of 0.5. The baseline uses training prevalence. Calibration is described by mean probabilities and reliability diagrams.

DNN selection precedes test evaluation. The [final evaluation protocol](FINAL_EVALUATION_PROTOCOL.md) and input checksum manifest were committed before test results were examined ([protocol commit](https://github.com/awskhalid33/Customer-Churn/commit/43c4cbf44e394960c2fe7c39ce1189fd949257b6)). The test evaluation uses 1,999 paired profile-group bootstrap draws (seed 11201), with identical resampled rows across models. All draws succeed. Intervals are percentile intervals conditional on the frozen fitted models, assuming independent groups. Secondary contrasts are unadjusted for multiplicity.

### Model specifications

| Classifier | Final specification |
|---|---|
| Ordinary GLM | Binomial logit, maximum likelihood, raw quantitative predictors |
| Ridge GLM | Log-transformed usage and failure predictors, standardisation, L2 penalty with lambda = 0.0001 |
| SVM | Radial kernel, C = 100, gamma = 0.1, raw predictors, grouped training-side sigmoid calibration |
| Random forest | 500 trees, mtry = 10, nodesize = 1, smoothed vote probabilities |
| DNN | 13 encoded inputs, hidden layers 32 and 16 (ReLU), sigmoid output, 993 trainable parameters, Adam, learning rate 0.001, L2 = 0.0001, batch size 32, 150 epochs |

The ridge model considers raw and log transformations with 31 candidate penalty strengths. SVM tuning initially uses a smaller cost grid, subsequently expanded after inspecting development results; the expanded CV estimates may be optimistic. One outer training partition selects C = 1000 at the upper grid boundary; full-development tuning selects C = 100.

RF tuning compares 12 configurations using grouped inner CV; out-of-bag estimates are not used because identical profiles may cross in-bag/out-of-bag samples. Final mtry = 10 corresponds to bagging without random predictor subsampling, whereas outer-fold selections use mtry = 3 or 5. Smoothed probabilities use `(positive votes + 0.5) / (number of trees + 1)`. Held-out grouped permutation importance measures increases in log-loss rather than training impurity reduction. Correlated predictors and artificial combinations limit interpretation.

DNN tuning compares two architectures, two transformations, two learning rates and four epoch checkpoints (32 specifications). The final network uses standardised non-log-transformed quantitative predictors. The selected architecture, learning rate and epochs are at upper candidate-grid boundaries; further expansion is avoided to limit development-informed refinement. TensorFlow deterministic operations and fixed seeds support within-environment reproducibility. Native Keras model storage and separate preprocessing metadata are checked by reloaded prediction equivalence.

Supplementary GLM analysis distinguishes transformation effects from ridge penalisation, investigates omitted predictors, and uses mean bias-reduced logistic regression to address separation. Odds ratios, grouped bootstrap intervals and simulated half-normal residual diagnostics support interpretation, subject to sparse categories, dependence and the absence of causal identification.

## Limitations and implications

- **Dependence and generalisability:** neither exact-profile nor periodic connected groups are verified customer identifiers. The periodic investigation is post hoc and does not establish the mechanism generating the row structure. The alternative CV is a stress test rather than an external or temporal validation study. Its fold compositions differ, and the same fixed specifications were previously selected on the development data.
- **Uncertainty:** the original bootstrap does not capture model-training or selection uncertainty, or dependence across profile groups. Its nominal coverage is uncertain given the observed periodicity. The exploratory sensitivity analysis does not replace these intervals or provide independent deployment validation.
- **Model selection:** the initial EDA, expanded SVM grid and boundary-limited tuning introduce potential selection optimism. The original DNN selection remains fixed; the ridge result motivates further research rather than retrospective re-selection on the holdout.
- **Interpretation:** coefficients and importance measures are associative, not causal. Sparse groups can destabilise ordinary GLM estimates; a numerically converged fit does not resolve separation. Calibration and threshold selection are distinct from discrimination.
- **Commercial relevance:** costs are hypothetical and empirical thresholds are optimised and assessed on the same OOF predictions. No profit-maximising policy or customer intervention effectiveness can be inferred.
- **Reproducibility:** exact results across software versions and platforms are not established. The verified local environment is documented below.

Independent customer identifiers, documented ordering provenance, and a separate temporal or customer-level validation dataset would be necessary to resolve the principal generalisability concern.

## Reproducing the analysis

### Software environment

The verified development environment is R 4.5.2 on macOS (Apple Silicon), Python 3.11.18, Keras 3.16.0 and TensorFlow 2.22.0. Recorded versions are in [package_versions.csv](results/package_versions.csv), [backend_versions.csv](results/backend_versions.csv) and [session_info.txt](results/session_info.txt).

```r
install.packages(c("glmnet", "e1071", "pROC", "brglm2",
                   "hnp", "png", "randomForest", "keras3",
                   "tensorflow", "reticulate"))
```

The command installs available package versions; consult the recorded versions for the verified configuration. For macOS or Linux, a Python 3.11 virtual environment can be configured as follows:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install keras==3.16.0 tensorflow==2.22.0
```

In a fresh R session at the repository root, before initialising Keras or TensorFlow:

```r
reticulate::use_python(".venv/bin/python", required = TRUE)
```

These environment recreation instructions have not been independently tested on another machine. Interpreter paths and package availability vary by operating system. The verified R interfaces are keras3 1.5.1, tensorflow 2.20.0 and reticulate 1.47.0. TensorFlow runs on CPU. The diagnostic concerning the unrecognised `use_unbounded_threadpool` attribute is reported as ignored by the backend; training, prediction and model serialisation checks succeeded despite it.

### Choose the appropriate reproduction workflow

Clone or download the repository and set the R working directory to its root. The original model files and frozen inputs are included. **Use separate fresh checkouts for development retraining and reproduction of archived final results.** Retraining may change binary model objects or numerical exports, causing the frozen checksum validation to fail.

#### A. Reproduce the archived protected test evaluation

Use the original committed files without executing `run_all.R` first. Configure the backend in a fresh R session, then run the preflight:

```r
Sys.unsetenv("CHURN_EVALUATE_TEST")
source("R/11_final_evaluation.R")
```

To explicitly reproduce the published test results:

```r
Sys.setenv(CHURN_EVALUATE_TEST = "yes")
source("R/11_final_evaluation.R")
Sys.unsetenv("CHURN_EVALUATE_TEST")
```

The script validates the frozen-input manifest and loads the original fitted models. It does not refit or recalibrate them. The test partition is only accessed for evaluation after the explicit opt-in; reproduction is not a new model-selection exercise.

#### B. Reproduce the supplementary analyses

In a fresh checkout with the archived inputs intact, run:

```r
source("R/12_threshold_analysis.R")
source("R/13_dependence_sensitivity.R")
source("R/14_dependence_model_comparison.R")
source("R/15_report_figures.R")
```

Section 12 uses archived OOF probabilities. Section 13 generates the alternative fold manifest and diagnostics. Section 14 uses that manifest, imports whitelisted fitting functions without executing the original training scripts, and refits fixed specifications on development folds only. Sections 12–14 do not modify the original evaluation outputs or save replacement final models. Configure the Python backend before Section 14.

Script 15 generates the combined validation sensitivity figure directly from the archived pooled and fold-specific performance scores. It reconciles all 12 pooled log-loss values with the 60 individual fold scores and verifies that the input checksums remain unchanged. No model fitting or protected test evaluation is performed.

The resulting [Figure 30](figures/30_report_grouped_validation.svg) is used as Figure 6.2 in the academic report.

#### C. Reproduce the development training pipeline

In a separate checkout, configure the software environment and run:

```r
source("run_all.R")
```

This runs Sections 1–10 in order, checks required packages and performs a synthetic neural network backend check. It deliberately excludes protected test evaluation and the post-evaluation supplements. A regenerated development pipeline is not guaranteed to produce byte-identical frozen inputs. Do not change the published lock to bypass a checksum failure.

### Execution times

Recorded development runtimes using the verified environment:

| Script | Seconds |
|---|---:|
| 01 — Data quality | 0.060 |
| 02 — Validation design | 0.011 |
| 03 — CV folds | 0.044 |
| 04 — EDA | 20.286 |
| 05 — Shared functions | 0.572 |
| 06 — Logistic regression | 1.478 |
| 07 — SVM | 76.248 |
| 08 — Supplementary GLM | 13.582 |
| 09 — Random forest | 114.978 |
| 10 — DNN | 1020.452 |
| **Total** | **1247.711** |

The development pipeline took approximately 20.80 minutes, excluding package checks and supplementary backend verification. DNN tuning accounts for 81.79% of this time, with 200 nested tuning trajectories and 40 further full-development tuning trajectories. The fixed-specification dependence comparison (Section 14) took 0.89 minutes in its recorded execution. Timings vary with hardware and software. See [runtime.csv](results/runtime.csv).

## Repository structure

| Path | Purpose |
|---|---|
| `R/01`–`R/05` | Data quality, validation, EDA and shared functions |
| `R/06`–`R/10` | Classifier development and supplementary GLM inference |
| `R/11_final_evaluation.R` | Prespecified protected test evaluation |
| `R/12_threshold_analysis.R` | Exploratory decision-cost analysis |
| `R/13_dependence_sensitivity.R` | Dependence diagnostics and alternative fold construction |
| `R/14_dependence_model_comparison.R` | Fixed-specification validation sensitivity |
| `R/15_report_figures.R` | Reproducible report visualisation of grouped validation sensitivity |
| `data/raw/` | Original, unmodified dataset |
| `data/splits/` | Original holdout and CV manifests |
| `results/` | Numerical results, alternative fold manifest, checksum and version records |
| `figures/` | 30 exploratory, diagnostic and comparative figures |
| `models/` | Frozen fitted models and preprocessing objects |
| `FINAL_EVALUATION_PROTOCOL.md` | Prespecified evaluation methodology |
| `run_all.R` | Development-only execution pipeline |

## References

- UCI Machine Learning Repository. *Iranian Churn* [dataset]. https://doi.org/10.24432/C5JW3Z
- Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80(1), 27–38. https://doi.org/10.1093/biomet/80.1.27
- Kosmidis, I. and Firth, D. (2021). Jeffreys-prior penalty, finiteness and shrinkage in binomial-response generalized linear models. *Biometrika*, 108(1), 71–82. https://doi.org/10.1093/biomet/asaa052
- Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, pp. 61–74.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. https://doi.org/10.1023/A:1010933404324
- Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980
