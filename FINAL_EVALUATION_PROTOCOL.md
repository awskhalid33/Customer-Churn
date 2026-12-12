# Final evaluation protocol

## Frozen development analysis

The development analysis is fixed at commit `de6c8b48518c870a88b1be7269c0755a5170a160`. The five final fitted classifiers, their preprocessing objects, the original dataset, the saved split manifests and the published development predictions and comparison are retained without modification. A checksum manifest records the precise inputs, including this protocol and the evaluation script, before test evaluation. No additional model fitting, feature selection, hyperparameter tuning, probability calibration or threshold selection is performed using the protected test partition.

The DNN is selected on the development data because its pooled nested grouped CV log-loss (0.123299) is the lowest of the five classifiers. Random forest (0.127151) is the nearest comparator. This selection remains fixed regardless of the subsequent test ranking. The final full-development RF uses all ten predictors at each split; its outer CV specifications differ from the final model. Development CV assesses the selection and fitting procedures, whereas the holdout assesses the frozen fitted models.

The archived development comparison retains the original in-memory scores. Recomputing from the exported OOF CSVs produces minute MLE AUC and average precision differences (both below 0.00002), consistent with rounding-induced ties. Preflight reports these differences, checks all other scores within numerical tolerance, and preserves the original development scores.

## Protected test partition

The existing grouped holdout contains 627 observations (100 churn and 527 non-churn). Identical retained predictor profiles do not cross the development–test boundary. Each saved model is applied to the same test predictors using its development-fitted preprocessing. The constant-probability baseline is the development prevalence, 395/2523. Outcomes are used only to calculate evaluation statistics, not to produce predictions.

## Metrics and comparisons

Log-loss is the primary criterion, with the same numerical clipping at 1e-15 used throughout development. Brier score, Brier skill relative to the training-prevalence baseline, ROC-AUC and average precision supplement the primary criterion. Accuracy, sensitivity, specificity, balanced accuracy, precision and F1 are reported at the fixed threshold of 0.5. No threshold is optimised because intervention costs and benefits are unavailable. Calibration is assessed descriptively using mean predicted probability, observed prevalence and five equal-width reliability bins fixed before evaluation. Empty bins are recorded; small bins should not be overinterpreted. Extreme probabilities are reported without modifying the fitted models.

The primary paired contrast is DNN minus RF test log-loss. Negative differences favour DNN. Secondary paired contrasts compare DNN with RF, SVM, ridge GLM and ordinary GLM on log-loss, Brier score, ROC-AUC and average precision (excluding the already designated primary contrast). Negative loss differences and positive discrimination differences favour DNN. Secondary comparisons are exploratory; intervals are not adjusted for multiplicity. No separate significance test or retrospective selection rule is applied.

## Uncertainty quantification

Use 1,999 paired empirical group-bootstrap replicates (seed 11201), sampling the observed test predictor-profile groups uniformly with replacement and retaining all rows in every sampled group, including repeated draws. The same row indices are used for all classifiers and the baseline in each replicate. Metrics are row weighted. Draws with only one outcome class are discarded and redrawn, with attempts recorded. Report 2.5th and 97.5th percentile intervals for individual model log-loss, Brier score, ROC-AUC and average precision, and for the paired contrasts. These intervals quantify test-sample uncertainty conditional on the frozen fitted models, assuming independent groups; they do not reproduce the original stratified holdout design, capture model-training or selection uncertainty, or establish temporal or external generalisability. Group identifiers are predictor profiles, not known customer identifiers.

## Execution

Keep `run_all.R` as the development-only pipeline. From the repository root in a fresh R session, run `source("R/11_final_evaluation.R")` with `CHURN_EVALUATE_TEST` unset. This preflight checks development results, group allocation, final specifications and the saved model prediction interfaces using development predictors only. It writes `results/final_evaluation_lock.csv` if no lock exists. Existing locks must match the current inputs exactly.

Review and commit this protocol, the evaluation script and the checksum manifest before evaluating the holdout. Then explicitly opt in using `Sys.setenv(CHURN_EVALUATE_TEST = "yes")`, source the evaluation script, and unset the variable with `Sys.unsetenv("CHURN_EVALUATE_TEST")`. Re-execution with the same frozen inputs is for reproducibility only, not further model development. Test results and figures are stored separately from the development outputs.
