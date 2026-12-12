# Customer-Churn

A comparative statistical analysis of customer churn using generalised linear models, classical machine learning classifiers and deep neural networks in R.

## Dataset

The Iranian Churn dataset was obtained from the UCI Machine Learning Repository. It contains 3,150 observations, 13 predictor variables and a binary response indicating customer churn.

Source: https://doi.org/10.24432/C5JW3Z

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

The original dataset is retained without modification in `data/raw/Customer Churn.csv`. Data quality checks are implemented in `R/01_data_quality.R`.

## Reproducing the Analysis

The analysis was developed using R version 4.5.2. Package versions and session information are recorded in `results/package_versions.csv` and `results/session_info.txt`.

### Required Packages

Install the packages required for the current development pipeline:

```r
install.packages(c("glmnet", "e1071", "pROC", "brglm2",
                   "hnp", "png", "randomForest", "keras3",
                   "tensorflow", "reticulate"))
```

The deep learning component uses the keras3 R interface with a TensorFlow backend. A compatible Python environment containing Keras and TensorFlow must also be configured. The execution script verifies backend functionality using a small synthetic neural network and records the Python-side software versions in `results/backend_versions.csv`.

The verified deep learning environment uses Python 3.11.18, Keras 3.16.0 and TensorFlow 2.22.0, accessed through keras3 1.5.1 and tensorflow 2.20.0 in R.

The TensorFlow backend is configured for CPU execution. Successful model construction, compilation, training and prediction have been verified using synthetic observations.

Python-side versions are recorded in `results/backend_versions.csv`.

Execution times for individual analysis scripts are recorded in `results/runtime.csv`.

### Execution

Clone or download the repository and open it as an RStudio project or set the working directory to the repository root.

Run:

```r
source("run_all.R")
```

The script checks package availability and executes the development analysis in the required order, including data quality checks, grouped validation, exploratory analysis, logistic regression, support vector machines, supplementary GLM inference and random forest. A synthetic neural network test verifies the deep learning environment.

Individual modelling scripts may also be executed separately once their prerequisite data partitions and results have been generated.

### Execution Times

The following elapsed times were recorded using R 4.5.2 on macOS (Apple Silicon).

| Script | Runtime (seconds) |
|---|---:|
| `01_data_quality.R` | 0.088 |
| `02_validation_design.R` | 0.011 |
| `03_cv_folds.R` | 0.072 |
| `04_eda.R` | 16.321 |
| `05_model_functions.R` | 0.577 |
| `06_logistic_regression.R` | 1.454 |
| `07_support_vector_machine.R` | 75.990 |
| `08_glm_supplementary.R` | 13.697 |
| `09_random_forest.R` | 113.648 |
| **Total** | **221.858** |

Random forest and SVM are the most computationally intensive components of the current pipeline. Random forest evaluates 12 candidate configurations with 500 trees per forest, while SVM evaluates 48 configurations with additional grouped probability calibration folds.

The measured analysis takes approximately 3.70 minutes, excluding package checks and backend verification. Execution times vary with hardware and software configuration.

Individual script runtimes are recorded automatically in `results/runtime.csv`.

### Repository Structure

| Directory | Contents |
|---|---|
| `R/` | Statistical analysis and modelling scripts |
| `data/raw/` | Original, unmodified dataset |
| `data/splits/` | Development–test and cross-validation manifests |
| `results/` | Numerical results and software-version records |
| `figures/` | Exploratory, diagnostic and comparative figures |
| `models/` | Fitted model objects |

### Validation and Reproducibility

Identical retained predictor profiles are grouped to prevent their allocation across training and validation partitions. Hyperparameter selection is conducted within the training partitions of nested grouped cross-validation.

The expanded SVM cost grid was introduced following the initial development analysis. Its revised cross-validation performance is therefore exploratory and may contain selection optimism.

The third outer training partition selects C = 1000, the upper boundary of the expanded cost grid, suggesting that its optimum may lie beyond the search range. The final full-development specification selects C = 100. No further grid expansion is undertaken to limit development-informed refinement.

Random forest hyperparameters are selected using a fixed grid of 12 candidate configurations within nested grouped cross-validation. Each forest contains 500 trees. Out-of-bag estimates are not used for model selection because identical predictor profiles may appear in both in-bag and out-of-bag observations.

The final development-data specification selects mtry = 10 and nodesize = 1, corresponding to bagging without random predictor subsampling. Both hyperparameters are at their feasible boundaries.

Smoothed tree-vote proportions are used as probability estimates. Grouped validation permutation importance provides descriptive interpretation without influencing predictor selection.

Random seeds and validation manifests are retained to support reproducibility. The development pipeline does not evaluate the protected test partition.

### Methodological References

Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80(1), 27–38. https://doi.org/10.1093/biomet/80.1.27

Kosmidis, I. and Firth, D. (2021). Jeffreys-prior penalty, finiteness and shrinkage in binomial-response generalized linear models. *Biometrika*, 108(1), 71–82. https://doi.org/10.1093/biomet/asaa052

Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, pp. 61–74.

Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. https://doi.org/10.1023/A:1010933404324