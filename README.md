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

TensorFlow emits diagnostic messages concerning the unrecognised use_unbounded_threadpool operation attribute. The backend reports that the attribute is ignored. Training, prediction, numerical validation and model serialisation checks complete successfully despite these messages. The software environment is retained to preserve the verified configuration.


### Execution

Clone or download the repository and open it as an RStudio project or set the working directory to the repository root.

Run:

```r
source("run_all.R")
```

The script checks package availability and executes the development analysis in the required order, including data quality checks, grouped validation, exploratory analysis, logistic regression, support vector machines, supplementary GLM inference, random forest and deep neural networks. A synthetic neural network test additionally verifies the deep learning environment.

Individual modelling scripts may also be executed separately once their prerequisite data partitions and results have been generated.

### Execution Times

The following elapsed times were recorded using R 4.5.2 on macOS (Apple Silicon).

| Script | Runtime (seconds) |
|---|---:|
| `01_data_quality.R` | 0.060 |
| `02_validation_design.R` | 0.011 |
| `03_cv_folds.R` | 0.044 |
| `04_eda.R` | 20.286 |
| `05_model_functions.R` | 0.572 |
| `06_logistic_regression.R` | 1.478 |
| `07_support_vector_machine.R` | 76.248 |
| `08_glm_supplementary.R` | 13.582 |
| `09_random_forest.R` | 114.978 |
| `10_deep_neural_network.R` | 1020.452 |
| **Total** | **1247.711** |

The deep neural network is the most computationally intensive component, accounting for approximately 81.79% of total script execution time. Its tuning procedure evaluates 32 candidate specifications using 200 training trajectories within nested grouped cross-validation and a further 40 during full-development hyperparameter selection.

The measured analysis takes approximately 20.80 minutes, excluding package checks and supplementary backend verification. Execution times vary with hardware and software configuration.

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

Nested cross-validation estimates the performance of the hyperparameter selection and fitting procedure rather than the particular final fitted model. The outer random forest specifications select mtry values of 3 or 5, whereas full-development tuning selects mtry = 10.

The SVM uses sigmoid-calibrated probabilities, while random forest uses smoothed tree-vote proportions. Comparisons therefore concern the complete predictive pipelines and remain descriptive.

Permutation importance is calculated using the outer-fold forests and their corresponding held-out validation partitions. It measures increases in predictive log-loss rather than accumulated training impurity reduction.

The deep neural network uses two fully connected hidden layers with ReLU activation functions and a sigmoid output. Architecture, predictor transformation, learning rate and epoch count are selected within grouped inner cross-validation using unpenalised predictive log-loss.

The final neural network contains 993 trainable parameters, with 13 encoded inputs, hidden layers of 32 and 16 neurons and a single sigmoid output. It uses standardised, non-log-transformed quantitative predictors, the Adam optimiser, a learning rate of 0.001, an L2 penalty of 0.0001, a batch size of 32 and 150 training epochs.
The selected architecture, learning rate and epoch count are at their respective upper grid boundaries. The optimum may therefore lie beyond the candidate grid. No further expansion is undertaken to limit development-informed refinement.

TensorFlow deterministic operations and fixed random seeds are used to support reproducibility. The standalone and integrated analyses reproduce the same reported performance metrics in the verified development environment. Exact reproducibility across different hardware and software configurations is not guaranteed.

The final neural network is stored in native Keras format, with separate preprocessing and specification metadata. A prediction-equivalence check verifies successful model serialisation.

Random seeds and validation manifests are retained to support reproducibility. The development pipeline does not evaluate the protected test partition.

### Methodological References

Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80(1), 27–38. https://doi.org/10.1093/biomet/80.1.27

Kosmidis, I. and Firth, D. (2021). Jeffreys-prior penalty, finiteness and shrinkage in binomial-response generalized linear models. *Biometrika*, 108(1), 71–82. https://doi.org/10.1093/biomet/asaa052

Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, pp. 61–74.

Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. https://doi.org/10.1023/A:1010933404324

Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimisation. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980