## Reproducing the Analysis

The analysis was developed using R version 4.5.2. Package versions and session information are recorded in `results/package_versions.csv` and `results/session_info.txt`.

### Required Packages

Install the packages required for the current development pipeline:

```r
install.packages(c("glmnet", "e1071", "pROC", "brglm2", "hnp", "png"))
```

The additional packages `randomForest`, `keras3`, `tensorflow` and `reticulate` are intended for the subsequent modelling stages.

### Execution

Clone or download the repository and open it as an RStudio project or set the working directory to the repository root.

Run:

```r
source("run_all.R")
```

The script checks package availability and executes the development analysis in the required order, including data quality checks, grouped validation, exploratory analysis, logistic regression, support vector machines and supplementary GLM inference.

Individual modelling scripts may also be executed separately once their prerequisite data partitions and results have been generated.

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

Random seeds and validation manifests are retained to support reproducibility. The development pipeline does not evaluate the protected test partition.

### Methodological References

Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80(1), 27–38. https://doi.org/10.1093/biomet/80.1.27

Kosmidis, I. and Firth, D. (2021). Jeffreys-prior penalty, finiteness and shrinkage in binomial-response generalized linear models. *Biometrika*, 108(1), 71–82. https://doi.org/10.1093/biomet/asaa052

Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, pp. 61–74.