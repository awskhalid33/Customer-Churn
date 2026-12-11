# MAST6100 Individual Project
# Predicting Customer Churn
# Section 5: Preprocessing and model evaluation functions
# R version 4.5.2

# Load development observations and their saved fold assignments.

load_development <- function() {
  
  data_file <- "data/raw/Customer Churn.csv"
  
  stopifnot(unname(tools::md5sum(data_file)) ==
              "e5362c3e5787dadd4e21eb606509bc03")
  
  raw_data <- read.csv(data_file, check.names = FALSE)
  holdout <- read.csv("data/splits/holdout.csv")
  folds <- read.csv("data/splits/cv_folds.csv")
  
  dev_index <- which(holdout$partition == "Development")
  
  stopifnot(identical(dev_index, folds$row_id),
            identical(holdout$group_id[dev_index],
                      folds$group_id),
            length(dev_index) == 2523)
  
  dev <- raw_data[dev_index, ]
  
  dev <- dev[, !names(dev) %in%
               c("Age", "Status", "Customer Value")]
  
  names(dev) <- c("CallFailure", "Complaints", "SubscriptionLength",
                  "ChargeAmount", "SecondsOfUse", "FrequencyOfUse",
                  "FrequencyOfSMS", "DistinctCalledNumbers",
                  "AgeGroup", "TariffPlan", "Churn")
  
  stopifnot(!anyNA(dev),
            sum(dev$Churn) == 395,
            ncol(dev) == 11)
  
  return(list(data = dev, folds = folds))
}

# Construct a common numerical design matrix.
# Age Group 3 is the reference category as it represents
# the largest age group in the development dataset.

make_design <- function(d, transformation = "raw") {
  
  stopifnot(transformation %in% c("raw", "log"),
            all(d$AgeGroup %in% 1:5),
            all(d$TariffPlan %in% 1:2),
            all(d$Complaints %in% 0:1))
  
  continuous <- c("CallFailure", "SubscriptionLength",
                  "ChargeAmount", "SecondsOfUse",
                  "FrequencyOfUse", "FrequencyOfSMS",
                  "DistinctCalledNumbers")
  
  x <- as.matrix(d[, continuous])
  
  # log(1 + x) accommodates customers recording zero usage.
  
  if (transformation == "log") {
    
    log_variables <- c("CallFailure", "SecondsOfUse",
                       "FrequencyOfUse", "FrequencyOfSMS",
                       "DistinctCalledNumbers")
    
    stopifnot(all(x[, log_variables] >= 0))
    
    x[, log_variables] <- log1p(x[, log_variables])
  }
  
  x <- cbind(x,
             Complaints = d$Complaints,
             TariffPlan2 = as.integer(d$TariffPlan == 2),
             AgeGroup1 = as.integer(d$AgeGroup == 1),
             AgeGroup2 = as.integer(d$AgeGroup == 2),
             AgeGroup4 = as.integer(d$AgeGroup == 4),
             AgeGroup5 = as.integer(d$AgeGroup == 5))
  
  storage.mode(x) <- "double"
  
  return(x)
}

# Estimate standardisation parameters from training data only.
# Binary indicators are left on their original 0-1 scale
# to avoid amplifying rare categories through standardisation.

fit_preprocessor <- function(train, transformation = "raw",
                             standardise = TRUE) {
  
  x <- make_design(train, transformation)
  
  scale_columns <- c("CallFailure", "SubscriptionLength",
                     "ChargeAmount", "SecondsOfUse",
                     "FrequencyOfUse", "FrequencyOfSMS",
                     "DistinctCalledNumbers")
  
  centres <- colMeans(x[, scale_columns, drop = FALSE])
  
  scales <- apply(x[, scale_columns, drop = FALSE], 2, sd)
  
  # Constant predictors must not cause division by zero.
  
  scales[scales == 0] <- 1
  
  return(list(transformation = transformation,
              standardise = standardise,
              columns = colnames(x),
              scale_columns = scale_columns,
              centres = centres,
              scales = scales))
}

# Apply previously estimated preprocessing parameters.

apply_preprocessor <- function(d, prep) {
  
  x <- make_design(d, prep$transformation)
  
  stopifnot(identical(colnames(x), prep$columns))
  
  if (prep$standardise) {
    
    columns <- prep$scale_columns
    
    x[, columns] <- sweep(x[, columns, drop = FALSE],
                          2, prep$centres, "-")
    
    x[, columns] <- sweep(x[, columns, drop = FALSE],
                          2, prep$scales, "/")
  }
  
  stopifnot(all(is.finite(x)))
  
  return(x)
}

# Probability-based evaluation

# Numerical clipping prevents log(0). Unmodified probabilities
# are retained for the Brier score and ranking metrics.
# Log-loss is a strictly proper scoring rule that rewards accurate
# probabilities and penalises confident incorrect predictions.
# It is the primary criterion for hyperparameter selection.

log_loss <- function(y, p) {
  
  stopifnot(length(y) == length(p),
            all(y %in% 0:1),
            all(is.finite(p)),
            all(p >= 0 & p <= 1))
  
  eps <- 1e-15
  
  p <- pmin(pmax(p, eps), 1 - eps)
  
  -mean(y * log(p) + (1 - y) * log1p(-p))
}
# Brier score measures mean squared probability prediction error.
# Lower values indicate more accurate probability estimates.
brier_score <- function(y, p) {
  
  stopifnot(length(y) == length(p),
            all(y %in% 0:1),
            all(is.finite(p)),
            all(p >= 0 & p <= 1))
  
  mean((y - p)^2)
}

# ROC-AUC is calculated using the rank-sum representation.
# Average ranks give half credit to tied predictions.

roc_auc <- function(y, p) {
  
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  
  stopifnot(n1 > 0, n0 > 0)
  
  r <- rank(p, ties.method = "average")
  
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Average precision is the recall-weighted sum of precision.
# Tied probabilities are evaluated at a common threshold.
# Average precision summarises precision across recall increments
# and complements ROC-AUC given the relatively low churn prevalence.
average_precision <- function(y, p) {
  
  stopifnot(sum(y == 1) > 0)
  
  ord <- order(p, decreasing = TRUE)
  
  y_sorted <- y[ord]
  p_sorted <- p[ord]
  
  ends <- cumsum(rle(p_sorted)$lengths)
  
  tp <- cumsum(y_sorted)[ends]
  
  precision <- tp / ends
  recall <- tp / sum(y)
  
  sum(diff(c(0, recall)) * precision)
}

# Combine discrimination, probability accuracy and
# threshold-dependent classification metrics.
# p_baseline must be estimated from the relevant training data.

score_probabilities <- function(y, p, p_baseline,
                                threshold = 0.5) {
  
  stopifnot(length(y) == length(p),
            all(y %in% 0:1),
            length(unique(y)) == 2,
            all(is.finite(p)),
            all(p >= 0 & p <= 1),
            length(p_baseline) %in% c(1, length(y)),
            all(is.finite(p_baseline)),
            all(p_baseline >= 0 & p_baseline <= 1),
            length(threshold) == 1,
            threshold >= 0, threshold <= 1)
  
  baseline <- rep(p_baseline, length.out = length(y))
  
  # Brier Skill Score measures proportional improvement relative to
  # the training-prevalence benchmark. Negative values indicate
  # performance inferior to the baseline.
  
  bs <- brier_score(y, p)
  bs_baseline <- brier_score(y, baseline)
  
  predicted <- as.integer(p >= threshold)
  
  tp <- sum(predicted == 1 & y == 1)
  tn <- sum(predicted == 0 & y == 0)
  fp <- sum(predicted == 1 & y == 0)
  fn <- sum(predicted == 0 & y == 1)
  
  # Balanced accuracy gives equal weight to sensitivity and specificity,
  # preventing the majority class from dominating the accuracy measure.
  
  sensitivity <- tp / (tp + fn)
  specificity <- tn / (tn + fp)
  
  precision <- if (tp + fp > 0) {
    tp / (tp + fp)
  } else {
    NA_real_
  }
  
  c(LogLoss = log_loss(y, p),
    Brier = bs,
    BaselineBrier = bs_baseline,
    BrierSkill = 1 - bs / bs_baseline,
    ROC_AUC = roc_auc(y, p),
    AveragePrecision = average_precision(y, p),
    Accuracy = (tp + tn) / length(y),
    Sensitivity = sensitivity,
    Specificity = specificity,
    BalancedAccuracy = (sensitivity + specificity) / 2,
    Precision = precision,
    F1 = 2 * tp / (2 * tp + fp + fn))
}
