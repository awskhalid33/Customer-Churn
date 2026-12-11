# MAST6100 Individual Project
# Predicting Customer Churn
# Section 7: Support vector machine
# R version 4.5.2
# e1071 version 1.7-17

source("R/05_model_functions.R")

project <- load_development()

dev <- project$data
folds <- project$folds

stopifnot(requireNamespace("e1071", quietly = TRUE))

dir.create("results", showWarnings = FALSE)
dir.create("models", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# Compare 32 configurations covering different levels of
# regularisation, kernel flexibility and predictor transformation.

svm_grid <- expand.grid(
  Transformation = c("raw", "log"),
  Cost = c(0.1, 1, 10, 100),
  Gamma = c(0.01, 0.05, 0.1, 0.5),
  stringsAsFactors = FALSE)

print(svm_grid)

# 7.1 Grouped calibration partitions

# The calibration procedure requires additional training-side folds.
# Identical predictor profiles must remain together at this level too.

make_calibration_folds <- function(y, group, k = 3, seed = 7100) {
  
  stopifnot(length(y) == length(group),
            all(y %in% 0:1))
  
  group_y <- split(y, group)
  
  group_type <- vapply(group_y, function(z) {
    if (all(z == 0)) {
      "Non-churn"
    } else if (all(z == 1)) {
      "Churn"
    } else {
      "Mixed"
    }
  }, character(1))
  
  strata <- split(names(group_type), group_type)
  
  assignment <- setNames(integer(length(group_y)),
                         names(group_y))
  
  set.seed(seed)
  
  for (g in strata) {
    
    g <- g[sample.int(length(g))]
    
    assignment[g] <- rep(sample.int(k),
                         length.out = length(g))
  }
  
  fold <- as.integer(assignment[as.character(group)])
  
  stopifnot(!anyNA(fold),
            all(fold %in% seq_len(k)),
            all(vapply(split(fold, group), function(z) {
              length(unique(z)) == 1L
            }, logical(1))),
            all(table(factor(fold, levels = seq_len(k)),
                      factor(y, levels = 0:1)) > 0))
  
  return(fold)
}

# 7.2 SVM fitting

fit_svm <- function(train, transformation, cost, gamma) {
  
  prep <- fit_preprocessor(train, transformation)
  
  x <- apply_preprocessor(train, prep)
  
  # A factor response is required for classification.
  # Automatic scaling and probability estimation are disabled
  # because both procedures are controlled explicitly.
  
  model <- e1071::svm(
    x = x,
    y = factor(train$Churn, levels = c(0, 1)),
    type = "C-classification",
    kernel = "radial",
    cost = cost,
    gamma = gamma,
    scale = FALSE,
    probability = FALSE,
    fitted = FALSE,
    tolerance = 0.001,
    cachesize = 100)
  
  stopifnot(model$tot.nSV > 0)
  
  return(list(model = model,
              prep = prep,
              cost = cost,
              gamma = gamma))
}

# Extract signed decision scores, consistently orientated
# so that positive values correspond to the churn class.

predict_svm_scores <- function(fit, newdata) {
  
  x <- apply_preprocessor(newdata, fit$prep)
  
  predicted <- predict(fit$model, newdata = x,
                       decision.values = TRUE,
                       probability = FALSE)
  
  decision <- attr(predicted, "decision.values")
  
  stopifnot(is.matrix(decision),
            ncol(decision) == 1,
            nrow(decision) == nrow(newdata))
  
  pair <- strsplit(colnames(decision)[1], "/",
                   fixed = TRUE)[[1]]
  
  stopifnot(length(pair) == 2,
            setequal(pair, c("0", "1")))
  
  score <- as.numeric(decision[, 1])
  
  if (pair[1] == "0") {
    score <- -score
  }
  
  nonzero <- abs(score) > 1e-10
  
  # Check orientation against the predicted class labels.
  # Observed outcomes are not required for this check.
  
  stopifnot(all(is.finite(score)),
            all((score[nonzero] > 0) ==
                  (as.character(predicted[nonzero]) == "1")))
  
  return(score)
}

# 7.3 Logistic calibration

# Minimise penalised binary cross-entropy using optim().
# A non-negative slope prevents reversal of decision score rankings.
# The small fixed penalty protects against calibration separation.

fit_calibrator <- function(y, score, penalty = 1e-4) {
  
  stopifnot(length(y) == length(score),
            all(is.finite(score)),
            all(y %in% 0:1),
            length(unique(y)) == 2)
  
  centre <- mean(score)
  spread <- sd(score)
  
  if (spread == 0) {
    spread <- 1
  }
  
  z <- (score - centre) / spread
  
  objective <- function(theta) {
    
    eta <- theta[1] + theta[2] * z
    
    # Stable evaluation of log(1 + exp(eta)).
    
    softplus <- pmax(eta, 0) + log1p(exp(-abs(eta)))
    
    mean(softplus - y * eta) +
      penalty * theta[2]^2 / 2
  }
  
  gradient <- function(theta) {
    
    eta <- theta[1] + theta[2] * z
    residual <- plogis(eta) - y
    
    c(mean(residual),
      mean(residual * z) + penalty * theta[2])
  }
  
  fit <- optim(
    par = c(qlogis(mean(y)), 1),
    fn = objective,
    gr = gradient,
    method = "L-BFGS-B",
    lower = c(-Inf, 0),
    upper = c(Inf, Inf),
    control = list(maxit = 1000, pgtol = 1e-8))
  
  stopifnot(fit$convergence == 0,
            all(is.finite(fit$par)))
  
  return(list(intercept = fit$par[1],
              slope = fit$par[2],
              centre = centre,
              spread = spread,
              penalty = penalty))
}

apply_calibrator <- function(score, calibration) {
  
  z <- (score - calibration$centre) /
    calibration$spread
  
  p <- plogis(calibration$intercept +
                calibration$slope * z)
  
  stopifnot(all(is.finite(p)),
            all(p >= 0 & p <= 1))
  
  return(p)
}

# Generate training-side out-of-fold decision scores before
# fitting the calibration function. Each calibration observation
# is excluded from the SVM used to calculate its score.

fit_calibrated_svm <- function(train, group, transformation,
                               cost, gamma, seed = 7100) {
  
  calibration_fold <- make_calibration_folds(
    train$Churn, group, k = 3, seed = seed)
  
  calibration_scores <- rep(NA_real_, nrow(train))
  
  for (j in sort(unique(calibration_fold))) {
    
    tr_index <- which(calibration_fold != j)
    va_index <- which(calibration_fold == j)
    
    stopifnot(length(intersect(group[tr_index],
                               group[va_index])) == 0)
    
    fit <- fit_svm(train[tr_index, ],
                   transformation, cost, gamma)
    
    calibration_scores[va_index] <-
      predict_svm_scores(fit, train[va_index, ])
  }
  
  stopifnot(!anyNA(calibration_scores))
  
  calibration <- fit_calibrator(
    train$Churn, calibration_scores)
  
  # Refit the classifier using the entire training partition.
  # Calibration parameters remain estimated from held-out scores.
  
  final_fit <- fit_svm(train, transformation, cost, gamma)
  
  return(list(svm = final_fit,
              calibration = calibration,
              calibration_folds = calibration_fold))
}

predict_calibrated_svm <- function(fit, newdata) {
  
  score <- predict_svm_scores(fit$svm, newdata)
  
  apply_calibrator(score, fit$calibration)
}

# 7.4 Inner cross-validation

# Hyperparameters are selected using calibrated probabilities,
# rather than classification accuracy or uncalibrated scores.

tune_svm <- function(d, group, fold_assignment,
                     seed = 7200) {
  
  stopifnot(length(fold_assignment) == nrow(d),
            length(group) == nrow(d),
            !anyNA(fold_assignment))
  
  results <- svm_grid
  
  results$LogLoss <- NA_real_
  results$Brier <- NA_real_
  results$ROC_AUC <- NA_real_
  
  for (g in seq_len(nrow(results))) {
    
    specification <- results[g, ]
    
    p <- rep(NA_real_, nrow(d))
    
    for (j in sort(unique(fold_assignment))) {
      
      tr_index <- which(fold_assignment != j)
      va_index <- which(fold_assignment == j)
      
      stopifnot(length(intersect(group[tr_index],
                                 group[va_index])) == 0)
      
      # Calibration is repeated within each inner training
      # partition, excluding the inner validation observations.
      
      fit <- fit_calibrated_svm(
        train = d[tr_index, ],
        group = group[tr_index],
        transformation = specification$Transformation,
        cost = specification$Cost,
        gamma = specification$Gamma,
        seed = seed + j)
      
      p[va_index] <- predict_calibrated_svm(
        fit, d[va_index, ])
    }
    
    stopifnot(!anyNA(p))
    
    results$LogLoss[g] <- log_loss(d$Churn, p)
    results$Brier[g] <- brier_score(d$Churn, p)
    results$ROC_AUC[g] <- roc_auc(d$Churn, p)
    
    cat(sprintf(
      "Candidate %02d/%02d | %s | C = %g | gamma = %g | Log-loss = %.5f\n",
      g, nrow(results),
      specification$Transformation,
      specification$Cost,
      specification$Gamma,
      results$LogLoss[g]))
  }
  
  # Prefer lower cost and gamma if log-loss values are exactly tied.
  
  results <- results[order(results$LogLoss,
                           results$Cost,
                           results$Gamma,
                           results$Transformation), ]
  
  rownames(results) <- NULL
  
  return(list(best = results[1, ],
              results = results))
}

# 7.5 Outer cross-validation

oof <- data.frame(
  RowID = folds$row_id,
  GroupID = folds$group_id,
  Fold = folds$outer_fold,
  Churn = dev$Churn,
  Baseline = NA_real_,
  SVM = NA_real_)

selected <- list()
tuning_history <- list()
outer_scores <- list()
diagnostics <- list()

analysis_start <- Sys.time()

for (o in sort(unique(folds$outer_fold))) {
  
  cat("\nOuter fold", o, "\n")
  
  train_index <- which(folds$outer_fold != o)
  valid_index <- which(folds$outer_fold == o)
  
  train <- dev[train_index, ]
  valid <- dev[valid_index, ]
  
  train_group <- folds$group_id[train_index]
  valid_group <- folds$group_id[valid_index]
  
  stopifnot(length(intersect(train_group,
                             valid_group)) == 0)
  
  inner_fold <- folds[[paste0("inner_for_outer_", o)]]
  
  stopifnot(all(is.na(inner_fold[valid_index])),
            !anyNA(inner_fold[train_index]))
  
  tuning <- tune_svm(
    d = train,
    group = train_group,
    fold_assignment = inner_fold[train_index],
    seed = 7200 + 100 * o)
  
  best <- tuning$best
  
  selected[[o]] <- cbind(Fold = o, best)
  
  tuning_history[[o]] <- cbind(Fold = o, tuning$results)
  
  cat("\nSelected SVM configuration:\n")
  print(selected[[o]])
  
  # Refit and recalibrate using the complete outer training partition.
  
  final_fit <- fit_calibrated_svm(
    train = train,
    group = train_group,
    transformation = best$Transformation,
    cost = best$Cost,
    gamma = best$Gamma,
    seed = 7800 + o)
  
  p <- predict_calibrated_svm(final_fit, valid)
  
  p0 <- mean(train$Churn)
  
  oof$Baseline[valid_index] <- p0
  oof$SVM[valid_index] <- p
  
  nsv <- final_fit$svm$model$tot.nSV
  
  diagnostics[[o]] <- data.frame(
    Fold = o,
    TrainingSize = nrow(train),
    SupportVectors = nsv,
    SupportVectorPercentage = 100 * nsv / nrow(train),
    CalibrationIntercept = final_fit$calibration$intercept,
    CalibrationSlope = final_fit$calibration$slope,
    MinimumProbability = min(p),
    MaximumProbability = max(p))
  
  scores <- score_probabilities(valid$Churn, p, p0)
  
  outer_scores[[o]] <- data.frame(
    Fold = o, Model = "SVM", as.list(scores))
  
  cat("\nOuter validation results:\n")
  print(round(scores, 5))
  
  print(diagnostics[[o]])
}

stopifnot(!anyNA(oof),
          nrow(oof) == 2523,
          !anyDuplicated(oof$RowID))

selected <- do.call(rbind, selected)
tuning_history <- do.call(rbind, tuning_history)
outer_scores <- do.call(rbind, outer_scores)
diagnostics <- do.call(rbind, diagnostics)

cat("\nSelected SVM specifications across outer folds:\n")
print(selected)

# Every outer tuning procedure selects C = 100 and gamma = 0.1.
# Raw predictors are preferred in three folds and log predictors in two.
# The cost optimum is at the upper grid boundary, so larger values
# deserve investigation before the SVM specification is locked.

cat("\nSupport vector and calibration diagnostics:\n")
print(diagnostics)

# Support vectors account for 14.62% to 16.22% of outer training samples.
# Calibration slopes are positive (3.163 to 4.109) on the standardised
# score scale. Positive slopes preserve within-model score rankings,
# but do not establish reliable probability calibration by themselves.

# 7.6 Pooled out-of-fold performance

svm_scores <- score_probabilities(
  y = oof$Churn,
  p = oof$SVM,
  p_baseline = oof$Baseline)

svm_comparison <- data.frame(
  Model = "SVM", as.list(svm_scores))

cat("\nPooled SVM performance:\n")
print(svm_comparison, digits = 5, row.names = FALSE)

# Compare the SVM and GLMs using identical development observations
# and the same outer validation partitions.

glm_oof <- read.csv("results/glm_oof_predictions.csv")

stopifnot(identical(glm_oof$RowID, oof$RowID),
          identical(glm_oof$GroupID, oof$GroupID),
          identical(glm_oof$Fold, oof$Fold),
          identical(glm_oof$Churn, oof$Churn),
          isTRUE(all.equal(glm_oof$Baseline, oof$Baseline)))

glm_comparison <- read.csv("results/glm_cv_comparison.csv")

comparison <- rbind(glm_comparison, svm_comparison)

cat("\nComparison with logistic regression:\n")
print(comparison, digits = 5, row.names = FALSE)

# SVM log-loss is 0.14154 compared with 0.22235 for ridge,
# a reduction of approximately 36.34%.
# Brier score falls from 0.068542 to 0.040802 (40.47% reduction).
# Brier Skill Score is 69.11% against the training-prevalence baseline.

# ROC-AUC and average precision increase to 0.97454 and 0.89629.
# The SVM has lower log-loss and Brier score and higher ROC-AUC
# than both GLMs in every outer fold.

# At the common threshold of 0.5, sensitivity reaches 75.19%
# and specificity is 97.51%. Relative to ridge, 63 additional churn
# cases are correctly identified and 28 fewer false positives occur.
# F1 increases from 0.65915 to 0.79732.

# The results support nonlinear classification on development data.
# The overlapping CV training partitions are not independent experiments;
# statistical significance and final test performance remain unestablished.

write.csv(oof, "results/svm_oof_predictions.csv",
          row.names = FALSE)

write.csv(selected, "results/svm_selected_parameters.csv",
          row.names = FALSE)

write.csv(tuning_history, "results/svm_tuning_history.csv",
          row.names = FALSE)

write.csv(outer_scores, "results/svm_outer_scores.csv",
          row.names = FALSE)

write.csv(diagnostics, "results/svm_diagnostics.csv",
          row.names = FALSE)

write.csv(svm_comparison, "results/svm_cv_comparison.csv",
          row.names = FALSE)

write.csv(comparison, "results/glm_svm_comparison.csv",
          row.names = FALSE)

# 7.7 Final development-data fitting

# Select the configuration for final evaluation using all development
# observations and their existing grouped CV assignments.

cat("\nFull-development SVM tuning:\n")

final_tuning <- tune_svm(
  d = dev,
  group = folds$group_id,
  fold_assignment = folds$outer_fold,
  seed = 8100)

final_best <- final_tuning$best

cat("\nSelected full-development SVM specification:\n")
print(final_best)

cat("\nTen leading candidate configurations:\n")
print(head(final_tuning$results, 10))

# Raw predictors with C = 100 and gamma = 0.1 minimise log-loss
# (0.1346686). The log specification at the same C and gamma has
# higher ROC-AUC (0.9788326) but higher log-loss (0.1371704).
# Selection follows the prespecified probability-based criterion.
# These tuning scores are not independent performance estimates.
# The cost grid boundary remains a limitation of this initial search.

final_svm <- fit_calibrated_svm(
  train = dev,
  group = folds$group_id,
  transformation = final_best$Transformation,
  cost = final_best$Cost,
  gamma = final_best$Gamma,
  seed = 8200)

cat("\nFinal SVM summary:\n")
print(summary(final_svm$svm$model))

cat("\nFinal number of support vectors:",
    final_svm$svm$model$tot.nSV, "\n")

cat("Percentage of development observations used as support vectors:",
    round(100 * final_svm$svm$model$tot.nSV / nrow(dev), 3),
    "%\n")

cat("\nFinal calibration parameters:\n")
print(final_svm$calibration)

# The refitted SVM uses 370 support vectors (14.665% of development data).
# The logistic calibration intercept is -4.099782 and the slope is
# 3.956949, applied to scores centred at -2.102264 and scaled by 2.116499.

# Calibration scores originate from smaller training subsets than the
# refitted SVM. Differences in score distributions may affect calibration;
# reliability must be examined during the final comparative analysis.

write.csv(final_tuning$results,
          "results/svm_final_tuning.csv",
          row.names = FALSE)

saveRDS(list(
  svm = final_svm,
  specification = final_best,
  baseline_probability = mean(dev$Churn)),
  "models/svm_model.rds")

# 7.8 Hyperparameter tuning plots

# Separate panels show how the interaction between cost and gamma
# influences cross-validated probability accuracy.

png("figures/08_svm_tuning.png",
    width = 2200, height = 1200, res = 200)

par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1))

gamma_values <- sort(unique(svm_grid$Gamma))

plot_colours <- c("steelblue", "darkorange",
                  "darkgreen", "purple")

loss_range <- range(final_tuning$results$LogLoss)

for (tr in c("raw", "log")) {
  
  plot(NULL,
       xlim = range(log10(svm_grid$Cost)),
       ylim = loss_range,
       xlab = expression(log[10](C)),
       ylab = "Cross-validated log-loss",
       main = ifelse(tr == "raw", "Raw predictors",
                     "Log-transformed predictors"))
  
  for (j in seq_along(gamma_values)) {
    
    z <- final_tuning$results[
      final_tuning$results$Transformation == tr &
        final_tuning$results$Gamma == gamma_values[j], ]
    
    z <- z[order(z$Cost), ]
    
    lines(log10(z$Cost), z$LogLoss,
          type = "b", pch = 16,
          col = plot_colours[j], lwd = 2)
  }
  
  if (final_best$Transformation == tr) {
    
    points(log10(final_best$Cost),
           final_best$LogLoss,
           pch = 8, cex = 1.8, lwd = 2)
  }
  
  legend("topright",
         legend = paste("Gamma =", gamma_values),
         col = plot_colours,
         lwd = 2, pch = 16, bty = "n")
}

dev.off()

# 7.9 Preliminary ROC comparison

png("figures/09_glm_svm_roc.png",
    width = 1600, height = 1600, res = 200)

roc_predictions <- list(
  "Ordinary GLM" = glm_oof$MLE,
  "Ridge GLM" = glm_oof$Ridge,
  "SVM" = oof$SVM)

roc_colours <- c("grey40", "steelblue", "darkorange")

roc_objects <- lapply(roc_predictions, function(p) {
  
  pROC::roc(response = oof$Churn,
            predictor = p,
            levels = c(0, 1),
            direction = "<",
            quiet = TRUE)
})

plot(roc_objects[[1]],
     legacy.axes = TRUE,
     col = roc_colours[1],
     lwd = 2,
     main = "Development out-of-fold ROC curves",
     xlab = "False positive rate",
     ylab = "True positive rate")

for (j in 2:length(roc_objects)) {
  
  lines(roc_objects[[j]],
        col = roc_colours[j], lwd = 2)
}

auc_values <- vapply(roc_objects, function(r) {
  as.numeric(pROC::auc(r))
}, numeric(1))

legend("bottomright",
       legend = paste0(names(roc_predictions),
                       " (AUC = ",
                       sprintf("%.4f", auc_values), ")"),
       col = roc_colours,
       lwd = 2, bty = "n")

dev.off()

cat("\nSupport vector machine analysis completed.\n")
cat("Development observations:", nrow(dev), "\n")
cat("Final test evaluation performed: No\n")

cat("Elapsed time in minutes:",
    round(as.numeric(difftime(Sys.time(), analysis_start,
                              units = "mins")), 2), "\n")

sessionInfo()
