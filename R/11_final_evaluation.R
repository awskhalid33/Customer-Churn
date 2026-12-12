# MAST6100 Individual Project
# Predicting Customer Churn
# Section 11: Protected test evaluation of frozen models
# R 4.5.2; verified development environment recorded in results/
# Development commit: de6c8b48518c870a88b1be7269c0755a5170a160
# Default execution is a development-only preflight. The explicit opt-in
# described in FINAL_EVALUATION_PROTOCOL.md enables test evaluation.

source("R/05_model_functions.R")

required <- c("glmnet", "e1071", "randomForest", "keras3", "tensorflow")
stopifnot(all(vapply(required, requireNamespace, logical(1), quietly = TRUE)))
keras3::use_backend("tensorflow", gpu = FALSE)
tensorflow::tf$config$experimental$enable_op_determinism()
keras3::set_random_seed(11100L)

# 11.1 Lock the evaluation design and model inputs

model_names <- c("Baseline", "MLE", "Ridge", "SVM", "RF", "DNN")
model_labels <- c("Baseline", "Ordinary GLM", "Ridge GLM", "SVM", "Random forest", "DNN")
colours <- c("grey70", "grey40", "steelblue", "darkorange3", "darkgreen", "purple4")
threshold <- 0.5
primary_model <- "DNN"
primary_comparator <- "RF"
B <- 1999L
bootstrap_seed <- 11201L
metrics <- c("LogLoss", "Brier", "ROC_AUC", "AveragePrecision")

frozen_files <- c("R/05_model_functions.R", "R/11_final_evaluation.R",
                  "FINAL_EVALUATION_PROTOCOL.md", "data/raw/Customer Churn.csv",
                  "data/splits/holdout.csv", "data/splits/cv_folds.csv",
                  "models/glm_models.rds", "models/svm_model.rds",
                  "models/rf_model.rds", "models/dnn_model.keras",
                  "models/dnn_preprocessor.rds", "results/glm_oof_predictions.csv",
                  "results/svm_oof_predictions.csv", "results/rf_oof_predictions.csv",
                  "results/dnn_oof_predictions.csv", "results/glm_svm_rf_dnn_comparison.csv")
stopifnot(all(file.exists(frozen_files)))
lock <- data.frame(File = frozen_files, MD5 = unname(tools::md5sum(frozen_files)))
stopifnot(!anyNA(lock$MD5))
lock_path <- "results/final_evaluation_lock.csv"
evaluate_test <- identical(Sys.getenv("CHURN_EVALUATE_TEST"), "yes")
if (evaluate_test || file.exists(lock_path)) {
  stopifnot(file.exists(lock_path),
            identical(read.csv(lock_path, stringsAsFactors = FALSE), lock))
}

project <- load_development()
dev <- project$data
folds <- project$folds
holdout <- read.csv("data/splits/holdout.csv")
raw_data <- read.csv("data/raw/Customer Churn.csv", check.names = FALSE)
dev_index <- which(holdout$partition == "Development")
test_index <- which(holdout$partition == "Test")
stopifnot(identical(holdout$row_id, seq_len(nrow(raw_data))),
          identical(dev_index, folds$row_id),
          length(dev_index) == 2523L, length(test_index) == 627L,
          !anyNA(holdout$group_id),
          length(intersect(holdout$group_id[dev_index], holdout$group_id[test_index])) == 0L,
          setequal(holdout$partition, c("Development", "Test")))

# Reconstruct group identifiers from the retained predictors, not outcomes.
keep <- setdiff(names(raw_data), c("Age", "Status", "Customer Value", "Churn"))
key <- do.call(paste, c(raw_data[, keep], sep = "|"))
stopifnot(identical(match(key, unique(key)), holdout$group_id))
cat("Partition and predictor-profile checks passed.\n")

# 11.2 Reconcile the development results before accessing test outcomes

glm_oof <- read.csv("results/glm_oof_predictions.csv")
svm_oof <- read.csv("results/svm_oof_predictions.csv")
rf_oof <- read.csv("results/rf_oof_predictions.csv")
dnn_oof <- read.csv("results/dnn_oof_predictions.csv")
keys <- c("RowID", "GroupID", "Fold", "Churn", "Baseline")
for (z in list(svm_oof, rf_oof, dnn_oof)) {
  stopifnot(identical(z[, keys], glm_oof[, keys]))
}
stopifnot(identical(glm_oof$RowID, folds$row_id),
          identical(glm_oof$GroupID, folds$group_id),
          identical(glm_oof$Fold, folds$outer_fold),
          identical(glm_oof$Churn, dev$Churn))
expected_baseline <- vapply(folds$outer_fold, function(o) {
  mean(dev$Churn[folds$outer_fold != o])
}, numeric(1))
stopifnot(isTRUE(all.equal(glm_oof$Baseline, expected_baseline, tolerance = 1e-12)))

dev_predictions <- cbind(glm_oof[, c("Baseline", "MLE", "Ridge")],
                         SVM = svm_oof$SVM, RF = rf_oof$RF, DNN = dnn_oof$DNN)
score_models <- function(y, predictions, baseline) {
  scores <- t(vapply(predictions, function(p) {
    score_probabilities(y, p, baseline, threshold = threshold)
  }, numeric(12)))
  data.frame(Model = rownames(scores), scores, row.names = NULL)
}
# Recompute all published metrics from the aligned OOF probabilities.
dev_recomputed <- score_models(dev$Churn, dev_predictions, dev_predictions$Baseline)
previous <- read.csv("results/glm_svm_rf_dnn_comparison.csv")
stopifnot(identical(dev_recomputed$Model, previous$Model),
          identical(names(dev_recomputed), names(previous)))
# CSV rounding can turn nearly identical MLE probabilities into exact ties.
# The committed OOF export changes MLE AUC and AP by less than 0.00002.
# Preserve the original full-precision development scores for comparison.
mle_row <- which(previous$Model == "MLE")
rank_metrics <- c("ROC_AUC", "AveragePrecision")
rounding_delta <- unlist(dev_recomputed[mle_row, rank_metrics] - previous[mle_row, rank_metrics])
stopifnot(all(abs(rounding_delta) <= 2e-5))
reconciled <- dev_recomputed
reconciled[mle_row, rank_metrics] <- previous[mle_row, rank_metrics]
stopifnot(isTRUE(all.equal(reconciled, previous, tolerance = 1e-10)))
cat("MLE rank-metric differences from CSV round-trip:\n")
print(rounding_delta)
dev_scores <- previous
ranked <- dev_scores[dev_scores$Model != "Baseline", ]
ranked <- ranked[order(ranked$LogLoss), ]
stopifnot(identical(ranked$Model[1:2], c(primary_model, primary_comparator)))
cat("Development comparison reconciled with saved OOF predictions.\n")
print(dev_scores, digits = 6, row.names = FALSE)
cat("Development-selected model:", primary_model, "| comparator:", primary_comparator, "\n")

# 11.3 Load fitted models; do not source the model-training scripts

glm_fit <- readRDS("models/glm_models.rds")
svm_fit <- readRDS("models/svm_model.rds")
rf_fit <- readRDS("models/rf_model.rds")
dnn_meta <- readRDS("models/dnn_preprocessor.rds")
dnn_model <- keras3::load_model("models/dnn_model.keras", compile = FALSE)
p0 <- mean(dev$Churn)
for (fit in list(glm_fit, svm_fit, rf_fit, dnn_meta)) {
  stopifnot(isTRUE(all.equal(fit$baseline_probability, p0, tolerance = 1e-12)))
}
stopifnot(glm_fit$mle$prep$transformation == "raw",
          glm_fit$ridge$prep$transformation == "log",
          isTRUE(all.equal(glm_fit$ridge_specification$Lambda, 1e-4)),
          svm_fit$specification$Transformation == "raw",
          svm_fit$specification$Cost == 100, svm_fit$specification$Gamma == 0.1,
          rf_fit$specification$Mtry == 10, rf_fit$specification$NodeSize == 1,
          rf_fit$specification$NTrees == 500,
          dnn_meta$specification$Architecture == "32-16",
          dnn_meta$specification$Transformation == "raw",
          dnn_meta$specification$Epochs == 150,
          dnn_meta$specification$LearningRate == 0.001,
          dnn_meta$specification$L2 == 1e-4,
          dnn_meta$specification$BatchSize == 32,
          dnn_meta$specification$Parameters == 993)

# The prediction-only functions below preserve the exact preprocessing,
# SVM score orientation and RF vote smoothing from Sections 6, 7, 9 and 10.
predict_mle <- function(fit, newdata) {
  x <- apply_preprocessor(newdata, fit$prep)
  as.numeric(predict(fit$model, newdata = as.data.frame(x), type = "response"))
}

predict_ridge <- function(fit, newdata, lambda) {
  x <- apply_preprocessor(newdata, fit$prep)
  as.numeric(predict(fit$model, newx = x, s = lambda, type = "response"))
}

predict_svm_scores <- function(fit, newdata) {
  x <- apply_preprocessor(newdata, fit$prep)
  predicted <- predict(fit$model, newdata = x, decision.values = TRUE, probability = FALSE)
  decision <- attr(predicted, "decision.values")
  stopifnot(is.matrix(decision), ncol(decision) == 1, nrow(decision) == nrow(newdata))
  pair <- strsplit(colnames(decision)[1], "/", fixed = TRUE)[[1]]
  stopifnot(length(pair) == 2, setequal(pair, c("0", "1")))
  score <- as.numeric(decision[, 1])
  if (pair[1] == "0") score <- -score
  nonzero <- abs(score) > 1e-10
  stopifnot(all(is.finite(score)),
            all((score[nonzero] > 0) == (as.character(predicted[nonzero]) == "1")))
  score
}

predict_calibrated_svm <- function(fit, newdata) {
  score <- predict_svm_scores(fit$svm, newdata)
  cal <- fit$calibration
  stopifnot(is.finite(cal$spread), cal$spread > 0)
  z <- (score - cal$centre) / cal$spread
  plogis(cal$intercept + cal$slope * z)
}

make_rf_design <- function(d) {
  columns <- c("CallFailure", "Complaints", "SubscriptionLength", "ChargeAmount",
               "SecondsOfUse", "FrequencyOfUse", "FrequencyOfSMS",
               "DistinctCalledNumbers", "AgeGroup", "TariffPlan")
  stopifnot(all(columns %in% names(d)), all(d$Complaints %in% 0:1),
            all(d$AgeGroup %in% 1:5), all(d$TariffPlan %in% 1:2))
  x <- d[, columns, drop = FALSE]
  x$Complaints <- factor(x$Complaints, levels = 0:1)
  x$AgeGroup <- factor(x$AgeGroup, levels = 1:5)
  x$TariffPlan <- factor(x$TariffPlan, levels = 1:2)
  stopifnot(!anyNA(x), all(vapply(x, function(z) {
    is.factor(z) || all(is.finite(z))
  }, logical(1))))
  x
}

predict_rf <- function(fit, newdata) {
  x <- make_rf_design(newdata)
  stopifnot(identical(names(x), fit$columns))
  votes <- predict(fit$model, newdata = x, type = "prob")
  stopifnot(is.matrix(votes), "1" %in% colnames(votes), nrow(votes) == nrow(x),
            all(abs(rowSums(votes) - 1) < 1e-8))
  count <- votes[, "1"] * fit$ntree
  stopifnot(all(abs(count - round(count)) < 1e-8))
  p <- as.numeric((round(count) + 0.5) / (fit$ntree + 1))
  stopifnot(all(is.finite(p)), all(p > 0 & p < 1))
  p
}

predict_dnn <- function(model, prep, newdata) {
  x <- apply_preprocessor(newdata, prep)
  as.numeric(predict(model, x, verbose = 0L))
}

predict_all <- function(newdata) {
  stopifnot(!"Churn" %in% names(newdata))
  predictions <- data.frame(
    Baseline = rep(p0, nrow(newdata)),
    MLE = predict_mle(glm_fit$mle, newdata),
    Ridge = predict_ridge(glm_fit$ridge, newdata, glm_fit$ridge_specification$Lambda),
    SVM = predict_calibrated_svm(svm_fit$svm, newdata),
    RF = predict_rf(rf_fit$rf, newdata),
    DNN = predict_dnn(dnn_model, dnn_meta$prep, newdata))
  stopifnot(identical(names(predictions), model_names), nrow(predictions) == nrow(newdata),
            all(is.finite(as.matrix(predictions))),
            all(as.matrix(predictions) >= 0 & as.matrix(predictions) <= 1))
  predictions
}

# Smoke test saved models using development predictors only. These are not OOF
# predictions and are not used to estimate performance or tune anything.
check <- predict_all(dev[1:20, setdiff(names(dev), "Churn"), drop = FALSE])
stopifnot(nrow(check) == 20L)
cat("All five saved model prediction interfaces passed.\n")

if (!evaluate_test) {
  if (!file.exists(lock_path)) write.csv(lock, lock_path, row.names = FALSE)
  cat("\nPreflight complete. Frozen-input manifest:", lock_path, "\n")
  cat("Protected test evaluation performed: No\n")
  cat("Review and commit the protocol, script and manifest before opting in.\n")
} else {
  # 11.4 Predict on the fixed test partition, without passing outcomes to models
  test <- raw_data[test_index, !names(raw_data) %in% c("Age", "Status", "Customer Value")]
  names(test) <- names(dev)
  x_test <- test[, setdiff(names(test), "Churn"), drop = FALSE]
  stopifnot(!anyNA(x_test))
  test_predictions <- predict_all(x_test)
  y <- test$Churn
  group <- holdout$group_id[test_index]
  stopifnot(all(y %in% 0:1), length(y) == 627L, sum(y) == 100L,
            length(group) == length(y))
  test_oof <- cbind(data.frame(RowID = test_index, GroupID = group, Churn = y), test_predictions)
  test_scores <- score_models(y, test_predictions, p0)
  stopifnot(identical(test_scores$Model, model_names))
  
  cat("\nProtected test observations:", length(y), "| groups:", length(unique(group)), "\n")
  cat("Test prevalence:", mean(y), "| development baseline:", p0, "\n")
  cat("\nProtected test performance (development-selected DNN remains fixed):\n")
  print(test_scores, digits = 6, row.names = FALSE)
  comparison <- merge(dev_scores, test_scores, by = "Model", sort = FALSE,
                      suffixes = c("_CV", "_Test"))
  comparison <- comparison[match(model_names, comparison$Model), ]
  comparison$DeltaLogLoss_TestMinusCV <- comparison$LogLoss_Test - comparison$LogLoss_CV
  comparison$DeltaAUC_TestMinusCV <- comparison$ROC_AUC_Test - comparison$ROC_AUC_CV
  
  # 11.5 Paired grouped bootstrap conditional on the frozen fitted models
  # Resample whole test profile groups with replacement; retain all rows in
  # each selected group, including repeat draws. Metrics are row weighted.
  # This empirical cluster bootstrap does not reproduce the original stratified
  # holdout design or the full model-training process.
  groups <- unname(split(seq_along(y), group))
  G <- length(groups)
  stopifnot(G > 1L, sum(lengths(groups)) == length(y))
  metric_values <- function(y, p) {
    c(LogLoss = log_loss(y, p), Brier = brier_score(y, p),
      ROC_AUC = roc_auc(y, p), AveragePrecision = average_precision(y, p))
  }
  pm <- as.matrix(test_predictions)
  boot <- array(NA_real_, dim = c(B, length(model_names), length(metrics)),
                dimnames = list(NULL, model_names, metrics))
  set.seed(bootstrap_seed)
  accepted <- 0L
  attempts <- 0L
  while (accepted < B && attempts < 10L * B) {
    attempts <- attempts + 1L
    idx <- unlist(groups[sample.int(G, G, replace = TRUE)], use.names = FALSE)
    yy <- y[idx]
    if (length(unique(yy)) != 2L) next
    accepted <- accepted + 1L
    for (m in model_names) boot[accepted, m, ] <- metric_values(yy, pm[idx, m])
  }
  stopifnot(accepted == B, all(is.finite(boot)))
  ci <- function(x) as.numeric(quantile(x, c(0.025, 0.975), names = FALSE, type = 7))
  point <- as.matrix(test_scores[, metrics])
  rownames(point) <- test_scores$Model
  interval_rows <- list()
  for (m in model_names) for (k in metrics) {
    q <- ci(boot[, m, k])
    interval_rows[[length(interval_rows) + 1L]] <- data.frame(
      Model = m, Metric = k, Estimate = point[m, k], Lower95 = q[1], Upper95 = q[2])
  }
  intervals <- do.call(rbind, interval_rows)
  
  # DNN minus each classical comparator. Only DNN vs RF log-loss is primary.
  # Negative loss differences and positive discrimination differences favour DNN.
  comparators <- c(primary_comparator, "SVM", "Ridge", "MLE")
  contrast_rows <- list()
  boot_export <- data.frame(Replicate = seq_len(B))
  for (m in model_names) for (k in metrics) {
    boot_export[[paste(m, k, sep = "_")]] <- boot[, m, k]
  }
  for (m in comparators) for (k in metrics) {
    delta <- boot[, primary_model, k] - boot[, m, k]
    q <- ci(delta)
    contrast_rows[[length(contrast_rows) + 1L]] <- data.frame(
      Model = primary_model, Comparator = m, Metric = k,
      Primary = m == primary_comparator && k == "LogLoss",
      Difference = point[primary_model, k] - point[m, k], Lower95 = q[1], Upper95 = q[2])
  }
  contrasts <- do.call(rbind, contrast_rows)
  cat("\nSuccessful paired group bootstrap replicates:", accepted, "of", attempts, "draws\n")
  cat("\nTest performance intervals (conditional on fitted models):\n")
  print(intervals, digits = 6, row.names = FALSE)
  cat("\nPaired differences (DNN minus comparator; secondary intervals unadjusted):\n")
  print(contrasts, digits = 6, row.names = FALSE)
  
  # 11.6 Classification and descriptive calibration at fixed definitions
  confusion <- do.call(rbind, lapply(model_names, function(m) {
    p <- pm[, m]
    pred <- as.integer(p >= threshold)
    data.frame(Model = m, TN = sum(y == 0 & pred == 0), FP = sum(y == 0 & pred == 1),
               FN = sum(y == 1 & pred == 0), TP = sum(y == 1 & pred == 1))
  }))
  stopifnot(all(rowSums(confusion[, c("TN", "FP", "FN", "TP")]) == length(y)))
  extreme <- do.call(rbind, lapply(model_names, function(m) {
    p <- pm[, m]
    data.frame(Model = m, MinProbability = min(p), MaxProbability = max(p),
               ExactZero = sum(p == 0), ExactOne = sum(p == 1),
               WrongExactZero = sum(p == 0 & y == 1), WrongExactOne = sum(p == 1 & y == 0))
  }))
  # Five equal-width bins were fixed before evaluation because the test sample
  # is smaller than development. Empty bins remain in the numerical output.
  calibration <- function(y, predictions, partition) {
    do.call(rbind, lapply(names(predictions), function(m) {
      p <- predictions[[m]]
      bin <- cut(p, breaks = seq(0, 1, by = 0.2), include.lowest = TRUE)
      do.call(rbind, lapply(levels(bin), function(b) {
        idx <- which(bin == b)
        data.frame(Partition = partition, Model = m, Bin = b, N = length(idx),
                   MeanProbability = if (length(idx)) mean(p[idx]) else NA_real_,
                   ObservedRate = if (length(idx)) mean(y[idx]) else NA_real_)
      }))
    }))
  }
  bins <- rbind(calibration(dev$Churn, dev_predictions, "Development OOF"),
                calibration(y, test_predictions, "Protected test"))
  calibration_summary <- do.call(rbind, lapply(model_names, function(m) {
    data.frame(Model = m, MeanProbability = mean(pm[, m]), ObservedPrevalence = mean(y),
               MeanMinusObserved = mean(pm[, m]) - mean(y))
  }))
  cat("\nTest confusion matrices at threshold 0.5:\n")
  print(confusion, row.names = FALSE)
  cat("\nExtreme probability diagnostics:\n")
  print(extreme, row.names = FALSE)
  cat("\nTest mean probability and observed prevalence:\n")
  print(calibration_summary, digits = 6, row.names = FALSE)
  cat("\nTest reliability bins:\n")
  print(bins[bins$Partition == "Protected test", ], digits = 6, row.names = FALSE)
  
  # 11.7 Figures (no model or threshold selection based on these outputs)
  # Build ROC and PR coordinates at common tied-score thresholds, consistent
  # with the rank AUC and average precision functions in Section 5.
  curve_points <- function(y, p) {
    ord <- order(p, decreasing = TRUE)
    ends <- cumsum(rle(p[ord])$lengths)
    tp <- cumsum(y[ord])[ends]
    fp <- ends - tp
    data.frame(FPR = c(0, fp / sum(y == 0)), TPR = c(0, tp / sum(y == 1)),
               Precision = c(1, tp / ends))
  }
  curves <- lapply(test_predictions, function(p) curve_points(y, p))
  png("figures/20_test_roc.png", width = 1600, height = 1600, res = 200)
  par(mar = c(5, 5, 3, 2))
  plot(c(0, 1), c(0, 1), type = "n", asp = 1, xlab = "False positive rate",
       ylab = "True positive rate", main = "Protected test ROC curves")
  abline(0, 1, col = "grey65", lty = 2)
  for (j in 2:length(model_names)) lines(curves[[j]]$FPR, curves[[j]]$TPR, col = colours[j], lwd = 2)
  legend("bottomright", legend = paste0(model_labels[-1], " (AUC = ",
                                        sprintf("%.4f", point[model_names[-1], "ROC_AUC"]), ")"),
         col = colours[-1], lwd = 2, bty = "n", cex = 0.85)
  dev.off()
  
  png("figures/21_test_precision_recall.png", width = 1600, height = 1600, res = 200)
  par(mar = c(5, 5, 3, 2))
  plot(c(0, 1), c(0, 1), type = "n", xlab = "Recall (sensitivity)", ylab = "Precision",
       main = "Protected test precision-recall curves")
  abline(h = mean(y), col = "grey65", lty = 2)
  # Type S changes precision before extending recall, matching the AP sum.
  for (j in 2:length(model_names)) lines(curves[[j]]$TPR, curves[[j]]$Precision,
                                         type = "S", col = colours[j], lwd = 2)
  legend("bottomleft", legend = c(paste0(model_labels[-1], " (AP = ",
                                         sprintf("%.4f", point[model_names[-1], "AveragePrecision"]), ")"),
                                  "Observed prevalence"), col = c(colours[-1], "grey65"),
         lty = c(rep(1, 5), 2), lwd = 2, bty = "n", cex = 0.8)
  dev.off()
  
  png("figures/22_rf_dnn_reliability.png", width = 2000, height = 1150, res = 200)
  par(mfrow = c(1, 2), mar = c(5, 5, 3, 1))
  for (part in c("Development OOF", "Protected test")) {
    z <- bins[bins$Partition == part & bins$Model %in% c("RF", "DNN") & bins$N > 0, ]
    plot(c(0, 1), c(0, 1), type = "n", asp = 1, xlab = "Mean predicted probability",
         ylab = "Observed churn proportion", main = part)
    abline(0, 1, lty = 2, col = "grey65")
    for (m in c("RF", "DNN")) {
      q <- z[z$Model == m, ]
      col <- colours[match(m, model_names)]
      lines(q$MeanProbability, q$ObservedRate, col = col, lwd = 2)
      points(q$MeanProbability, q$ObservedRate, pch = 19, col = col,
             cex = 0.7 + 1.5 * sqrt(q$N / max(z$N)))
    }
    legend("topleft", legend = c("Random forest", "DNN", "Perfect calibration"),
           col = c(colours[5:6], "grey65"), lty = c(1, 1, 2), pch = c(19, 19, NA), bty = "n", cex = 0.85)
  }
  dev.off()
  
  png("figures/23_test_logloss_differences.png", width = 1800, height = 1100, res = 200)
  par(mar = c(5, 10, 3, 2))
  z <- contrasts[contrasts$Metric == "LogLoss", ]
  ypos <- rev(seq_len(nrow(z)))
  plot(z$Difference, ypos, xlim = range(c(0, z$Lower95, z$Upper95)),
       ylim = c(0.5, nrow(z) + 0.5), yaxt = "n", pch = 19,
       col = ifelse(z$Primary, "purple4", "steelblue"),
       xlab = "Test log-loss difference (DNN minus comparator)", ylab = "",
       main = "Paired grouped bootstrap: 95% percentile intervals")
  abline(v = 0, lty = 2, col = "grey50")
  segments(z$Lower95, ypos, z$Upper95, ypos, lwd = 2, col = ifelse(z$Primary, "purple4", "steelblue"))
  points(z$Difference, ypos, pch = 19, col = ifelse(z$Primary, "purple4", "steelblue"))
  axis(2, at = ypos, labels = c("RF (primary)", "SVM", "Ridge GLM", "Ordinary GLM"), las = 1)
  dev.off()
  
  # 11.8 Store numerical results and the evaluation audit record
  write.csv(test_oof, "results/test_predictions.csv", row.names = FALSE)
  write.csv(test_scores, "results/test_model_comparison.csv", row.names = FALSE)
  write.csv(comparison, "results/development_test_comparison.csv", row.names = FALSE)
  write.csv(intervals, "results/test_bootstrap_intervals.csv", row.names = FALSE)
  write.csv(contrasts, "results/test_paired_differences.csv", row.names = FALSE)
  write.csv(boot_export, "results/test_bootstrap_replicates.csv", row.names = FALSE)
  write.csv(confusion, "results/test_confusion_matrices.csv", row.names = FALSE)
  write.csv(extreme, "results/test_probability_diagnostics.csv", row.names = FALSE)
  write.csv(bins, "results/final_calibration_bins.csv", row.names = FALSE)
  write.csv(calibration_summary, "results/test_calibration_summary.csv", row.names = FALSE)
  audit <- data.frame(DevelopmentCommit = "de6c8b48518c870a88b1be7269c0755a5170a160",
                      SelectedModel = primary_model, PrimaryComparator = primary_comparator,
                      PrimaryMetric = "LogLoss", Threshold = threshold, N = length(y),
                      Groups = G, Churn = sum(y), BootstrapSeed = bootstrap_seed,
                      Replicates = accepted, Attempts = attempts)
  write.csv(audit, "results/test_evaluation_audit.csv", row.names = FALSE)
  stopifnot(identical(unname(tools::md5sum(frozen_files)), lock$MD5))
  cat("\nPrimary comparison (DNN minus RF test log-loss):\n")
  print(contrasts[contrasts$Primary, ], digits = 6, row.names = FALSE)
  cat("\nFrozen input checksums unchanged. No model retraining or recalibration performed.\n")
  cat("Protected test evaluation completed. Development selection remains DNN.\n")
}
