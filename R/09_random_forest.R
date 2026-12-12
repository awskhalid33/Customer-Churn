# MAST6100 Individual Project
# Predicting Customer Churn
# Section 9: Random forest
# R version 4.5.2
# randomForest version 4.7-1.2

source("R/05_model_functions.R")
stopifnot(requireNamespace("randomForest", quietly = TRUE),
          requireNamespace("pROC", quietly = TRUE))

project <- load_development()
dev <- project$data
folds <- project$folds

dir.create("results", showWarnings = FALSE)
dir.create("models", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

analysis_start <- Sys.time()

# 9.1 Candidate specifications

# Fix the search before examining random forest validation performance.
# With ten predictors, mtry = 3 is the conventional classification default.
# mtry = 10 corresponds to bagging without random feature subsampling.
# Larger nodesize values restrict tree growth. Keep the tree count fixed.
rf_grid <- expand.grid(Mtry = c(2L, 3L, 5L, 10L),
                       NodeSize = c(1L, 5L, 15L))
rf_grid$NTrees <- 500L
print(rf_grid)

# 9.2 Design and fitting functions

# A tree considers the ordering of numerical values rather than their scale.
# Keep the original ten predictors, with fixed factor levels from the data dictionary.
# ChargeAmount is treated as ordinal numerical information. No estimated
# transformation or scaling parameters are required.
make_rf_design <- function(d) {
  columns <- c("CallFailure", "Complaints", "SubscriptionLength",
               "ChargeAmount", "SecondsOfUse", "FrequencyOfUse",
               "FrequencyOfSMS", "DistinctCalledNumbers", "AgeGroup", "TariffPlan")
  stopifnot(all(columns %in% names(d)),
            all(d$Complaints %in% 0:1),
            all(d$AgeGroup %in% 1:5),
            all(d$TariffPlan %in% 1:2))
  x <- d[, columns, drop = FALSE]
  x$Complaints <- factor(x$Complaints, levels = 0:1)
  x$AgeGroup <- factor(x$AgeGroup, levels = 1:5)
  x$TariffPlan <- factor(x$TariffPlan, levels = 1:2)
  stopifnot(!anyNA(x), all(vapply(x, function(z) {
    is.factor(z) || all(is.finite(z))
  }, logical(1))))
  x
}

# Trees use bootstrap samples and Gini impurity reduction. Class weights and
# balanced resampling are avoided because the target is a churn probability
# under the observed class distribution.
# OOB estimates are not used for tuning: row-level bootstrapping may leave
# identical profiles both in-bag and out-of-bag. Grouped CV protects evaluation.
fit_rf <- function(train, mtry, nodesize, ntree = 500L, seed = 9100L) {
  x <- make_rf_design(train)
  y <- factor(train$Churn, levels = 0:1)
  stopifnot(all(table(y) > 0), mtry >= 1, mtry <= ncol(x),
            nodesize >= 1, ntree >= 1)
  set.seed(seed)
  model <- randomForest::randomForest(x = x, y = y,
                                      ntree = ntree, mtry = mtry,
                                      nodesize = nodesize, replace = TRUE,
                                      sampsize = nrow(x), importance = FALSE,
                                      keep.forest = TRUE, norm.votes = TRUE)
  stopifnot(model$type == "classification", model$ntree == ntree,
            model$mtry == mtry, !is.null(model$forest))
  list(model = model, columns = names(x), mtry = mtry,
       nodesize = nodesize, ntree = ntree)
}

# Predict the fraction of trees voting for class 1, then add a fixed half-count
# to each class. This keeps probabilities strictly between zero and one.
# Vote smoothing is not a fitted calibration procedure.
predict_rf <- function(fit, newdata) {
  x <- make_rf_design(newdata)
  stopifnot(identical(names(x), fit$columns))
  votes <- predict(fit$model, newdata = x, type = "prob")
  stopifnot(is.matrix(votes), "1" %in% colnames(votes),
            nrow(votes) == nrow(x),
            all(abs(rowSums(votes) - 1) < 1e-8))
  count <- votes[, "1"] * fit$ntree
  stopifnot(all(abs(count - round(count)) < 1e-8))
  p <- as.numeric((round(count) + 0.5) / (fit$ntree + 1))
  stopifnot(all(is.finite(p)), all(p > 0 & p < 1))
  p
}

# 9.3 Inner grouped cross-validation

# Use the same seed for competing configurations within an inner fold.
# Select by pooled validation log-loss rather than OOB error or accuracy.
tune_rf <- function(d, group, fold_assignment, seed = 9200L) {
  stopifnot(length(group) == nrow(d), length(fold_assignment) == nrow(d),
            !anyNA(fold_assignment), identical(sort(unique(fold_assignment)), 1:5))
  results <- rf_grid
  results$LogLoss <- NA_real_
  results$Brier <- NA_real_
  results$ROC_AUC <- NA_real_
  
  for (g in seq_len(nrow(results))) {
    spec <- results[g, ]
    p <- rep(NA_real_, nrow(d))
    
    for (j in sort(unique(fold_assignment))) {
      a <- which(fold_assignment != j)
      b <- which(fold_assignment == j)
      stopifnot(length(intersect(group[a], group[b])) == 0,
                length(unique(d$Churn[a])) == 2,
                length(unique(d$Churn[b])) == 2)
      fit <- fit_rf(d[a, ], spec$Mtry, spec$NodeSize, spec$NTrees, seed + j)
      p[b] <- predict_rf(fit, d[b, ])
    }
    
    stopifnot(!anyNA(p))
    results$LogLoss[g] <- log_loss(d$Churn, p)
    results$Brier[g] <- brier_score(d$Churn, p)
    results$ROC_AUC[g] <- roc_auc(d$Churn, p)
    cat(sprintf("Candidate %02d/%02d | mtry = %d | nodesize = %d | Log-loss = %.5f\n",
                g, nrow(results), spec$Mtry, spec$NodeSize, results$LogLoss[g]))
  }
  
  # Exact ties favour larger terminal-node size, then fewer split candidates.
  results <- results[order(results$LogLoss, -results$NodeSize, results$Mtry), ]
  rownames(results) <- NULL
  list(best = results[1, ], results = results)
}

# 9.4 Validation permutation importance

# Permute a single predictor across distinct validation profiles and assign its
# permuted value to every observation of the recipient group. This preserves
# within-group predictor equality, including groups with conflicting outcomes.
# Group sizes may differ, so row-weighted marginal frequencies need not be
# preserved exactly. Evaluate the change in row-weighted held-out log-loss.
# Correlated predictors can substitute for one another; permutation can also
# create unrealistic combinations. Importance is descriptive, not causal or
# an inferential test. It is not used to select predictors or tune the forest.
# Importance is calculated using each outer-fold forest on its held-out partition,
# not the final full-development forest. Permutation measures predictive reliance
# through log-loss. Impurity-based importance can favour predictors with more
# candidate splits and measures training impurity reduction rather than held-out loss.
rf_permutation <- function(fit, valid, group, original_p, fold,
                           repeats = 10L, seed = 9700L) {
  x <- make_rf_design(valid)
  ids <- unique(group)
  first <- match(ids, group)
  recipient <- match(group, ids)
  base_loss <- log_loss(valid$Churn, original_p)
  out <- vector("list", ncol(x) * repeats)
  k <- 0L
  
  for (v in seq_along(x)) {
    values <- valid[[names(x)[v]]][first]
    stopifnot(all(valid[[names(x)[v]]] == values[recipient]))
    for (r in seq_len(repeats)) {
      set.seed(seed + 100L * v + r)
      donor <- sample.int(length(ids))
      shuffled <- valid
      shuffled[[names(x)[v]]] <- values[donor[recipient]]
      pp <- predict_rf(fit, shuffled)
      k <- k + 1L
      out[[k]] <- data.frame(Fold = fold, Variable = names(x)[v],
                             Repeat = r, N = nrow(valid),
                             OriginalLogLoss = base_loss,
                             PermutedLogLoss = log_loss(valid$Churn, pp),
                             DeltaLogLoss = log_loss(valid$Churn, pp) - base_loss)
    }
  }
  do.call(rbind, out)
}

# 9.5 Outer cross-validation

oof <- data.frame(RowID = folds$row_id, GroupID = folds$group_id,
                  Fold = folds$outer_fold, Churn = dev$Churn,
                  Baseline = NA_real_, RF = NA_real_)
selected <- list()
tuning_history <- list()
outer_scores <- list()
diagnostics <- list()
permutation_results <- list()

for (o in sort(unique(folds$outer_fold))) {
  cat("\nOuter fold", o, "\n")
  a <- which(folds$outer_fold != o)
  b <- which(folds$outer_fold == o)
  train <- dev[a, ]
  valid <- dev[b, ]
  group_train <- folds$group_id[a]
  group_valid <- folds$group_id[b]
  inner <- folds[[paste0("inner_for_outer_", o)]]
  stopifnot(length(intersect(group_train, group_valid)) == 0,
            all(is.na(inner[b])), !anyNA(inner[a]))
  
  tuning <- tune_rf(train, group_train, inner[a], seed = 9200L + 100L * o)
  best <- tuning$best
  selected[[o]] <- cbind(Fold = o, best)
  tuning_history[[o]] <- cbind(Fold = o, tuning$results)
  cat("\nSelected random forest configuration:\n")
  print(selected[[o]], row.names = FALSE)
  
  fit <- fit_rf(train, best$Mtry, best$NodeSize, best$NTrees, seed = 9800L + o)
  p <- predict_rf(fit, valid)
  p0 <- mean(train$Churn)
  oof$Baseline[b] <- p0
  oof$RF[b] <- p
  scores <- score_probabilities(valid$Churn, p, p0)
  outer_scores[[o]] <- data.frame(Fold = o, Model = "RF", as.list(scores))
  sizes <- randomForest::treesize(fit$model, terminal = TRUE)
  diagnostics[[o]] <- data.frame(Fold = o, TrainingSize = nrow(train),
                                 MeanTerminalNodes = mean(sizes),
                                 MinProbability = min(p), MaxProbability = max(p),
                                 ZeroChurnVotes = sum(p == 0.5 / (best$NTrees + 1)),
                                 AllChurnVotes = sum(p == (best$NTrees + 0.5) / (best$NTrees + 1)))
  cat("\nOuter validation results:\n")
  print(round(scores, 5))
  print(diagnostics[[o]], row.names = FALSE)
  
  permutation_results[[o]] <- rf_permutation(fit, valid, group_valid, p, o,
                                             seed = 10000L + 2000L * o)
}

stopifnot(nrow(oof) == 2523, !anyNA(oof), !anyDuplicated(oof$RowID))
selected <- do.call(rbind, selected)
tuning_history <- do.call(rbind, tuning_history)
outer_scores <- do.call(rbind, outer_scores)
diagnostics <- do.call(rbind, diagnostics)
permutation_results <- do.call(rbind, permutation_results)

cat("\nSelected random forest specifications across outer folds:\n")
print(selected, row.names = FALSE)

# All five inner searches select nodesize = 1. Four select mtry = 5,
# while fold 2 selects mtry = 3. Deep trees perform best within the fixed grid.
cat("\nForest diagnostics:\n")
print(diagnostics, row.names = FALSE)

# Mean terminal-node counts range from 98.2 to 110.546 across outer fits.
# There are 668 zero-churn vote counts and 7 unanimous churn vote counts.
# Fixed half-count smoothing bounds these probabilities away from 0 and 1.

# 9.6 Pooled comparison using aligned out-of-fold predictions

rf_comparison <- data.frame(Model = "RF", as.list(score_probabilities(
  oof$Churn, oof$RF, oof$Baseline)))

glm_oof <- read.csv("results/glm_oof_predictions.csv")
svm_oof <- read.csv("results/svm_oof_predictions.csv")
for (previous in list(glm_oof, svm_oof)) {
  for (column in c("RowID", "GroupID", "Fold", "Churn")) {
    stopifnot(identical(previous[[column]], oof[[column]]))
  }
  stopifnot(isTRUE(all.equal(previous$Baseline, oof$Baseline)))
}
comparison <- rbind(read.csv("results/glm_svm_comparison.csv"), rf_comparison)
cat("\nPooled random forest performance:\n")
print(rf_comparison, digits = 6, row.names = FALSE)
cat("\nComparison with logistic regression and SVM:\n")
print(comparison, digits = 6, row.names = FALSE)

# RF achieves pooled log-loss 0.127151 and Brier score 0.0370417,
# approximately 8.85% and 7.23% lower than the expanded SVM respectively.
# Brier skill is 71.954%, ROC-AUC is 0.983702 and AP is 0.913920.
# RF has lower log-loss in four of five outer folds; fold 5 favours SVM.
# Differences in log-loss, Brier score and discrimination are descriptive.
# No statistical significance or population-level superiority is established.
# SVM uses fitted sigmoid calibration; RF uses smoothed tree-vote proportions.
# Both are scored on the same held-out observations using the same metrics.
# Differences reflect the complete predictive pipelines, including probability
# estimation, rather than classifier structure alone.

cat("\nRandom forest confusion matrix at threshold 0.5:\n")
print(table(Observed = factor(oof$Churn, levels = 0:1),
            Predicted = factor(as.integer(oof$RF >= 0.5), levels = 0:1)))

# At threshold 0.5, RF identifies 320 of 395 churners and generates 53 false positives.
# Relative to SVM, 11 more churners are identified and 6 fewer false positives occur.
# Sensitivity is 81.01%, specificity 97.51% and balanced accuracy 89.26%.

# Fixed probability bins give a preliminary reliability diagnostic.
# Small bin counts are retained rather than hidden; no calibration is fitted.
probability_bins <- cut(oof$RF, breaks = seq(0, 1, by = 0.1),
                        include.lowest = TRUE, right = TRUE)
calibration <- do.call(rbind, lapply(levels(probability_bins), function(bin) {
  index <- which(probability_bins == bin)
  data.frame(Bin = bin, N = length(index),
             MeanProbability = if (length(index)) mean(oof$RF[index]) else NA_real_,
             ObservedRate = if (length(index)) mean(oof$Churn[index]) else NA_real_)
}))
cat("\nRandom forest out-of-fold reliability bins:\n")
print(calibration, digits = 5, row.names = FALSE)
cat("Mean predicted probability:", mean(oof$RF),
    "| Observed prevalence:", mean(oof$Churn), "\n")

# Mean predicted risk (0.15943) is close to prevalence (0.15656), but
# agreement in the mean does not establish calibration. The two lowest bins
# overpredict churn and several mid-range bins underpredict it. In the
# (0.4, 0.5] bin, mean risk is 0.46385 against observed rate 0.68889 (n = 45).
# Bin estimates are descriptive and can be noisy; smoothing is not calibration.

# Weight each fold by its validation sample size. Repetitions within the same
# fold are not independent; the reported variation is descriptive only.
importance_fold <- aggregate(DeltaLogLoss ~ Fold + Variable + N,
                             data = permutation_results, FUN = mean)
importance_summary <- do.call(rbind, lapply(unique(importance_fold$Variable), function(v) {
  z <- importance_fold[importance_fold$Variable == v, ]
  data.frame(Variable = v, MeanDeltaLogLoss = weighted.mean(z$DeltaLogLoss, z$N),
             MinFoldDelta = min(z$DeltaLogLoss), MaxFoldDelta = max(z$DeltaLogLoss))
}))
importance_summary <- importance_summary[order(-importance_summary$MeanDeltaLogLoss), ]
rownames(importance_summary) <- NULL
cat("\nGrouped validation permutation importance:\n")
print(importance_summary, digits = 6, row.names = FALSE)

# Complaints has the largest mean permutation loss increase (0.13197),
# followed by SecondsOfUse (0.12011) and FrequencyOfUse (0.11663).
# These findings are consistent with the importance of complaints and usage
# in the EDA. Correlated usage variables complicate individual attribution.
# TariffPlan has near-zero mean importance (0.00028), not proof of no effect.
# No predictors are removed on the basis of this descriptive analysis.

write.csv(oof, "results/rf_oof_predictions.csv", row.names = FALSE)
write.csv(selected, "results/rf_selected_parameters.csv", row.names = FALSE)
write.csv(tuning_history, "results/rf_tuning_history.csv", row.names = FALSE)
write.csv(outer_scores, "results/rf_outer_scores.csv", row.names = FALSE)
write.csv(diagnostics, "results/rf_diagnostics.csv", row.names = FALSE)
write.csv(rf_comparison, "results/rf_cv_comparison.csv", row.names = FALSE)
write.csv(comparison, "results/glm_svm_rf_comparison.csv", row.names = FALSE)
write.csv(calibration, "results/rf_calibration_bins.csv", row.names = FALSE)
write.csv(permutation_results, "results/rf_permutation_repeats.csv", row.names = FALSE)
write.csv(importance_fold, "results/rf_permutation_by_fold.csv", row.names = FALSE)
write.csv(importance_summary, "results/rf_permutation_importance.csv", row.names = FALSE)

# 9.7 Final development-data fitting

# Select a specification on all development data using the saved outer folds.
# This tuning score is not an independent estimate of predictive performance.
cat("\nFull-development random forest tuning:\n")
final_tuning <- tune_rf(dev, folds$group_id, folds$outer_fold, seed = 21000L)
final_best <- final_tuning$best
cat("\nSelected full-development random forest specification:\n")
print(final_best, row.names = FALSE)
print(final_tuning$results, row.names = FALSE)

# Full-development tuning selects mtry = 10, nodesize = 1 and 500 trees.
# With all ten predictors available at each split, the fitted model is bagging
# within the RF framework. Both settings are at their feasible boundaries.
# Outer folds select mtry = 5 or 3 rather than 10.
# Nested CV log-loss of 0.127151 estimates the tuning and fitting procedure
# at the outer training sizes, not the performance of the particular final forest.
# Full-development tuning log-loss of 0.1258017 is not independent.
# Evaluation of the final fitted model requires the protected test partition.

final_rf <- fit_rf(dev, final_best$Mtry, final_best$NodeSize,
                   final_best$NTrees, seed = 22000L)
cat("\nFinal forest structure (terminal nodes per tree):\n")
print(summary(randomForest::treesize(final_rf$model, terminal = TRUE)))

# Final trees have a median of 110 terminal nodes (mean 109.7; range 90 to 136).

write.csv(final_tuning$results, "results/rf_final_tuning.csv", row.names = FALSE)
saveRDS(list(rf = final_rf, specification = final_best,
             baseline_probability = mean(dev$Churn)), "models/rf_model.rds")

# Confirm that the saved forest can reproduce predictions after deserialisation.
check <- readRDS("models/rf_model.rds")
check_rows <- seq_len(min(20L, nrow(dev)))
stopifnot(isTRUE(all.equal(predict_rf(check$rf, dev[check_rows, ]),
                           predict_rf(final_rf, dev[check_rows, ]))))

# 9.8 Figures

png("figures/12_rf_tuning.png", width = 1800, height = 1400, res = 200)
par(mar = c(5, 5, 3, 2))
node_values <- sort(unique(rf_grid$NodeSize))
plot_colours <- c("steelblue", "darkorange3", "darkgreen")
plot(range(rf_grid$Mtry), range(final_tuning$results$LogLoss), type = "n",
     xaxt = "n", xlab = "Predictors considered per split (mtry)",
     ylab = "Grouped CV log-loss", main = "Random forest: full-development tuning")
axis(1, at = sort(unique(rf_grid$Mtry)))
for (j in seq_along(node_values)) {
  z <- final_tuning$results[final_tuning$results$NodeSize == node_values[j], ]
  z <- z[order(z$Mtry), ]
  lines(z$Mtry, z$LogLoss, type = "b", pch = 16, lwd = 2, col = plot_colours[j])
}
points(final_best$Mtry, final_best$LogLoss, pch = 8, cex = 1.7, lwd = 2)
legend("topright", legend = c(paste("nodesize =", node_values), "Selected"),
       col = c(plot_colours, "black"), pch = c(rep(16, length(node_values)), 8),
       lty = c(rep(1, length(node_values)), NA), lwd = 2, bty = "n")
dev.off()

png("figures/13_rf_permutation_importance.png", width = 2000, height = 1400, res = 200)
par(mar = c(5, 11, 3, 2))
z <- importance_summary[nrow(importance_summary):1, ]
y <- seq_len(nrow(z))
plot(z$MeanDeltaLogLoss, y, xlim = range(c(0, z$MeanDeltaLogLoss)),
     ylim = c(0.5, nrow(z) + 0.5), yaxt = "n", pch = 19, col = "steelblue",
     xlab = "Mean increase in held-out log-loss", ylab = "",
     main = "Random forest: grouped permutation importance")
axis(2, at = y, labels = z$Variable, las = 1, cex.axis = 0.85)
segments(0, y, z$MeanDeltaLogLoss, y, col = "steelblue", lwd = 2)
abline(v = 0, lty = 2, col = "grey40")
dev.off()

png("figures/14_glm_svm_rf_roc.png", width = 1600, height = 1600, res = 200)
roc_predictions <- list("Ordinary GLM" = glm_oof$MLE, "Ridge GLM" = glm_oof$Ridge,
                        SVM = svm_oof$SVM, "Random forest" = oof$RF)
roc_colours <- c("grey40", "steelblue", "darkorange3", "darkgreen")
roc_objects <- lapply(roc_predictions, function(p) {
  pROC::roc(oof$Churn, p, levels = c(0, 1), direction = "<", quiet = TRUE)
})
plot(roc_objects[[1]], legacy.axes = TRUE, col = roc_colours[1], lwd = 2,
     main = "Development out-of-fold ROC curves",
     xlab = "False positive rate", ylab = "True positive rate")
for (j in 2:length(roc_objects)) lines(roc_objects[[j]], col = roc_colours[j], lwd = 2)
auc_values <- vapply(roc_objects, function(r) as.numeric(pROC::auc(r)), numeric(1))
legend("bottomright", legend = paste0(names(roc_predictions), " (AUC = ",
                                      sprintf("%.4f", auc_values), ")"),
       col = roc_colours, lwd = 2, bty = "n")
dev.off()

png("figures/15_rf_calibration.png", width = 1600, height = 1600, res = 200)
par(mar = c(5, 5, 3, 2))
z <- calibration[calibration$N > 0, ]
plot(z$MeanProbability, z$ObservedRate, xlim = c(0, 1), ylim = c(0, 1),
     asp = 1, pch = 19, col = "steelblue",
     cex = 0.7 + 1.8 * sqrt(z$N / max(z$N)),
     xlab = "Mean predicted churn probability", ylab = "Observed churn proportion",
     main = "Random forest: out-of-fold reliability")
abline(0, 1, lty = 2, col = "grey40")
lines(z$MeanProbability, z$ObservedRate, col = "steelblue", lwd = 1.5)
legend("topleft", legend = c("Probability bins (size reflects count)", "Perfect calibration"),
       col = c("steelblue", "grey40"), pch = c(19, NA), lty = c(1, 2), bty = "n", cex = 0.8)
dev.off()

cat("\nRandom forest analysis completed.\n")
cat("Development observations:", nrow(dev), "\n")
cat("Final test evaluation performed: No\n")
cat("Elapsed time in minutes:", round(as.numeric(difftime(Sys.time(), analysis_start,
                                                          units = "mins")), 2), "\n")
