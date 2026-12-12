# MAST6100 Individual Project
# Predicting Customer Churn
# Section 12: Exploratory threshold and decision-cost analysis
# R version 4.5.2
# Post-evaluation extension using archived development OOF predictions only.
# No test predictions, fitted models or raw customer data are accessed.
# The prespecified test evaluation and its classification threshold remain fixed.

# 12.1 Verify archived development inputs

files <- c("data/splits/cv_folds.csv", "results/glm_oof_predictions.csv",
           "results/svm_oof_predictions.csv", "results/rf_oof_predictions.csv",
           "results/dnn_oof_predictions.csv")
lock <- read.csv("results/final_evaluation_lock.csv", stringsAsFactors = FALSE)
stopifnot(!anyDuplicated(lock$File), all(files %in% lock$File), all(file.exists(files)))
verify_inputs <- function() {
  stopifnot(identical(unname(tools::md5sum(files)), lock$MD5[match(files, lock$File)]))
}
verify_inputs()
folds <- read.csv(files[1])
glm_oof <- read.csv(files[2])
svm_oof <- read.csv(files[3])
rf_oof <- read.csv(files[4])
dnn_oof <- read.csv(files[5])
keys <- c("RowID", "GroupID", "Fold", "Churn", "Baseline")
for (z in list(svm_oof, rf_oof, dnn_oof)) {
  stopifnot(identical(glm_oof[, keys], z[, keys]))
}
y <- glm_oof$Churn
stopifnot(nrow(glm_oof) == 2523L, !anyDuplicated(glm_oof$RowID),
          identical(glm_oof$RowID, folds$row_id),
          identical(glm_oof$GroupID, folds$group_id),
          identical(glm_oof$Fold, folds$outer_fold),
          all(y %in% 0:1), sum(y) == 395L,
          all(vapply(split(glm_oof$Fold, glm_oof$GroupID), function(z) {
            length(unique(z)) == 1L
          }, logical(1))))
predictions <- data.frame(MLE = glm_oof$MLE, Ridge = glm_oof$Ridge,
                          SVM = svm_oof$SVM, RF = rf_oof$RF, DNN = dnn_oof$DNN)
stopifnot(nrow(predictions) == length(y), all(is.finite(as.matrix(predictions))),
          all(as.matrix(predictions) >= 0 & as.matrix(predictions) <= 1))
models <- names(predictions)
model_labels <- c(MLE = "Ordinary GLM", Ridge = "Ridge GLM", SVM = "SVM",
                  RF = "Random forest", DNN = "DNN")
plot_colours <- c(MLE = "grey40", Ridge = "steelblue", SVM = "darkorange3",
                  RF = "darkgreen", DNN = "purple4")
cat("Archived development inputs verified:", length(y), "observations |",
    sum(y), "churners |", length(unique(glm_oof$GroupID)), "profiles\n")

# 12.2 Threshold-dependent classification metrics

# A customer is classified as churn when p >= threshold. Inf explicitly
# represents the no-intervention rule, even for a probability of exactly one.
# Keep the original unmodified probabilities, including any exact ties.
threshold_scores <- function(p, threshold) {
  positive <- p >= threshold
  tp <- sum(positive & y == 1)
  fp <- sum(positive & y == 0)
  fn <- sum(y == 1) - tp
  tn <- sum(y == 0) - fp
  sens <- tp / (tp + fn)
  spec <- tn / (tn + fp)
  precision <- if (tp + fp > 0) tp / (tp + fp) else NA_real_
  data.frame(Threshold = threshold, TN = tn, FP = fp, FN = fn, TP = tp,
             Accuracy = (tn + tp) / length(y), Sensitivity = sens,
             Specificity = spec, Precision = precision,
             BalancedAccuracy = (sens + spec) / 2,
             F1 = 2 * tp / (2 * tp + fp + fn), Targeted = tp + fp,
             TargetedProportion = (tp + fp) / length(y))
}

# A regular grid is useful for visualisation; exact probability cutoffs are
# used separately for empirical optimisation, with ties classified together.
ratios <- c(1, 2, 5, 10)
threshold_grid <- sort(unique(c((0:100) / 100, 1 / (1 + ratios))))
grid_scores <- do.call(rbind, lapply(models, function(m) {
  z <- do.call(rbind, lapply(threshold_grid, function(t) threshold_scores(predictions[[m]], t)))
  cbind(Model = m, z)
}))
fixed <- grid_scores[grid_scores$Threshold == 0.5, ]
stopifnot(identical(fixed$Model, models),
          all(fixed$TP == c(175, 234, 309, 320, 334)),
          all(fixed$FP == c(30, 81, 59, 53, 73)))
cat("\nDevelopment confusion counts at the original threshold:\n")
print(fixed[, c("Model", "TN", "FP", "FN", "TP", "Sensitivity", "Specificity")], row.names = FALSE)

# 12.3 Hypothetical misclassification costs

# Set C_FP = 1 cost unit and C_FN = r. Correct classifications cost zero.
# Under calibrated probabilities, the expected costs of targeting and not
# targeting are (1-p) and r*p, giving threshold 1/(1+r).
# This simplified loss is not a profit model: no intervention effectiveness,
# revenue, campaign budget or actual customer-specific costs are observed.

# Sort the probabilities once. Cumulative counts at the end of each tied
# block enumerate every distinct feasible classification rule.
exact_counts <- function(p) {
  ord <- order(p, decreasing = TRUE)
  sorted <- p[ord]
  ends <- cumsum(rle(sorted)$lengths)
  tp <- c(0L, cumsum(y[ord])[ends])
  fp <- c(0L, ends - tp[-1L])
  z <- data.frame(Threshold = c(Inf, sorted[ends]), TP = tp, FP = fp,
                  FN = sum(y == 1) - tp, TN = sum(y == 0) - fp)
  stopifnot(z$TP[1] == 0, z$FP[1] == 0,
            tail(z$TP, 1) == sum(y == 1), tail(z$FP, 1) == sum(y == 0),
            all(diff(z$TP) >= 0), all(diff(z$FP) >= 0))
  z
}
exact <- lapply(predictions, exact_counts)
scenario_rows <- list()
for (r in ratios) {
  for (m in models) {
    z <- exact[[m]]
    loss <- r * z$FN + z$FP
    # Ties in minimum cost favour the highest cutoff, targeting fewer people.
    # The chosen threshold is a representative cutoff, not a unique optimum.
    best <- which(loss == min(loss))
    best_t <- z$Threshold[best[1]]
    rules <- c(Fixed = 0.5, Theoretical = 1 / (1 + r), Empirical = best_t)
    ref <- threshold_scores(predictions[[m]], 0.5)
    ref_cost <- r * ref$FN + ref$FP
    for (rule in names(rules)) {
      s <- threshold_scores(predictions[[m]], unname(rules[rule]))
      cost <- r * s$FN + s$FP
      if (rule == "Empirical") stopifnot(cost == min(loss))
      scenario_rows[[length(scenario_rows) + 1L]] <- cbind(
        Model = m, CostRatio = r, Rule = rule, s,
        TotalCost = cost, CostPer100 = 100 * cost / length(y),
        FixedThresholdCost = ref_cost, CostReduction = ref_cost - cost,
        CostReductionPercent = if (ref_cost > 0) 100 * (ref_cost - cost) / ref_cost else NA_real_,
        TiedMinimumRules = if (rule == "Empirical") length(best) else NA_integer_)
    }
  }
}
scenarios <- do.call(rbind, scenario_rows)
stopifnot(nrow(scenarios) == 60L, all(scenarios$TN + scenarios$FP == 2128),
          all(scenarios$TP + scenarios$FN == 395),
          all(scenarios$TotalCost[scenarios$Rule == "Empirical"] <=
                scenarios$TotalCost[scenarios$Rule == "Theoretical"]),
          all(scenarios$TotalCost[scenarios$Rule == "Empirical"] <=
                scenarios$TotalCost[scenarios$Rule == "Fixed"]))
cat("\nHypothetical decision-cost scenarios (false positive cost = 1):\n")
print(scenarios[, c("Model", "CostRatio", "Rule", "Threshold", "FP", "FN", "TP",
                    "Sensitivity", "Specificity", "TotalCost", "CostReductionPercent")],
      digits = 6, row.names = FALSE)

# The theoretical thresholds do not require optimisation on these outcomes.
# Empirical thresholds are selected and assessed on the same pooled OOF
# predictions, so their costs are optimistic exploratory estimates, not
# independent validation of a threshold-selection procedure.
# Pooled OOF scores also arise from different outer-fitted models; these
# numeric cutoffs need not transfer to the frozen full-development models.
cat("\nLowest observed development costs by scenario and decision rule:\n")
for (r in ratios) {
  for (rule in c("Fixed", "Theoretical", "Empirical")) {
    z <- scenarios[scenarios$CostRatio == r & scenarios$Rule == rule, ]
    w <- z[z$TotalCost == min(z$TotalCost), ]
    cat("Ratio", r, "|", rule, "|", paste(w$Model, collapse = ", "),
        "| cost", min(z$TotalCost), "\n")
  }
}

# 12.4 Figures based on development predictions only

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
png("figures/24_threshold_sensitivity_specificity.png", width = 2200, height = 1200, res = 200)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1), oma = c(0, 0, 2, 0))
for (metric in c("Sensitivity", "Specificity")) {
  plot(NULL, xlim = c(0, 1), ylim = c(0, 1), xaxs = "i", yaxs = "i",
       xlab = "Classification threshold", ylab = metric, main = metric)
  abline(v = 0.5, col = "grey65", lty = 2)
  for (m in models) {
    z <- exact[[m]]
    # For p >= t, the step changes immediately to the right of a cutoff.
    finite <- is.finite(z$Threshold)
    x <- c(0, z$Threshold[finite], 1)
    yy <- if (metric == "Sensitivity") z$TP[finite] / 395 else z$TN[finite] / 2128
    a <- threshold_scores(predictions[[m]], 0)[[metric]]
    b <- threshold_scores(predictions[[m]], 1)[[metric]]
    v <- c(a, yy, b)
    ord <- order(x)
    lines(x[ord], v[ord], type = "S", col = plot_colours[m], lwd = 2)
  }
  if (metric == "Sensitivity") legend("bottomleft", legend = unname(model_labels),
                                      col = unname(plot_colours), lwd = 2, bty = "n", cex = 0.8)
}
mtext("Development OOF: threshold-dependent performance", outer = TRUE, font = 2, cex = 1.15)
dev.off()

png("figures/25_threshold_decision_cost.png", width = 2200, height = 2000, res = 200)
layout(matrix(c(1, 2, 3, 4, 5, 5), nrow = 3, byrow = TRUE), heights = c(1, 1, 0.16))
par(mar = c(4.2, 4.6, 3, 1.3), oma = c(0, 0, 2, 0))
for (r in ratios) {
  # Plot exact cost curves over finite thresholds. The no-intervention rule
  # remains a candidate in the tables even if p = 1 occurs in the archive.
  ymax <- max(vapply(exact, function(z) max(100 * (r * z$FN + z$FP) / length(y)), numeric(1)))
  plot(NULL, xlim = c(0, 1), ylim = c(0, ymax), xaxs = "i", yaxs = "i",
       main = paste0("False negative : false positive = ", r, ":1"),
       xlab = "Classification threshold", ylab = "Error cost per 100 customers")
  abline(v = 0.5, lty = 2, col = "grey65")
  abline(v = 1 / (1 + r), lty = 3, col = "grey30")
  for (m in models) {
    z <- exact[[m]]
    finite <- is.finite(z$Threshold)
    x <- c(0, z$Threshold[finite], 1)
    a <- threshold_scores(predictions[[m]], 0)
    b <- threshold_scores(predictions[[m]], 1)
    v <- 100 * c(r * a$FN + a$FP, r * z$FN[finite] + z$FP[finite],
                 r * b$FN + b$FP) / length(y)
    ord <- order(x)
    lines(x[ord], v[ord], type = "S", col = plot_colours[m], lwd = 2)
    opt <- scenarios[scenarios$Model == m & scenarios$CostRatio == r &
                       scenarios$Rule == "Empirical", ]
    if (is.finite(opt$Threshold)) points(opt$Threshold, opt$CostPer100, pch = 19,
                                         col = plot_colours[m], cex = 0.8)
  }
}
par(mar = rep(0, 4))
plot.new()
legend("center", legend = c(unname(model_labels), "0.5", "Cost-rule threshold"),
       col = c(unname(plot_colours), "grey65", "grey30"), lty = c(rep(1, 5), 2, 3),
       lwd = c(rep(2, 5), 1, 1), ncol = 4, bty = "n", cex = 0.8)
mtext("Development OOF: hypothetical misclassification costs", outer = TRUE, font = 2, cex = 1.15)
dev.off()

# 12.5 Export supplementary results

# Retain the full grid and scenario results. These files are independent
# of the prespecified final evaluation and must not replace its outputs.
verify_inputs()
write.csv(grid_scores, "results/threshold_metrics.csv", row.names = FALSE)
write.csv(scenarios, "results/threshold_cost_scenarios.csv", row.names = FALSE)
cat("\nThreshold grid records:", nrow(grid_scores), "\n")
cat("Cost scenario records:", nrow(scenarios), "\n")
cat("Archived development checksums unchanged.\n")
cat("Exploratory threshold analysis complete. Protected test data not accessed.\n")
