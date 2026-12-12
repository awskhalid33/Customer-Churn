# MAST6100 Individual Project
# Predicting Customer Churn
# Section 10: Deep neural network
# R version 4.5.2
# keras3 version 1.5.1; TensorFlow backend

source("R/05_model_functions.R")
stopifnot(requireNamespace("keras3", quietly = TRUE),
          requireNamespace("tensorflow", quietly = TRUE),
          requireNamespace("pROC", quietly = TRUE))

# Configure the backend before creating any neural networks.
keras3::use_backend("tensorflow", gpu = FALSE)
tensorflow::tf$config$experimental$enable_op_determinism()
keras3::set_random_seed(10100L)

project <- load_development()
dev <- project$data
folds <- project$folds

for (path in c("results", "models", "figures")) dir.create(path, showWarnings = FALSE)
analysis_start <- Sys.time()

# 10.1 Candidate specifications

# Fix the search before inspecting DNN validation results. Compact networks
# limit the number of fitted parameters relative to the development sample.
# Compare preprocessing and learning rates; hold L2 and batch size constant.
dnn_grid <- expand.grid(Architecture = c("16-8", "32-16"),
                        Transformation = c("raw", "log"),
                        LearningRate = c(0.001, 0.0003), stringsAsFactors = FALSE)
dnn_grid$L2 <- 1e-4
dnn_grid$BatchSize <- 32L
epoch_grid <- c(25L, 50L, 100L, 150L)
architecture_sizes <- list("16-8" = c(16L, 8L), "32-16" = c(32L, 16L))
parameter_count <- function(architecture) {
  h <- architecture_sizes[[architecture]]
  as.integer((13L + 1L) * h[1] + (h[1] + 1L) * h[2] + h[2] + 1L)
}
dnn_grid$Parameters <- vapply(dnn_grid$Architecture, parameter_count, integer(1))
print(dnn_grid, row.names = FALSE)
cat("Epoch candidates:", epoch_grid, "\n")
cat("Total candidate specifications:", nrow(dnn_grid) * length(epoch_grid), "\n")

# 10.2 Network construction and fitting

# ReLU hidden units permit nonlinear interactions. Sigmoid output represents
# the Bernoulli conditional mean. Binary cross-entropy plus L2 on kernels
# is minimised by Adam using gradients calculated by backpropagation.
# Bias terms are not penalised. No class reweighting or oversampling is used.
make_dnn <- function(spec, input_dim, seed) {
  keras3::clear_session()
  keras3::set_random_seed(as.integer(seed))
  h <- architecture_sizes[[spec$Architecture]]
  stopifnot(length(h) == 2L, input_dim == 13L)
  model <- keras3::keras_model_sequential(input_shape = c(as.integer(input_dim))) |>
    keras3::layer_dense(units = h[1], activation = "relu",
                        kernel_regularizer = keras3::regularizer_l2(l2 = spec$L2)) |>
    keras3::layer_dense(units = h[2], activation = "relu",
                        kernel_regularizer = keras3::regularizer_l2(l2 = spec$L2)) |>
    keras3::layer_dense(units = 1L, activation = "sigmoid",
                        kernel_regularizer = keras3::regularizer_l2(l2 = spec$L2))
  keras3::compile(model, optimizer = keras3::optimizer_adam(learning_rate = spec$LearningRate),
                  loss = "binary_crossentropy", jit_compile = FALSE)
  stopifnot(as.integer(model$count_params()) == spec$Parameters)
  model
}

predict_dnn <- function(model, prep, newdata) {
  x <- apply_preprocessor(newdata, prep)
  p <- as.numeric(predict(model, x, verbose = 0L))
  stopifnot(length(p) == nrow(x), all(is.finite(p)), all(p >= 0 & p <= 1))
  p
}

# Fit successive epoch blocks without resetting weights or optimiser state.
# Each candidate epoch budget is a prefix of the same training procedure.
# Use the identical block schedule when refitting an outer or final model.
# Validation labels are never passed to Keras; no early stopping is applied.
fit_dnn <- function(train, spec, seed, epochs, validation = NULL) {
  stopifnot(all(train$Churn %in% 0:1), length(unique(train$Churn)) == 2L,
            length(epochs) == 1L, epochs %in% epoch_grid)
  prep <- fit_preprocessor(train, spec$Transformation)
  x <- apply_preprocessor(train, prep)
  y <- as.numeric(train$Churn)
  model <- make_dnn(spec, ncol(x), seed)
  checkpoints <- epoch_grid[epoch_grid <= epochs]
  predictions <- if (!is.null(validation)) {
    matrix(NA_real_, nrow(validation), length(checkpoints),
           dimnames = list(NULL, as.character(checkpoints)))
  } else NULL
  losses <- numeric(0)
  previous <- 0L
  
  for (j in seq_along(checkpoints)) {
    endpoint <- checkpoints[j]
    # Reset the block seed so prediction calls between blocks do not alter shuffling.
    keras3::set_random_seed(as.integer(seed + 100L * j))
    # Keras3 R uses a one-based initial_epoch; Python receives previous.
    history <- keras3::fit(model, x, y, initial_epoch = previous + 1L,
                           epochs = endpoint, batch_size = spec$BatchSize,
                           shuffle = TRUE, verbose = 0L)
    block_loss <- as.numeric(history$metrics$loss)
    stopifnot(length(block_loss) == endpoint - previous, all(is.finite(block_loss)))
    losses <- c(losses, block_loss)
    if (!is.null(validation)) predictions[, j] <- predict_dnn(model, prep, validation)
    previous <- endpoint
  }
  
  stopifnot(length(losses) == epochs)
  list(model = model, prep = prep, history = data.frame(Epoch = seq_len(epochs),
                                                        TrainingObjective = losses), predictions = predictions)
}

# 10.3 Inner grouped cross-validation

# Training means and standard deviations are re-estimated inside each split.
# Compare pooled unpenalised log-loss at the prespecified epoch checkpoints.
# Common fold seeds control initialisation and shuffling, but different
# architectures need not have identical random-number streams.
tune_dnn <- function(d, group, assignment, seed) {
  stopifnot(length(group) == nrow(d), length(assignment) == nrow(d),
            !anyNA(assignment), identical(sort(unique(assignment)), 1:5))
  out <- vector("list", nrow(dnn_grid))
  for (g in seq_len(nrow(dnn_grid))) {
    spec <- dnn_grid[g, , drop = FALSE]
    p <- matrix(NA_real_, nrow(d), length(epoch_grid))
    for (j in sort(unique(assignment))) {
      a <- which(assignment != j)
      b <- which(assignment == j)
      stopifnot(length(intersect(group[a], group[b])) == 0,
                length(unique(d$Churn[a])) == 2L, length(unique(d$Churn[b])) == 2L)
      fit <- fit_dnn(d[a, ], spec, seed + j, max(epoch_grid), validation = d[b, ])
      p[b, ] <- fit$predictions
      rm(fit)
    }
    stopifnot(!anyNA(p))
    scores <- do.call(rbind, lapply(seq_along(epoch_grid), function(k) {
      data.frame(spec, Epochs = epoch_grid[k], LogLoss = log_loss(d$Churn, p[, k]),
                 Brier = brier_score(d$Churn, p[, k]), ROC_AUC = roc_auc(d$Churn, p[, k]))
    }))
    out[[g]] <- scores
    cat(sprintf("Configuration %d/%d | %s | %s | learning rate = %.4f\n",
                g, nrow(dnn_grid), spec$Architecture, spec$Transformation, spec$LearningRate))
    print(scores[, c("Epochs", "LogLoss", "Brier", "ROC_AUC")], row.names = FALSE)
  }
  results <- do.call(rbind, out)
  # Exact ties favour fewer parameters, fewer epochs, then lower learning rate.
  results <- results[order(results$LogLoss, results$Parameters, results$Epochs,
                           results$LearningRate, results$Transformation), ]
  rownames(results) <- NULL
  stopifnot(nrow(results) == nrow(dnn_grid) * length(epoch_grid))
  list(best = results[1, , drop = FALSE], results = results)
}

# 10.4 Outer grouped cross-validation

oof <- data.frame(RowID = folds$row_id, GroupID = folds$group_id,
                  Fold = folds$outer_fold, Churn = dev$Churn,
                  Baseline = NA_real_, DNN = NA_real_)
selected <- list()
tuning_history <- list()
outer_scores <- list()
outer_histories <- list()
diagnostics <- list()

for (o in sort(unique(folds$outer_fold))) {
  cat("\nOuter fold", o, "\n")
  a <- which(folds$outer_fold != o)
  b <- which(folds$outer_fold == o)
  inner <- folds[[paste0("inner_for_outer_", o)]]
  stopifnot(length(intersect(folds$group_id[a], folds$group_id[b])) == 0,
            all(is.na(inner[b])), !anyNA(inner[a]))
  train <- dev[a, ]
  valid <- dev[b, ]
  tuning <- tune_dnn(train, folds$group_id[a], inner[a], seed = 10200L + 100L * o)
  best <- tuning$best
  selected[[o]] <- cbind(Fold = o, best)
  tuning_history[[o]] <- cbind(Fold = o, tuning$results)
  cat("\nSelected neural network specification:\n")
  print(selected[[o]], row.names = FALSE)
  
  # Fit on the entire outer training partition for the selected epoch budget.
  fit <- fit_dnn(train, best, seed = 11000L + o, epochs = best$Epochs)
  p <- predict_dnn(fit$model, fit$prep, valid)
  p0 <- mean(train$Churn)
  oof$DNN[b] <- p
  oof$Baseline[b] <- p0
  scores <- score_probabilities(valid$Churn, p, p0)
  outer_scores[[o]] <- data.frame(Fold = o, Model = "DNN", as.list(scores))
  outer_histories[[o]] <- cbind(Fold = o, fit$history)
  diagnostics[[o]] <- data.frame(Fold = o, TrainingSize = nrow(train),
                                 Parameters = best$Parameters, Epochs = best$Epochs,
                                 FinalTrainingObjective = tail(fit$history$TrainingObjective, 1),
                                 MinProbability = min(p), MaxProbability = max(p),
                                 ExactZero = sum(p == 0), ExactOne = sum(p == 1))
  cat("\nOuter validation results:\n")
  print(round(scores, 5))
  print(diagnostics[[o]], row.names = FALSE)
  rm(fit)
}

stopifnot(nrow(oof) == 2523L, !anyNA(oof), !anyDuplicated(oof$RowID))
selected <- do.call(rbind, selected)
tuning_history <- do.call(rbind, tuning_history)
outer_scores <- do.call(rbind, outer_scores)
outer_histories <- do.call(rbind, outer_histories)
diagnostics <- do.call(rbind, diagnostics)
cat("\nSelected specifications across outer folds:\n")
print(selected, row.names = FALSE)

# All five inner searches select 32-16, raw standardised inputs and learning
# rate 0.001. Folds 2 and 4 select 100 epochs; the others select 150.
# The larger architecture and higher learning rate are grid boundaries.

cat("\nNeural network diagnostics:\n")
print(diagnostics, row.names = FALSE)

# Final outer training objectives range from 0.08513 to 0.10109.
# Ten validation probabilities are exactly one and none is exactly zero.
# Finite-precision sigmoid saturation may produce extreme confidence;
# shared log_loss clips probabilities only for logarithmic scoring.
# All ten observations assigned a probability of exactly one are actual churners.
# No incorrect exact-one predictions occur in the development OOF results.
# This does not establish reliable certainty on unseen observations.
# TensorFlow reported repeated unknown MapDataset attribute diagnostics
# (use_unbounded_threadpool), which it indicated would be ignored.
# Training completed and all assertions passed in the recorded environment.
# The underlying compatibility issue has not been independently resolved.

# 10.5 Comparative probability performance

# Align all predictions before comparing models on identical observations.
glm_oof <- read.csv("results/glm_oof_predictions.csv")
svm_oof <- read.csv("results/svm_oof_predictions.csv")
rf_oof <- read.csv("results/rf_oof_predictions.csv")
for (previous in list(glm_oof, svm_oof, rf_oof)) {
  for (column in c("RowID", "GroupID", "Fold", "Churn")) {
    stopifnot(identical(previous[[column]], oof[[column]]))
  }
  stopifnot(isTRUE(all.equal(previous$Baseline, oof$Baseline)))
}
dnn_comparison <- data.frame(Model = "DNN", as.list(score_probabilities(
  oof$Churn, oof$DNN, oof$Baseline)))
comparison <- rbind(read.csv("results/glm_svm_rf_comparison.csv"), dnn_comparison)
cat("\nPooled neural network performance:\n")
print(dnn_comparison, digits = 6, row.names = FALSE)
cat("\nComparative development performance:\n")
print(comparison, digits = 6, row.names = FALSE)

# Pooled DNN log-loss is 0.123299, 3.03% lower than RF and 11.61% lower than SVM.
# DNN has lower log-loss than RF in three of five outer folds (1, 3 and 4).
# RF retains the lower Brier score (0.0370417 vs 0.0375462) and higher AUC
# (0.983702 vs 0.982339). DNN has the highest average precision (0.920411).
# DNN Brier skill is 71.572%. Differences are descriptive, not significance tests.
# Comparisons concern complete pipelines: calibrated SVM scores, smoothed RF
# votes and uncalibrated sigmoid outputs from the DNN.

cat("\nNeural network confusion matrix at threshold 0.5:\n")
print(table(Observed = factor(oof$Churn, levels = 0:1),
            Predicted = factor(as.integer(oof$DNN >= 0.5), levels = 0:1)))

# DNN detects 334 of 395 churners (84.56% sensitivity), with 73 false positives.
# Relative to RF, 14 additional churners are detected and 20 additional
# non-churners are classified as churners. Balanced accuracy is 90.56%.
# F1 is 0.832918 compared with 0.833333 for RF; operational preference depends
# on intervention costs and benefits, not a single threshold metric.

# Sigmoid outputs are not guaranteed to be calibrated. These fixed bins
# are descriptive diagnostics and do not determine any fitted correction.
probability_bins <- cut(oof$DNN, breaks = seq(0, 1, by = 0.1), include.lowest = TRUE)
calibration <- do.call(rbind, lapply(levels(probability_bins), function(bin) {
  index <- which(probability_bins == bin)
  data.frame(Bin = bin, N = length(index),
             MeanProbability = if (length(index)) mean(oof$DNN[index]) else NA_real_,
             ObservedRate = if (length(index)) mean(oof$Churn[index]) else NA_real_)
}))
cat("\nNeural network out-of-fold reliability bins:\n")
print(calibration, digits = 5, row.names = FALSE)
cat("Mean predicted probability:", mean(oof$DNN),
    "| Observed prevalence:", mean(oof$Churn), "\n")

# Mean predicted risk is 0.15901 against prevalence 0.15656.
# The lowest bin contains 1951 observations (mean risk 0.00582, observed 0.00769).
# The (0.2, 0.3] bin underpredicts risk, while several upper bins overpredict it.
# Unequal and sometimes small bin sizes limit interpretation; agreement in
# the mean and a favourable reliability plot do not establish calibration.

write.csv(oof, "results/dnn_oof_predictions.csv", row.names = FALSE)
write.csv(selected, "results/dnn_selected_parameters.csv", row.names = FALSE)
write.csv(tuning_history, "results/dnn_tuning_history.csv", row.names = FALSE)
write.csv(outer_scores, "results/dnn_outer_scores.csv", row.names = FALSE)
write.csv(outer_histories, "results/dnn_outer_training_history.csv", row.names = FALSE)
write.csv(diagnostics, "results/dnn_diagnostics.csv", row.names = FALSE)
write.csv(dnn_comparison, "results/dnn_cv_comparison.csv", row.names = FALSE)
write.csv(comparison, "results/glm_svm_rf_dnn_comparison.csv", row.names = FALSE)
write.csv(calibration, "results/dnn_calibration_bins.csv", row.names = FALSE)

# 10.6 Final development-data fitting

# Full-development tuning selects the final specification. Its score is not
# independent; nested outer estimates describe the tuning and fitting procedure.
cat("\nFull-development neural network tuning:\n")
final_tuning <- tune_dnn(dev, folds$group_id, folds$outer_fold, seed = 12000L)
final_best <- final_tuning$best
cat("\nSelected full-development neural network specification:\n")
print(final_best, row.names = FALSE)
print(final_tuning$results, row.names = FALSE)

# Final tuning selects 32-16, raw standardised inputs, learning rate 0.001,
# 150 epochs, batch size 32 and kernel L2 penalty 0.0001.
# The network has 993 trainable parameters: 448 + 528 + 17.
# Keras also reports 1988 optimiser-state parameters, not additional weights.
# Tuning log-loss is 0.1203889 compared with 0.1225887 at 100 epochs for
# the same architecture and learning rate. The final optimum lies at the
# upper architecture, learning-rate and epoch boundaries of the candidate grid.
# No further grid expansion is undertaken to limit development-informed refinement.
# The nested log-loss of 0.123299 estimates the selection and fitting procedure
# at the outer training sizes, not the particular final fitted network.

final_fit <- fit_dnn(dev, final_best, seed = 13000L, epochs = final_best$Epochs)
print(summary(final_fit$model))
write.csv(final_tuning$results, "results/dnn_final_tuning.csv", row.names = FALSE)
write.csv(final_fit$history, "results/dnn_final_training_history.csv", row.names = FALSE)

# Store the Keras model in its native format; preprocessing is a separate R object.
keras3::save_model(final_fit$model, "models/dnn_model.keras", overwrite = TRUE)
saveRDS(list(prep = final_fit$prep, specification = final_best,
             baseline_probability = mean(dev$Churn)), "models/dnn_preprocessor.rds")
check <- keras3::load_model("models/dnn_model.keras", compile = FALSE)
check_prep <- readRDS("models/dnn_preprocessor.rds")
check_rows <- seq_len(min(20L, nrow(dev)))
p_before <- predict_dnn(final_fit$model, final_fit$prep, dev[check_rows, ])
p_after <- predict_dnn(check, check_prep$prep, dev[check_rows, ])
stopifnot(isTRUE(all.equal(p_before, p_after, tolerance = 1e-7)))
cat("Saved neural network prediction check passed. Maximum difference:",
    max(abs(p_before - p_after)), "\n")

# 10.7 Figures

# Validation curves use full-development CV tuning results, not training loss.
png("figures/16_dnn_tuning.png", width = 2000, height = 1500, res = 200)
par(mfrow = c(1, 2), mar = c(5, 4.5, 4, 1))
curve_colours <- c("steelblue", "darkorange3", "darkgreen", "purple4")
for (arch in names(architecture_sizes)) {
  z <- final_tuning$results[final_tuning$results$Architecture == arch, ]
  plot(range(epoch_grid), range(final_tuning$results$LogLoss), type = "n", xaxt = "n",
       xlab = "Epochs", ylab = "Grouped CV log-loss", main = paste("Architecture", arch))
  axis(1, at = epoch_grid)
  keys <- expand.grid(Transformation = c("raw", "log"), LearningRate = c(0.001, 0.0003),
                      stringsAsFactors = FALSE)
  for (k in seq_len(nrow(keys))) {
    q <- z[z$Transformation == keys$Transformation[k] &
             z$LearningRate == keys$LearningRate[k], ]
    q <- q[order(q$Epochs), ]
    lines(q$Epochs, q$LogLoss, type = "b", pch = 16, col = curve_colours[k], lwd = 2)
  }
  if (final_best$Architecture == arch) points(final_best$Epochs, final_best$LogLoss,
                                              pch = 8, cex = 1.5, lwd = 2)
  legend("topright", legend = paste(keys$Transformation, "|", keys$LearningRate),
         col = curve_colours, pch = 16, lty = 1, lwd = 2, bty = "n", cex = 0.8)
}
dev.off()

png("figures/17_dnn_training.png", width = 1800, height = 1400, res = 200)
par(mar = c(5, 5, 3, 2))
plot(final_fit$history$Epoch, final_fit$history$TrainingObjective, type = "l", lwd = 2,
     col = "steelblue", xlab = "Epoch", ylab = "Penalised training objective",
     main = "Neural network: final development training")
abline(v = epoch_grid[epoch_grid <= final_best$Epochs], col = "grey75", lty = 3)
dev.off()

png("figures/18_glm_svm_rf_dnn_roc.png", width = 1600, height = 1600, res = 200)
roc_predictions <- list("Ordinary GLM" = glm_oof$MLE, "Ridge GLM" = glm_oof$Ridge,
                        SVM = svm_oof$SVM, "Random forest" = rf_oof$RF, DNN = oof$DNN)
roc_colours <- c("grey40", "steelblue", "darkorange3", "darkgreen", "purple4")
roc_objects <- lapply(roc_predictions, function(p) {
  pROC::roc(oof$Churn, p, levels = c(0, 1), direction = "<", quiet = TRUE)
})
plot(roc_objects[[1]], legacy.axes = TRUE, col = roc_colours[1], lwd = 2,
     main = "Development out-of-fold ROC curves", xlab = "False positive rate",
     ylab = "True positive rate")
for (j in 2:length(roc_objects)) lines(roc_objects[[j]], col = roc_colours[j], lwd = 2)
auc_values <- vapply(roc_objects, function(r) as.numeric(pROC::auc(r)), numeric(1))
legend("bottomright", legend = paste0(names(roc_predictions), " (AUC = ",
                                      sprintf("%.4f", auc_values), ")"), col = roc_colours, lwd = 2, bty = "n")
dev.off()

png("figures/19_dnn_calibration.png", width = 1600, height = 1600, res = 200)
par(mar = c(5, 5, 3, 2))
z <- calibration[calibration$N > 0, ]
plot(z$MeanProbability, z$ObservedRate, xlim = c(0, 1), ylim = c(0, 1),
     asp = 1, pch = 19, col = "purple4", cex = 0.7 + 1.8 * sqrt(z$N / max(z$N)),
     xlab = "Mean predicted churn probability", ylab = "Observed churn proportion",
     main = "Neural network: out-of-fold reliability")
abline(0, 1, lty = 2, col = "grey40")
lines(z$MeanProbability, z$ObservedRate, col = "purple4", lwd = 1.5)
legend("topleft", legend = c("Probability bins (size reflects count)", "Perfect calibration"),
       col = c("purple4", "grey40"), pch = c(19, NA), lty = c(1, 2), bty = "n", cex = 0.8)
dev.off()

# Final training objective declines substantially, then levels off gradually.
# This is evidence of optimisation progress, not proof of convergence to a
# global optimum or of out-of-sample generalisation.
# CPU execution and seeded random streams support reproducibility in this
# environment. Exact equality across software versions or platforms is not assumed.
cat("\nNeural network analysis completed.\n")
cat("Development observations:", nrow(dev), "\n")
cat("Final test evaluation performed: No\n")
cat("Elapsed time in minutes:", round(as.numeric(difftime(Sys.time(), analysis_start,
                                                          units = "mins")), 2), "\n")
