# MAST6100 Individual Project
# Predicting Customer Churn
# Section 14: Exploratory dependence sensitivity (Stage B)
# R version 4.5.2
# Post-evaluation investigation on development data only. The original nested
# CV, fitted model objects, protected test results and evaluation protocol stay fixed.
# Refit the same final specifications under both grouping schemes; no tuning.

local({
  analysis_start <- Sys.time()
  
  # 14.1 Verify inputs and import only the existing model functions
  lock <- read.csv("results/final_evaluation_lock.csv", stringsAsFactors = FALSE)
  stopifnot(!anyDuplicated(lock$File), all(file.exists(lock$File)))
  verify_frozen <- function() {
    stopifnot(identical(unname(tools::md5sum(lock$File)), lock$MD5))
  }
  verify_frozen()
  model_scripts <- c("R/06_logistic_regression.R", "R/07_support_vector_machine.R",
                     "R/09_random_forest.R", "R/10_deep_neural_network.R")
  manifest_path <- "results/dependence_alternative_folds.csv"
  supplementary_inputs <- c(model_scripts, "R/13_dependence_sensitivity.R", manifest_path)
  stopifnot(all(file.exists(supplementary_inputs)))
  input_hashes <- tools::md5sum(supplementary_inputs)
  
  packages <- c("glmnet", "e1071", "randomForest", "keras3", "tensorflow", "pROC")
  stopifnot(all(vapply(packages, requireNamespace, logical(1), quietly = TRUE)))
  keras3::use_backend("tensorflow", gpu = FALSE)
  tensorflow::tf$config$experimental$enable_op_determinism()
  keras3::set_random_seed(14000L)
  
  # Import whitelisted function definitions, not the complete training scripts.
  # Sourcing those scripts would rerun nested tuning and overwrite frozen outputs.
  model_env <- new.env(parent = environment())
  sys.source("R/05_model_functions.R", envir = model_env)
  import_functions <- function(path, wanted) {
    expressions <- parse(file = path, keep.source = FALSE)
    for (name in wanted) {
      matches <- Filter(function(expr) {
        is.call(expr) && length(expr) == 3L && identical(expr[[1L]], as.name("<-")) &&
          is.symbol(expr[[2L]]) && identical(as.character(expr[[2L]]), name) &&
          is.call(expr[[3L]]) && identical(expr[[3L]][[1L]], as.name("function"))
      }, as.list(expressions))
      stopifnot(length(matches) == 1L)
      eval(matches[[1L]], envir = model_env)
    }
  }
  import_functions(model_scripts[1], c("fit_mle", "predict_mle", "fit_ridge", "predict_ridge"))
  import_functions(model_scripts[2], c("fit_svm", "predict_svm_scores", "make_calibration_folds",
                                       "fit_calibrator", "apply_calibrator", "predict_calibrated_svm"))
  import_functions(model_scripts[3], c("make_rf_design", "fit_rf", "predict_rf"))
  import_functions(model_scripts[4], c("make_dnn", "predict_dnn", "fit_dnn"))
  model_env$architecture_sizes <- list("16-8" = c(16L, 8L), "32-16" = c(32L, 16L))
  model_env$epoch_grid <- c(25L, 50L, 100L, 150L)
  
  project <- model_env$load_development()
  dev <- project$data
  folds <- project$folds
  y <- dev$Churn
  manifest <- read.csv(manifest_path)
  stopifnot(nrow(dev) == 2523L, sum(y) == 395L, nrow(manifest) == nrow(dev),
            identical(manifest$RowID, folds$row_id),
            identical(manifest$OriginalGroup, folds$group_id),
            identical(manifest$OriginalFold, folds$outer_fold),
            identical(manifest$Position, (folds$row_id - 1L) %% 50L + 1L),
            length(unique(manifest$AlternativeGroup)) == 43L,
            all(manifest$AlternativeFold %in% 1:5))
  
  # Verify both component constraints and all calibration complements again.
  intact <- function(group, assignment) {
    all(vapply(split(assignment, group), function(z) length(unique(z)) == 1L, logical(1)))
  }
  both_classes <- function(y) length(unique(y)) == 2L
  stopifnot(intact(manifest$OriginalGroup, manifest$AlternativeGroup),
            intact(manifest$Position, manifest$AlternativeGroup),
            intact(manifest$AlternativeGroup, manifest$AlternativeFold),
            intact(manifest$OriginalGroup, manifest$OriginalFold))
  for (o in 1:5) {
    tr <- which(manifest$AlternativeFold != o)
    va <- which(manifest$AlternativeFold == o)
    cal <- manifest[[paste0("CalibrationForOuter", o)]]
    stopifnot(both_classes(y[tr]), both_classes(y[va]),
              all(is.na(cal[va])), all(cal[tr] %in% 1:3),
              intact(manifest$AlternativeGroup[tr], cal[tr]),
              all(table(factor(cal[tr], levels = 1:3), factor(y[tr], levels = 0:1)) > 0))
  }
  cat("Development inputs and alternative fold manifest verified.\n")
  
  # 14.2 Fixed specifications and training-side calibration
  # These are the already selected final specifications, not new search grids.
  # Their selection used the original development data; this is exploratory.
  lambda <- 0.0001
  dnn_spec <- data.frame(Architecture = "32-16", Transformation = "raw",
                         LearningRate = 0.001, L2 = 1e-4, BatchSize = 32L,
                         Parameters = 993L, Epochs = 150L, stringsAsFactors = FALSE)
  model_names <- c("MLE", "Ridge", "SVM", "RF", "DNN")
  score_names <- c("Baseline", model_names)
  labels <- c(MLE = "Ordinary GLM", Ridge = "Ridge GLM", SVM = "SVM",
              RF = "Random forest", DNN = "DNN")
  
  # Use the same score calibration objective and full-training SVM refit.
  # The alternative scheme uses Stage A's feasible grouped calibration folds.
  fit_svm_fixed <- function(train, group, cal) {
    stopifnot(length(cal) == nrow(train), identical(sort(unique(cal)), 1:3),
              intact(group, cal))
    scores <- rep(NA_real_, nrow(train))
    for (j in 1:3) {
      a <- which(cal != j)
      b <- which(cal == j)
      stopifnot(both_classes(train$Churn[a]), both_classes(train$Churn[b]),
                !length(intersect(group[a], group[b])))
      fit <- model_env$fit_svm(train[a, ], "raw", 100, 0.1)
      scores[b] <- model_env$predict_svm_scores(fit, train[b, setdiff(names(train), "Churn"), drop = FALSE])
    }
    stopifnot(all(is.finite(scores)))
    calibration <- model_env$fit_calibrator(train$Churn, scores)
    list(svm = model_env$fit_svm(train, "raw", 100, 0.1), calibration = calibration)
  }
  
  # 14.3 Compare fixed-specification OOF predictions
  # Use the same RF and DNN seed schedules across schemes. Equal seeds do not
  # imply identical random draws when training partitions differ in size.
  predictions_by_scheme <- list()
  fold_rows <- list()
  diagnostic_rows <- list()
  calibration_rows <- list()
  for (scheme in c("Original", "Alternative")) {
    assignment <- if (scheme == "Original") manifest$OriginalFold else manifest$AlternativeFold
    group <- if (scheme == "Original") manifest$OriginalGroup else manifest$AlternativeGroup
    oof <- data.frame(Scheme = scheme, RowID = manifest$RowID, OriginalGroup = manifest$OriginalGroup,
                      AlternativeGroup = manifest$AlternativeGroup, Position = manifest$Position,
                      Fold = assignment, Churn = y, Baseline = NA_real_)
    for (m in model_names) oof[[m]] <- NA_real_
    for (o in 1:5) {
      a <- which(assignment != o)
      b <- which(assignment == o)
      stopifnot(both_classes(y[a]), both_classes(y[b]),
                !length(intersect(group[a], group[b])),
                !length(intersect(manifest$OriginalGroup[a], manifest$OriginalGroup[b])))
      if (scheme == "Alternative") stopifnot(!length(intersect(manifest$Position[a], manifest$Position[b])))
      train <- dev[a, , drop = FALSE]
      valid <- dev[b, setdiff(names(dev), "Churn"), drop = FALSE]
      oof$Baseline[b] <- mean(train$Churn)
      cat("\n", scheme, "fold", o, "| training", nrow(train), "| validation", length(b),
          "| validation churners", sum(y[b]), "\n")
      
      mle <- model_env$fit_mle(train)
      prediction_warnings <- character(0)
      oof$MLE[b] <- withCallingHandlers(model_env$predict_mle(mle, valid), warning = function(w) {
        prediction_warnings <<- c(prediction_warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      })
      ridge <- model_env$fit_ridge(train, "log", lambda)
      oof$Ridge[b] <- as.numeric(model_env$predict_ridge(ridge, valid, lambda))
      cat("GLM predictions completed.\n")
      
      cal <- if (scheme == "Original") {
        model_env$make_calibration_folds(train$Churn, group[a], k = 3L, seed = 7800L + o)
      } else manifest[[paste0("CalibrationForOuter", o)]][a]
      svm <- fit_svm_fixed(train, group[a], cal)
      oof$SVM[b] <- model_env$predict_calibrated_svm(svm, valid)
      calibration_rows[[length(calibration_rows) + 1L]] <- data.frame(
        Scheme = scheme, OuterFold = o, RowID = manifest$RowID[a], Group = group[a], CalibrationFold = cal)
      cat("Calibrated SVM predictions completed.\n")
      
      rf <- model_env$fit_rf(train, mtry = 10L, nodesize = 1L, ntree = 500L, seed = 9800L + o)
      oof$RF[b] <- model_env$predict_rf(rf, valid)
      cat("Random forest predictions completed.\n")
      
      dnn <- model_env$fit_dnn(train, dnn_spec, seed = 11000L + o, epochs = dnn_spec$Epochs)
      oof$DNN[b] <- model_env$predict_dnn(dnn$model, dnn$prep, valid)
      stopifnot(all(is.finite(as.matrix(oof[b, score_names]))),
                all(as.matrix(oof[b, score_names]) >= 0 & as.matrix(oof[b, score_names]) <= 1))
      cat("DNN predictions completed.\n")
      
      diagnostic_rows[[length(diagnostic_rows) + 1L]] <- data.frame(
        Scheme = scheme, Fold = o, TrainN = length(a), ValidationN = length(b),
        TrainChurn = sum(y[a]), ValidationChurn = sum(y[b]),
        TrainGroups = length(unique(group[a])), ValidationGroups = length(unique(group[b])),
        MLEConverged = mle$model$converged, MLEIterations = mle$model$iter,
        MLERank = mle$model$rank, MLEAliased = sum(is.na(coef(mle$model))),
        MLEFitWarnings = paste(mle$warnings, collapse = " | "),
        MLEPredictionWarnings = paste(unique(prediction_warnings), collapse = " | "),
        SVMSupportVectors = svm$svm$model$tot.nSV, SVMCalibrationSlope = svm$calibration$slope,
        DNNFinalTrainingObjective = tail(dnn$history$TrainingObjective, 1),
        DNNExactZero = sum(oof$DNN[b] == 0), DNNExactOne = sum(oof$DNN[b] == 1))
      for (m in score_names) {
        score <- model_env$score_probabilities(y[b], oof[[m]][b], oof$Baseline[b], threshold = 0.5)
        fold_rows[[length(fold_rows) + 1L]] <- cbind(
          data.frame(Scheme = scheme, Fold = o, Model = m, N = length(b), Churn = sum(y[b])),
          as.data.frame(as.list(score)))
      }
      print(do.call(rbind, tail(fold_rows, length(score_names)))[, c("Model", "LogLoss", "Brier", "ROC_AUC")],
            digits = 6, row.names = FALSE)
      if (!mle$model$converged || length(mle$warnings) || length(prediction_warnings)) {
        cat("MLE diagnostic: converged =", mle$model$converged, "| rank =", mle$model$rank,
            "| fit warnings:", paste(mle$warnings, collapse = " | "),
            "| prediction warnings:", paste(prediction_warnings, collapse = " | "), "\n")
      }
      rm(mle, ridge, svm, rf, dnn)
      keras3::clear_session()
    }
    stopifnot(!anyNA(oof[, score_names]), identical(oof$RowID, manifest$RowID), identical(oof$Churn, y))
    predictions_by_scheme[[scheme]] <- oof
  }
  stopifnot(identical(predictions_by_scheme$Original$RowID, predictions_by_scheme$Alternative$RowID),
            identical(predictions_by_scheme$Original$Churn, predictions_by_scheme$Alternative$Churn))
  predictions <- do.call(rbind, predictions_by_scheme)
  fold_scores <- do.call(rbind, fold_rows)
  diagnostics <- do.call(rbind, diagnostic_rows)
  calibration_manifest <- do.call(rbind, calibration_rows)
  stopifnot(nrow(predictions) == 5046L, nrow(fold_scores) == 60L, nrow(diagnostics) == 10L,
            nrow(calibration_manifest) == 2L * 4L * nrow(dev))
  
  # 14.4 Summarise pooled and fold-specific performance
  # The fold-specific training prevalence is the baseline under each scheme.
  # Pooled ranking metrics can reflect between-fold score and prevalence shifts.
  # Report pair-weighted within-fold AUC as an additional discrimination diagnostic.
  pooled <- do.call(rbind, lapply(names(predictions_by_scheme), function(scheme) {
    z <- predictions_by_scheme[[scheme]]
    do.call(rbind, lapply(score_names, function(m) {
      scores <- model_env$score_probabilities(z$Churn, z[[m]], z$Baseline, threshold = 0.5)
      fs <- fold_scores[fold_scores$Scheme == scheme & fold_scores$Model == m, ]
      pair_weights <- fs$Churn * (fs$N - fs$Churn)
      stopifnot(isTRUE(all.equal(unname(scores["LogLoss"]), weighted.mean(fs$LogLoss, fs$N), tolerance = 1e-12)))
      cbind(data.frame(Scheme = scheme, Model = m), as.data.frame(as.list(scores)),
            WithinFoldAUC = weighted.mean(fs$ROC_AUC, pair_weights),
            MinFoldLogLoss = min(fs$LogLoss), MaxFoldLogLoss = max(fs$LogLoss))
    }))
  }))
  comparison <- do.call(rbind, lapply(score_names, function(m) {
    a <- pooled[pooled$Scheme == "Original" & pooled$Model == m, ]
    b <- pooled[pooled$Scheme == "Alternative" & pooled$Model == m, ]
    data.frame(Model = m, OriginalLogLoss = a$LogLoss, AlternativeLogLoss = b$LogLoss,
               DeltaLogLoss = b$LogLoss - a$LogLoss,
               PercentLogLossChange = 100 * (b$LogLoss - a$LogLoss) / a$LogLoss,
               OriginalBrier = a$Brier, AlternativeBrier = b$Brier, DeltaBrier = b$Brier - a$Brier,
               OriginalAUC = a$ROC_AUC, AlternativeAUC = b$ROC_AUC, DeltaAUC = b$ROC_AUC - a$ROC_AUC,
               OriginalAP = a$AveragePrecision, AlternativeAP = b$AveragePrecision,
               DeltaAP = b$AveragePrecision - a$AveragePrecision,
               OriginalWithinFoldAUC = a$WithinFoldAUC, AlternativeWithinFoldAUC = b$WithinFoldAUC)
  }))
  cat("\nPooled fixed-specification model performance:\n")
  print(pooled, digits = 6, row.names = FALSE)
  cat("\nSensitivity comparison (alternative minus original):\n")
  print(comparison, digits = 6, row.names = FALSE)
  cat("\nModel fitting diagnostics:\n")
  print(diagnostics, digits = 6, row.names = FALSE)
  # Differences reflect grouping, training composition and calibration-fold
  # allocations. They are descriptive, not causal estimates of leakage bias.
  # The post hoc grouping proxy does not establish independent customer IDs.
  # These fixed specifications were selected on development data, so neither
  # scheme is an independent validation of the hyperparameter selection procedure.
  
  # 14.5 Export supplementary results and figures
  # Do not save these refits as final models or alter any original output files.
  verify_frozen()
  stopifnot(identical(tools::md5sum(supplementary_inputs), input_hashes))
  dir.create("results", showWarnings = FALSE)
  dir.create("figures", showWarnings = FALSE)
  write.csv(predictions, "results/dependence_model_oof.csv", row.names = FALSE)
  write.csv(fold_scores, "results/dependence_model_fold_scores.csv", row.names = FALSE)
  write.csv(pooled, "results/dependence_model_pooled_scores.csv", row.names = FALSE)
  write.csv(comparison, "results/dependence_model_comparison.csv", row.names = FALSE)
  write.csv(diagnostics, "results/dependence_model_diagnostics.csv", row.names = FALSE)
  write.csv(calibration_manifest, "results/dependence_model_calibration_folds.csv", row.names = FALSE)
  
  z <- comparison[match(model_names, comparison$Model), ]
  scheme_colours <- c("steelblue", "purple4")
  png("figures/28_dependence_model_comparison.png", width = 2200, height = 1300, res = 200)
  par(mfrow = c(1, 2), mar = c(7, 4.7, 3, 1), oma = c(0, 0, 2, 0))
  values <- rbind(z$OriginalLogLoss, z$AlternativeLogLoss)
  barplot(values, beside = TRUE, names.arg = unname(labels), las = 2, cex.names = 0.85,
          col = scheme_colours, border = NA, ylim = c(0, max(values) * 1.18),
          ylab = "Pooled log-loss", main = "Probability prediction")
  legend("topleft", c("Original", "Alternative"), fill = scheme_colours, bty = "n", border = NA)
  values <- rbind(z$OriginalAUC, z$AlternativeAUC)
  barplot(values, beside = TRUE, names.arg = unname(labels), las = 2, cex.names = 0.85,
          col = scheme_colours, border = NA, ylim = c(0, 1),
          ylab = "Pooled ROC-AUC", main = "Discrimination")
  abline(h = 0.5, lty = 3, col = "grey40")
  mtext("Fixed-specification development CV sensitivity", outer = TRUE, font = 2, cex = 1.1)
  dev.off()
  
  png("figures/29_dependence_fold_logloss.png", width = 2200, height = 1300, res = 200)
  par(mfrow = c(1, 2), mar = c(7, 4.7, 3, 1), oma = c(0, 0, 2, 0))
  plot_colours <- c("grey40", "steelblue", "darkorange3", "darkgreen", "purple4")
  ymax <- max(fold_scores$LogLoss[fold_scores$Model %in% model_names]) * 1.12
  for (scheme in c("Original", "Alternative")) {
    plot(NULL, xlim = c(0.5, 5.5), ylim = c(0, ymax), xaxt = "n",
         xlab = "", ylab = "Validation log-loss", main = paste(scheme, "grouping"))
    axis(1, at = 1:5, labels = unname(labels), las = 2, cex.axis = 0.85)
    for (j in seq_along(model_names)) {
      m <- model_names[j]
      fs <- fold_scores[fold_scores$Scheme == scheme & fold_scores$Model == m, ]
      ps <- pooled[pooled$Scheme == scheme & pooled$Model == m, ]
      # Fixed horizontal offsets distinguish individual fold scores.
      points(j + (fs$Fold - 3) * 0.065, fs$LogLoss, pch = 16, col = plot_colours[j])
      segments(j - 0.26, ps$LogLoss, j + 0.26, ps$LogLoss, lwd = 2, col = plot_colours[j])
    }
    legend("topleft", c("Individual validation folds", "Pooled row-weighted loss"),
           pch = c(16, NA), lty = c(NA, 1), bty = "n", cex = 0.8)
  }
  mtext("Variation in log-loss across development folds", outer = TRUE, font = 2, cex = 1.1)
  dev.off()
  
  verify_frozen()
  stopifnot(identical(tools::md5sum(supplementary_inputs), input_hashes))
  cat("\nOOF prediction records:", nrow(predictions), "| fold score records:", nrow(fold_scores), "\n")
  cat("Pooled score records:", nrow(pooled), "| comparison records:", nrow(comparison), "\n")
  cat("Diagnostic records:", nrow(diagnostics), "| calibration manifest records:", nrow(calibration_manifest), "\n")
  cat("Frozen inputs unchanged. No protected test predictions or outcomes analysed.\n")
  cat("Stage B complete. No new final models saved or original results overwritten.\n")
  cat("Elapsed minutes:", round(as.numeric(difftime(Sys.time(), analysis_start, units = "mins")), 2), "\n")
})
