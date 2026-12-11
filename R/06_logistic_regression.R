# MAST6100 Individual Project
# Predicting Customer Churn
# Section 6: Logistic regression and ridge regularisation
# R version 4.5.2
# glmnet version 5.2

source("R/05_model_functions.R")

project <- load_development()

dev <- project$data
folds <- project$folds

stopifnot(requireNamespace("glmnet", quietly = TRUE))

dir.create("results", showWarnings = FALSE)
dir.create("models", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# A logarithmically spaced grid covers several orders of
# magnitude in regularisation strength.

lambda_grid <- 10^seq(0, -5, length.out = 31)
transformations <- c("raw", "log")

# 6.1 Ordinary logistic regression

fit_mle <- function(train) {
  
  prep <- fit_preprocessor(train, transformation = "raw")
  x <- apply_preprocessor(train, prep)
  
  model_data <- data.frame(Churn = train$Churn, x)
  
  warning_messages <- character(0)
  
  # Retain fitting warnings for diagnostic interpretation.
  
  model <- withCallingHandlers(
    glm(Churn ~ ., data = model_data,
        family = binomial(link = "logit"),
        control = glm.control(maxit = 100)),
    warning = function(w) {
      warning_messages <<- c(warning_messages,
                             conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  
  return(list(model = model,
              prep = prep,
              warnings = unique(warning_messages)))
}

predict_mle <- function(fit, newdata) {
  
  x <- apply_preprocessor(newdata, fit$prep)
  
  p <- predict(fit$model, newdata = as.data.frame(x),
               type = "response")
  
  stopifnot(all(is.finite(p)),
            all(p >= 0 & p <= 1))
  
  return(as.numeric(p))
}

# 6.2 Ridge logistic regression

# Ridge is motivated by the strong correlations between usage
# predictors and the absence of churn events in Age Group 1.
# The L2 penalty limits coefficient magnitude without eliminating predictors.

fit_ridge <- function(train, transformation, lambda) {
  
  prep <- fit_preprocessor(train, transformation)
  x <- apply_preprocessor(train, prep)
  
  # Disable automatic scaling as preprocessing has already
  # been estimated using the relevant training partition.
  
  model <- glmnet::glmnet(
    x = x, y = train$Churn,
    family = "binomial",
    alpha = 0,
    lambda = lambda,
    standardize = FALSE,
    intercept = TRUE,
    control = list(thresh = 1e-9, maxit = 100000))
  
  stopifnot(model$jerr == 0,
            length(model$lambda) == length(lambda))
  
  return(list(model = model, prep = prep))
}

predict_ridge <- function(fit, newdata, lambda) {
  
  x <- apply_preprocessor(newdata, fit$prep)
  
  p <- predict(fit$model, newx = x,
               s = lambda, type = "response")
  
  stopifnot(all(is.finite(p)),
            all(p >= 0 & p <= 1))
  
  return(p)
}

# 6.3 Inner cross-validation

# Compare 62 configurations: 31 penalty values for each of the
# two transformation specifications. Log-loss is minimised because
# the accuracy of predicted churn probabilities is of primary interest.

tune_ridge <- function(d, fold_assignment) {
  
  stopifnot(length(fold_assignment) == nrow(d),
            !anyNA(fold_assignment))
  
  tuning_results <- list()
  
  for (tr in transformations) {
    
    predictions <- matrix(NA_real_, nrow = nrow(d),
                          ncol = length(lambda_grid))
    
    for (j in sort(unique(fold_assignment))) {
      
      train_index <- which(fold_assignment != j)
      valid_index <- which(fold_assignment == j)
      
      train <- d[train_index, ]
      valid <- d[valid_index, ]
      
      fit <- fit_ridge(train, tr, lambda_grid)
      
      p <- predict_ridge(fit, valid, lambda_grid)
      
      stopifnot(identical(dim(p),
                          c(length(valid_index),
                            length(lambda_grid))))
      
      predictions[valid_index, ] <- p
    }
    
    stopifnot(!anyNA(predictions))
    
    # Pool the validation predictions to give equal weight
    # to each observation despite unequal fold sizes.
    
    losses <- apply(predictions, 2, function(p) {
      log_loss(d$Churn, p)
    })
    
    tuning_results[[tr]] <- data.frame(
      Transformation = tr,
      Lambda = lambda_grid,
      LogLoss = losses)
  }
  
  results <- do.call(rbind, tuning_results)
  
  # Prefer stronger regularisation if losses are exactly tied.
  
  results <- results[order(results$LogLoss,
                           -results$Lambda,
                           results$Transformation), ]
  
  rownames(results) <- NULL
  
  return(list(best = results[1, ], results = results))
}

# 6.4 Outer cross-validation

# Each development observation receives one prediction from a model
# fitted without its corresponding outer validation group.

oof <- data.frame(
  RowID = folds$row_id,
  GroupID = folds$group_id,
  Fold = folds$outer_fold,
  Churn = dev$Churn,
  Baseline = NA_real_,
  MLE = NA_real_,
  Ridge = NA_real_)

selected <- list()
tuning_history <- list()
diagnostics <- list()
outer_scores <- list()

for (o in sort(unique(folds$outer_fold))) {
  
  cat("\nOuter fold", o, "\n")
  
  train_index <- which(folds$outer_fold != o)
  valid_index <- which(folds$outer_fold == o)
  
  train <- dev[train_index, ]
  valid <- dev[valid_index, ]
  
  stopifnot(length(intersect(
    folds$group_id[train_index],
    folds$group_id[valid_index])) == 0)
  
  # The constant-probability baseline is estimated from
  # the outer training partition only.
  
  p0 <- mean(train$Churn)
  
  oof$Baseline[valid_index] <- p0
  
  # Ordinary logistic regression benchmark
  
  mle_fit <- fit_mle(train)
  
  p_mle <- predict_mle(mle_fit, valid)
  
  oof$MLE[valid_index] <- p_mle
  
  diagnostics[[o]] <- data.frame(
    Fold = o,
    Converged = mle_fit$model$converged,
    Iterations = mle_fit$model$iter,
    Rank = mle_fit$model$rank,
    MaxAbsCoefficient = max(abs(coef(mle_fit$model)),
                            na.rm = TRUE),
    ExtremeTrainingProbabilities = sum(
      fitted(mle_fit$model) < 1e-8 |
        fitted(mle_fit$model) > 1 - 1e-8),
    Warnings = paste(mle_fit$warnings, collapse = "; "))
  
  print(diagnostics[[o]])
  
  # Ridge tuning excludes the outer validation observations.
  
  inner_fold <- folds[[paste0("inner_for_outer_", o)]]
  
  stopifnot(all(is.na(inner_fold[valid_index])),
            !anyNA(inner_fold[train_index]))
  
  tuning <- tune_ridge(train, inner_fold[train_index])
  
  best <- tuning$best
  
  selected[[o]] <- cbind(Fold = o, best)
  tuning_history[[o]] <- cbind(Fold = o, tuning$results)
  
  print(selected[[o]])
  
  # Refit using the complete outer training partition and
  # the specification selected through inner cross-validation.
  
  ridge_fit <- fit_ridge(train,
                         best$Transformation,
                         best$Lambda)
  
  p_ridge <- as.numeric(predict_ridge(
    ridge_fit, valid, best$Lambda))
  
  oof$Ridge[valid_index] <- p_ridge
  
  predictions <- list(
    Baseline = rep(p0, nrow(valid)),
    MLE = p_mle,
    Ridge = p_ridge)
  
  outer_scores[[o]] <- do.call(rbind,
                               lapply(names(predictions), function(m) {
                                 
                                 scores <- score_probabilities(
                                   valid$Churn, predictions[[m]], p0)
                                 
                                 data.frame(Fold = o, Model = m,
                                            as.list(scores))
                               }))
  
  print(outer_scores[[o]][,
                          c("Model", "LogLoss", "Brier", "ROC_AUC")],
        digits = 5)
}

stopifnot(!anyNA(oof),
          nrow(oof) == 2523,
          !anyDuplicated(oof$RowID))

selected <- do.call(rbind, selected)
tuning_history <- do.call(rbind, tuning_history)
diagnostics <- do.call(rbind, diagnostics)
outer_scores <- do.call(rbind, outer_scores)

cat("\nSelected ridge specifications:\n")
print(selected)

# The log transformation is selected in all five outer training
# partitions. Selected penalties range from 3.1623e-05 to 1.4678e-04,
# indicating a consistent preference for relatively weak regularisation.

cat("\nOrdinary logistic regression diagnostics:\n")
print(diagnostics)

# All five ordinary GLMs report convergence after 16 iterations.
# However, maximum absolute coefficients range from 14.72 to 15.10.
# Between 17 and 22 training probabilities per fold are extremely
# close to zero or one, warranting investigation of separation.

# 6.5 Pooled out-of-fold evaluation

model_names <- c("Baseline", "MLE", "Ridge")

glm_comparison <- do.call(rbind,
                          lapply(model_names, function(m) {
                            
                            scores <- score_probabilities(
                              y = oof$Churn,
                              p = oof[[m]],
                              p_baseline = oof$Baseline)
                            
                            data.frame(Model = m, as.list(scores))
                          }))

cat("\nPooled out-of-fold performance:\n")
print(glm_comparison, digits = 5, row.names = FALSE)

# The baseline achieves 84.34% accuracy but identifies no churned customers.
# Its pooled AUC is 0.48666 rather than 0.5 because the constant
# probability differs slightly between outer training partitions.

# Ridge reduces log-loss from 0.22374 to 0.22235 and the Brier score
# from 0.070468 to 0.068542. The corresponding Brier Skill Scores
# are 46.65% and 48.10% relative to the training-prevalence baseline.

# Both models exhibit strong discrimination. ROC-AUC increases from
# 0.92988 to 0.93430 and average precision from 0.75312 to 0.76568.

# The largest improvement concerns sensitivity, increasing from
# 44.30% to 59.24% at the common threshold of 0.5.
# Balanced accuracy increases from 71.45% to 77.72%.

# Ridge identifies 59 additional churned customers at the cost
# of 51 additional false positives. Precision consequently falls
# from 85.37% to 74.29%, although F1 increases from 0.58333 to 0.65915.

# Ridge has lower log-loss in three of the five outer folds.
# The improvement is therefore not uniform across validation partitions.

# Transformation and estimation method differ between the two models,
# so the improvement cannot be attributed solely to regularisation.
# Statistical significance has not been established.

# Candidate specifications were partly motivated by development-wide EDA.
# Outer CV performance retains this exploratory qualification despite
# transformation and penalty selection being nested within the folds.

write.csv(oof, "results/glm_oof_predictions.csv",
          row.names = FALSE)

write.csv(selected, "results/glm_selected_parameters.csv",
          row.names = FALSE)

write.csv(tuning_history, "results/glm_tuning_history.csv",
          row.names = FALSE)

write.csv(diagnostics, "results/glm_mle_diagnostics.csv",
          row.names = FALSE)

write.csv(outer_scores, "results/glm_outer_scores.csv",
          row.names = FALSE)

write.csv(glm_comparison, "results/glm_cv_comparison.csv",
          row.names = FALSE)

# 6.6 Development-data fitting

# Select the specification for final evaluation using cross-validation
# across the complete development dataset. This tuning score is not
# an independent estimate of generalisation performance.

final_tuning <- tune_ridge(dev, folds$outer_fold)

final_best <- final_tuning$best

cat("\nSelected development-data specification:\n")
print(final_best)

cat("\nTen leading candidate configurations:\n")
print(head(final_tuning$results, 10))

# The selected specification uses log-transformed usage predictors
# and lambda = 0.0001, with a tuning log-loss of 0.2221877.
# The ten leading configurations all use the log transformation.

# Several nearby penalties produce almost identical losses.
# The precise numerical optimum should therefore not be overinterpreted.

final_ridge <- fit_ridge(dev,
                         final_best$Transformation,
                         final_best$Lambda)

final_mle <- fit_mle(dev)

cat("\nFull-development ordinary logistic regression:\n")
print(summary(final_mle$model))
print(final_mle$warnings)

# The AgeGroup1 coefficient is -14.873 with a standard error of 369.989.
# This is consistent with quasi-complete separation, as no churn events
# were observed in this age category during development.
# The Wald p-value of 0.96794 is not reliable evidence of no association.

# Numerical convergence does not establish the existence of finite
# maximum likelihood estimates. Conventional Wald inference is unreliable
# under separation, despite the absence of fitting warnings.

# Complaints has a large positive conditional coefficient (4.37063),
# consistent with the strong marginal association identified during EDA.
# The association does not establish that complaints cause churn.

# SecondsOfUse has a positive conditional coefficient, whereas its
# marginal association with churn is negative. This may reflect the
# strong dependence between call duration and frequency of use.
# Individual usage coefficients require cautious interpretation.

# Residual deviance decreases from 2189.6 to 1107.4.
# This indicates improved in-sample fit relative to the intercept-only
# model, rather than independent evidence of predictive performance.

cat("\nRidge coefficient estimates:\n")

ridge_coefficients <- as.matrix(
  coef(final_ridge$model, s = final_best$Lambda))

print(round(ridge_coefficients, 5))

# The ridge AgeGroup1 coefficient is -2.79161, considerably more
# moderate than the corresponding ordinary GLM estimate.
# Penalisation provides finite estimates despite separation.

# Complaints retains a large positive coefficient (4.23467).
# Holding the other encoded predictors fixed, the fitted odds ratio
# is approximately exp(4.23467) = 69.04.

# Penalised coefficients are biased by construction and conventional
# maximum likelihood standard errors cannot be applied directly.

# Quantitative coefficients represent changes per training standard
# deviation on the corresponding raw or transformed predictor scale.
# Binary indicator coefficients represent changes from 0 to 1.

# Direct comparisons of raw and log-transformed usage coefficients
# are inappropriate because the predictor scales differ.

write.csv(ridge_coefficients,
          "results/glm_ridge_coefficients.csv")

write.csv(final_tuning$results,
          "results/glm_final_tuning.csv",
          row.names = FALSE)

# Save each fitted model together with its preprocessing parameters.
# The protected test observations remain unevaluated.

saveRDS(list(
  ridge = final_ridge,
  ridge_specification = final_best,
  mle = final_mle,
  baseline_probability = mean(dev$Churn)),
  "models/glm_models.rds")

# 6.7 Regularisation tuning curve

png("figures/07_ridge_tuning.png",
    width = 1800, height = 1300, res = 200)

plot(NULL,
     xlim = range(log10(lambda_grid)),
     ylim = range(final_tuning$results$LogLoss),
     xlab = expression(log[10](lambda)),
     ylab = "Cross-validated log-loss",
     main = "Ridge logistic regression tuning")

plot_colours <- c(raw = "steelblue", log = "darkorange")

for (tr in transformations) {
  
  z <- final_tuning$results[
    final_tuning$results$Transformation == tr, ]
  
  z <- z[order(z$Lambda), ]
  
  lines(log10(z$Lambda), z$LogLoss,
        type = "b", pch = 16, cex = 0.6,
        lwd = 2, col = plot_colours[tr])
}

abline(v = log10(final_best$Lambda),
       lty = 2, col = "grey40")

legend("topright", legend = c("Raw", "Log-transformed"),
       col = plot_colours, lwd = 2,
       pch = 16, bty = "n")

dev.off()

# Ridge is retained as the primary GLM comparator on the basis of
# lower pooled log-loss and Brier score, improved churn detection
# and greater coefficient stability.

# The ordinary GLM is retained as a conventional benchmark.
# Both models will be evaluated on the same protected test partition
# after all modelling and selection decisions have been finalised.

cat("\nLogistic regression analysis completed.\n")
cat("Development observations:", nrow(dev), "\n")
cat("Final test evaluation performed: No\n")

sessionInfo()