# MAST6100 Individual Project
# Predicting Customer Churn
# Section 8: Supplementary GLM analysis
# R version 4.5.2

source("R/05_model_functions.R")

project <- load_development()
dev <- project$data
folds <- project$folds

packages <- c("glmnet", "brglm2", "hnp")
stopifnot(all(vapply(packages, requireNamespace, logical(1), quietly = TRUE)))

print(sapply(packages, function(p) as.character(packageVersion(p))))

# Verified package versions: glmnet 5.2, brglm2 1.1.1 and hnp 1.2.7.


dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

lambda_grid <- 10^seq(0, -5, length.out = 31)
transformations <- c("raw", "log")

# 8.1 Additional predictors for sensitivity analysis

# Only development rows are extracted. Preserve the original primary-profile
# groups even when additional predictors distinguish members of those groups.
raw_data <- read.csv("data/raw/Customer Churn.csv", check.names = FALSE)
extra <- raw_data[folds$row_id, c("Status", "Customer Value")]
stopifnot(identical(raw_data$Churn[folds$row_id], dev$Churn),
          all(extra$Status %in% 1:2),
          all(is.finite(extra[["Customer Value"]])))

dev$Status2 <- as.integer(extra$Status == 2)
dev$CustomerValue <- extra[["Customer Value"]]
rm(raw_data, extra)

predictor_sets <- list(Primary = character(0),
                       PlusStatus = "Status2",
                       PlusValue = "CustomerValue",
                       PlusBoth = c("Status2", "CustomerValue"))

# Use the original encoding and training-only scaling. Customer Value is
# standardised separately and remains on its raw scale in both specifications.
fit_extra_prep <- function(train, transformation, extras) {
  prep <- fit_preprocessor(train, transformation)
  value_mean <- mean(train$CustomerValue)
  value_sd <- sd(train$CustomerValue)
  if (value_sd == 0) value_sd <- 1
  list(primary = prep, extras = extras, value_mean = value_mean,
       value_sd = value_sd)
}

apply_extra_prep <- function(d, prep) {
  x <- apply_preprocessor(d, prep$primary)
  if ("Status2" %in% prep$extras) {
    x <- cbind(x, Status2 = d$Status2)
  }
  if ("CustomerValue" %in% prep$extras) {
    x <- cbind(x, CustomerValue = (d$CustomerValue - prep$value_mean) / prep$value_sd)
  }
  stopifnot(all(is.finite(x)))
  x
}

fit_ridge_extra <- function(train, transformation, extras, lambda) {
  prep <- fit_extra_prep(train, transformation, extras)
  x <- apply_extra_prep(train, prep)
  model <- glmnet::glmnet(x = x, y = train$Churn, family = "binomial",
                          alpha = 0, lambda = lambda, standardize = FALSE, intercept = TRUE,
                          control = list(thresh = 1e-9, maxit = 100000))
  stopifnot(model$jerr == 0, length(model$lambda) == length(lambda))
  list(model = model, prep = prep)
}

predict_ridge_extra <- function(fit, d, lambda) {
  p <- predict(fit$model, newx = apply_extra_prep(d, fit$prep),
               s = lambda, type = "response")
  stopifnot(all(is.finite(p)), all(p >= 0 & p <= 1))
  p
}

# Tune each transformation separately, then compare the two minima.
# Validation probabilities are pooled to account for unequal fold sizes.
tune_extra <- function(d, group, assignment, extras) {
  stopifnot(length(assignment) == nrow(d), !anyNA(assignment))
  results <- lapply(transformations, function(tr) {
    predictions <- matrix(NA_real_, nrow(d), length(lambda_grid))
    for (j in sort(unique(assignment))) {
      a <- which(assignment != j)
      b <- which(assignment == j)
      stopifnot(length(intersect(group[a], group[b])) == 0)
      fit <- fit_ridge_extra(d[a, ], tr, extras, lambda_grid)
      predictions[b, ] <- predict_ridge_extra(fit, d[b, ], lambda_grid)
    }
    stopifnot(!anyNA(predictions))
    data.frame(Transformation = tr, Lambda = lambda_grid,
               LogLoss = apply(predictions, 2, function(p) log_loss(d$Churn, p)))
  })
  results <- do.call(rbind, results)
  results <- results[order(results$LogLoss, -results$Lambda,
                           results$Transformation), ]
  rownames(results) <- NULL
  results
}

# 8.2 Fixed-transformation ordinary logistic regression

fit_ordinary <- function(train, transformation) {
  prep <- fit_preprocessor(train, transformation)
  d <- data.frame(Churn = train$Churn, apply_preprocessor(train, prep))
  warnings <- character(0)
  model <- withCallingHandlers(
    glm(Churn ~ ., family = binomial(), data = d,
        control = glm.control(maxit = 100)),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  list(model = model, prep = prep, warnings = unique(warnings))
}

predict_ordinary <- function(fit, valid) {
  as.numeric(predict(fit$model,
                     newdata = as.data.frame(apply_preprocessor(valid, fit$prep)),
                     type = "response"))
}

# 8.3 Outer validation of the two-by-two comparison and predictor sensitivity

original <- read.csv("results/glm_oof_predictions.csv")
stopifnot(identical(original$RowID, folds$row_id),
          identical(original$GroupID, folds$group_id),
          identical(original$Fold, folds$outer_fold),
          identical(original$Churn, dev$Churn))

names_models <- c("MLE_Raw", "MLE_Log", "Ridge_Raw", "Ridge_Log",
                  "Ridge_Primary", "Ridge_PlusStatus", "Ridge_PlusValue", "Ridge_PlusBoth")
oof <- original[, c("RowID", "GroupID", "Fold", "Churn", "Baseline")]
for (m in names_models) oof[[m]] <- NA_real_
selected <- list()
outer_scores <- list()
ordinary_diagnostics <- list()

for (o in sort(unique(folds$outer_fold))) {
  cat("\nOuter fold", o, "\n")
  a <- which(folds$outer_fold != o)
  b <- which(folds$outer_fold == o)
  train <- dev[a, ]
  valid <- dev[b, ]
  group <- folds$group_id[a]
  inner <- folds[[paste0("inner_for_outer_", o)]]
  stopifnot(length(intersect(group, folds$group_id[b])) == 0,
            all(is.na(inner[b])), !anyNA(inner[a]),
            isTRUE(all.equal(oof$Baseline[b], rep(mean(train$Churn), length(b)))))
  
  for (tr in transformations) {
    fit <- fit_ordinary(train, tr)
    m <- if (tr == "raw") "MLE_Raw" else "MLE_Log"
    oof[[m]][b] <- predict_ordinary(fit, valid)
    ordinary_diagnostics[[length(ordinary_diagnostics) + 1L]] <- data.frame(
      Fold = o, Transformation = tr, Converged = fit$model$converged,
      Iterations = fit$model$iter,
      MaxAbsCoefficient = max(abs(coef(fit$model)), na.rm = TRUE),
      Warnings = paste(fit$warnings, collapse = "; "))
  }
  
  for (s in names(predictor_sets)) {
    extras <- predictor_sets[[s]]
    tuning <- tune_extra(train, group, inner[a], extras)
    best <- tuning[1, ]
    selected[[length(selected) + 1L]] <- data.frame(Fold = o,
                                                    PredictorSet = s, Choice = "Joint", best)
    
    # Separately tuned ridge models isolate transformation effects.
    # The primary joint choice reproduces the original GLM selection rule.
    if (s == "Primary") {
      for (tr in transformations) {
        choice <- tuning[tuning$Transformation == tr, ][1, ]
        selected[[length(selected) + 1L]] <- data.frame(Fold = o,
                                                        PredictorSet = s, Choice = tr, choice)
        fit <- fit_ridge_extra(train, tr, extras, choice$Lambda)
        m <- if (tr == "raw") "Ridge_Raw" else "Ridge_Log"
        oof[[m]][b] <- as.numeric(predict_ridge_extra(fit, valid, choice$Lambda))
      }
      m <- if (best$Transformation == "raw") "Ridge_Raw" else "Ridge_Log"
      oof$Ridge_Primary[b] <- oof[[m]][b]
    } else {
      fit <- fit_ridge_extra(train, best$Transformation, extras, best$Lambda)
      oof[[paste0("Ridge_", s)]][b] <- as.numeric(
        predict_ridge_extra(fit, valid, best$Lambda))
    }
  }
  
  outer_scores[[o]] <- do.call(rbind, lapply(names_models, function(m) {
    data.frame(Fold = o, Model = m, as.list(score_probabilities(
      valid$Churn, oof[[m]][b], mean(train$Churn))))
  }))
  print(outer_scores[[o]][, c("Model", "LogLoss", "Brier", "ROC_AUC")], row.names = FALSE)
}

stopifnot(!anyNA(oof), all(vapply(oof[names_models], function(p) {
  all(is.finite(p) & p >= 0 & p <= 1)
}, logical(1))))

# Verify reproduction of the existing GLM predictions. CSV round-off is allowed.
cat("\nMaximum differences from original predictions:\n")
print(c(MLE = max(abs(oof$MLE_Raw - original$MLE)),
        Ridge = max(abs(oof$Ridge_Primary - original$Ridge))))
stopifnot(isTRUE(all.equal(oof$MLE_Raw, original$MLE, tolerance = 1e-8)),
          isTRUE(all.equal(oof$Ridge_Primary, original$Ridge, tolerance = 1e-8)))

# Maximum absolute differences are 4.996004e-16 (MLE) and 5.551115e-16
# (ridge), confirming reproduction of the original predictions to rounding precision.


comparison <- do.call(rbind, lapply(names_models, function(m) {
  data.frame(Model = m, as.list(score_probabilities(
    oof$Churn, oof[[m]], oof$Baseline)))
}))

factorial <- comparison[match(names_models[1:4], comparison$Model), ]
sensitivity <- comparison[match(names_models[5:8], comparison$Model), ]
sensitivity$DeltaLogLoss <- sensitivity$LogLoss - sensitivity$LogLoss[1]
sensitivity$DeltaBrier <- sensitivity$Brier - sensitivity$Brier[1]

cat("\nTransformation and regularisation comparison:\n")
print(factorial, digits = 6, row.names = FALSE)

# Log transformation lowers pooled log-loss from 0.223743 to 0.222264
# under MLE and from 0.223869 to 0.222346 under ridge. With transformation
# fixed, the penalty has little effect on probability accuracy.
# Ordinary log-scale GLM has slightly lower log-loss than log-scale ridge,
# whereas ridge has a marginally lower Brier score and higher AUC.
# Sensitivity increases from 44.30% to 59.75% for ordinary GLM after transformation.
# Ridge remains the primary predictive GLM because regularisation provides
# finite estimates under separation, not because its log-loss is superior.

cat("\nExcluded predictor sensitivity analysis:\n")
print(sensitivity, digits = 6, row.names = FALSE)

# Status and Customer Value individually reduce log-loss to 0.219470 and
# 0.218285; including both gives 0.216824, about 2.48% below the primary model.
# Both together reduce Brier score from 0.0685424 to 0.0675759 and increase
# ROC-AUC from 0.934300 to 0.938439. All extended models have lower sensitivity
# at the common 0.5 threshold. These modest gains do not resolve the uncertainty
# about predictor definitions or availability at the prediction date.

cat("\nSelected specifications:\n")
print(do.call(rbind, selected), row.names = FALSE)

# The log transformation is selected in every joint tuning procedure
# for all four predictor sets.

cat("\nOrdinary GLM diagnostics:\n")
print(do.call(rbind, ordinary_diagnostics), row.names = FALSE)

# All ten ordinary GLMs report convergence after 16 iterations, with large
# absolute coefficients (14.72 to 15.50). Transformation alone does not
# resolve separation; numerical convergence is not evidence of finite MLEs.


write.csv(oof, "results/glm_supp_oof.csv", row.names = FALSE)
write.csv(factorial, "results/glm_supp_factorial.csv", row.names = FALSE)
write.csv(sensitivity, "results/glm_supp_sensitivity.csv", row.names = FALSE)
write.csv(do.call(rbind, selected), "results/glm_supp_selected.csv", row.names = FALSE)
write.csv(do.call(rbind, outer_scores), "results/glm_supp_outer_scores.csv", row.names = FALSE)
write.csv(do.call(rbind, ordinary_diagnostics), "results/glm_supp_mle_diagnostics.csv", row.names = FALSE)

# Sensitivity specifications are exploratory. A gain in predictive accuracy
# cannot establish whether a variable is available at the intended prediction time.
# The primary ten-predictor specification remains unchanged.

# 8.4 Bias-reduced logistic regression for interpretation

# Mean bias reduction for logistic regression is equivalent to maximising
# l(beta) + 0.5 * log(det(I(beta))), where I is the Fisher information matrix.
# This Jeffreys-prior penalty gives finite estimates under separation
# for a full-rank design, without collapsing age categories.
# Unlike ridge, its purpose here is bias reduction and coefficient inference.
# Use the log specification selected during development.
# Coefficients represent conditional associations, not causal effects.
# Reference: Firth (1993); Kosmidis and Firth (2021).
prep <- fit_preprocessor(dev, transformation = "log")
model_data <- data.frame(Churn = dev$Churn, apply_preprocessor(dev, prep))

fit_bias_reduced <- function(d) {
  fit <- glm(Churn ~ ., data = d, family = binomial(link = "logit"),
             method = brglm2::brglmFit,
             control = brglm2::brglmControl(type = "AS_mean", maxit = 200, epsilon = 1e-8))
  stopifnot(isTRUE(fit$converged), all(is.finite(coef(fit))))
  fit
}

br_fit <- fit_bias_reduced(model_data)
cat("\nMean bias-reduced logistic regression:\n")
print(summary(br_fit))

# Mean bias reduction gives finite estimates and converges in six iterations.
# AgeGroup1 has coefficient -3.18829 despite zero observed churn events in
# this category. The bias-reduced log-scale fit is supplementary, not a
# separately validated predictive model.


# Group bootstrap: resample entire primary predictor groups with replacement.
# The full-development design is fixed so all coefficients refer to the same
# transformed scales. Intervals do not account for model selection uncertainty.
set.seed(8301)
B <- 499L
rows_by_group <- split(seq_len(nrow(model_data)), folds$group_id)
boot_coef <- matrix(NA_real_, B, length(coef(br_fit)),
                    dimnames = list(NULL, names(coef(br_fit))))
failed <- character(0)

for (b in seq_len(B)) {
  sampled <- sample.int(length(rows_by_group), replace = TRUE)
  index <- unlist(rows_by_group[sampled], use.names = FALSE)
  ans <- tryCatch(coef(fit_bias_reduced(model_data[index, ])),
                  error = function(e) e)
  if (inherits(ans, "error")) {
    failed <- c(failed, conditionMessage(ans))
  } else {
    boot_coef[b, ] <- ans[colnames(boot_coef)]
  }
}

ok <- complete.cases(boot_coef)
cat("\nSuccessful grouped bootstrap fits:", sum(ok), "of", B, "\n")
if (length(failed)) print(table(failed))
stopifnot(sum(ok) >= ceiling(0.95 * B))

# All 499 grouped bootstrap fits succeed. Successful numerical fitting
# does not guarantee nominal interval coverage, especially for sparse levels.

ci <- t(apply(boot_coef[ok, , drop = FALSE], 2, quantile,
              probs = c(0.025, 0.975), names = FALSE))

or_table <- data.frame(Term = names(coef(br_fit)),
                       Coefficient = unname(coef(br_fit)),
                       OddsRatio = unname(exp(coef(br_fit))),
                       Lower95 = exp(ci[, 1]), Upper95 = exp(ci[, 2]),
                       row.names = NULL)
# A nonparametric bootstrap cannot generate churn events in Age Group 1.
# Its interval is therefore particularly limited. Report model-based Wald
# intervals as a secondary comparison; these assume conditional independence.
se <- sqrt(diag(vcov(br_fit)))
or_table$ModelBasedLower95 <- unname(exp(coef(br_fit) - qnorm(0.975) * se))
or_table$ModelBasedUpper95 <- unname(exp(coef(br_fit) + qnorm(0.975) * se))
or_table$InferenceCaution <- ifelse(or_table$Term == "AgeGroup1", "Zero observed events",
                                    ifelse(or_table$Term == "AgeGroup5", "Sparse events", ""))
or_table <- or_table[or_table$Term != "(Intercept)", ]
cat("\nAdjusted odds ratios and approximate grouped bootstrap intervals:\n")
print(or_table, digits = 5, row.names = FALSE)

# Complaints has an adjusted odds ratio of 70.61 (grouped bootstrap
# interval 41.85 to 144.96), holding other encoded predictors fixed.
# CallFailure has OR 4.56 (3.58 to 6.10); FrequencyOfUse has OR 0.069
# (0.036 to 0.112). These are effects per SD on the transformed scale.
# SecondsOfUse and DistinctCalledNumbers have positive conditional effects
# despite lower marginal usage among churned customers; correlated predictors
# complicate interpretation of individual coefficients.
# Intervals for SubscriptionLength, TariffPlan2, AgeGroup2 and AgeGroup4
# include one. This is not proof of no association.
# AgeGroup1 OR is 0.0412 with a narrow bootstrap interval (0.0239 to 0.0699),
# but the model-based interval is much wider (0.00247 to 0.68894).
# The bootstrap cannot represent unobserved churn in this group; its interval
# must not be presented as reliable evidence of high precision.

write.csv(or_table, "results/glm_supp_odds_ratios.csv", row.names = FALSE)
write.csv(boot_coef, "results/glm_supp_bootstrap_coefficients.csv", row.names = FALSE)
write.csv(data.frame(Attempts = B, Successful = sum(ok), Failed = sum(!ok)),
          "results/glm_supp_bootstrap_summary.csv", row.names = FALSE)

# Numeric effects refer to one training SD on the corresponding transformed
# or raw scale. Age effects compare against Age Group 3. Odds ratios are not risks.

# Use model-based limits for Age Group 1 because the grouped bootstrap
# cannot reproduce events absent from the observed sample.
# The alternative interval is also approximate and assumes independence.

# Age Group 5 contains only 2 churn events among 123 development observations.
# Its adjusted OR is 0.1039 with a grouped bootstrap interval of 0.0239 to 0.3176.
# Sparse events limit inferential reliability despite the interval excluding one.
# The association should therefore be interpreted cautiously.

png("figures/10_glm_odds_ratios.png", width = 2000, height = 1600, res = 200)

par(mar = c(7, 11, 3, 1))

z <- or_table[nrow(or_table):1, ]
y <- seq_len(nrow(z))

sparse <- z$Term == "AgeGroup1"

lower <- ifelse(sparse, z$ModelBasedLower95, z$Lower95)
upper <- ifelse(sparse, z$ModelBasedUpper95, z$Upper95)

colours <- ifelse(sparse, "darkorange3", "steelblue")

labels <- z$Term
labels[sparse] <- "AgeGroup1*"

ticks <- c(0.002, 0.01, 0.1, 1, 10, 100)

plot(z$OddsRatio, y, log = "x",
     xlim = range(c(lower, upper, ticks)),
     ylim = c(0.5, nrow(z) + 0.5),
     xaxt = "n", yaxt = "n", pch = 19,
     col = colours,
     xlab = "Adjusted odds ratio (log scale)",
     ylab = "",
     main = "Bias-reduced GLM: adjusted odds ratios")

axis(1, at = ticks, labels = ticks)
axis(2, at = y, labels = labels, las = 1, cex.axis = 0.8)

segments(lower, y, upper, y, col = colours, lwd = 2)
abline(v = 1, lty = 2, col = "grey40")

mtext("Blue: approximate 95% grouped bootstrap intervals",
      side = 1, line = 4, cex = 0.75)

mtext("* Orange: model-based Wald interval; zero observed churn events",
      side = 1, line = 5.2, cex = 0.75, col = "darkorange3")

dev.off()

# 8.5 Half-normal envelope

# Simulate independent Bernoulli outcomes under the fitted model and refit
# using the same bias-reduced estimator. The pointwise envelope is diagnostic,
# not a formal acceptance region. It cannot establish independence of customers.
set.seed(8302)
diag_fun <- function(obj) residuals(obj, type = "deviance")
sim_fun <- function(n, obj) rbinom(n, size = 1, prob = fitted(obj))
refit_fun <- function(y) {
  d <- model_data
  d$Churn <- y
  fit_bias_reduced(d)
}

envelope <- hnp::hnp(br_fit, sim = 199, conf = 0.95, newclass = TRUE,
                     diagfun = diag_fun, simfun = sim_fun, fitfun = refit_fun,
                     plot.sim = FALSE, warn = TRUE, how.many.out = TRUE)
stopifnot(length(envelope$residuals) == nrow(dev))

png("figures/11_glm_half_normal.png", width = 1800, height = 1400, res = 200)
plot(envelope, main = "Half-normal plot: bias-reduced GLM",
     xlab = "Expected half-normal scores", ylab = "Absolute deviance residuals")
dev.off()

outside <- sum(envelope$residuals < envelope$lower |
                 envelope$residuals > envelope$upper)
cat("\nHalf-normal envelope: points outside =", outside,
    "of", nrow(dev), "\n")
cat("Percentage outside:", round(100 * outside / nrow(dev), 3), "%\n")

# 22 of 2523 residuals (0.872%) lie outside the pointwise simulated envelope.
# Most points follow the envelope; the upper tail is below its lower bound,
# suggesting fewer extreme residuals than simulated under the fitted model.
# This departure is not a formal goodness-of-fit rejection or acceptance.
# The simulation assumes conditional independence, and in-sample fit does
# not establish out-of-sample predictive performance.

write.csv(data.frame(Expected = envelope$x, Lower = envelope$lower,
                     Median = envelope$median, Upper = envelope$upper,
                     Observed = envelope$residuals),
          "results/glm_supp_hnp.csv", row.names = FALSE)

cat("\nSupplementary GLM analysis completed.\n")
cat("Development observations:", nrow(dev), "\n")
cat("Final test evaluation performed: No\n")
sessionInfo()
