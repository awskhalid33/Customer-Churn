# MAST6100 Individual Project
# Predicting Customer Churn
# Section 13: Exploratory dependence sensitivity (Stage A)
# R version 4.5.2
# Conducted after the protected test evaluation. Only development rows are
# analysed. Original partitions, fitted models and evaluation results stay fixed.
# Row position is a diagnostic grouping proxy, never a predictive feature.

# 13.1 Load and verify the archived development data

lock <- read.csv("results/final_evaluation_lock.csv", stringsAsFactors = FALSE)
inputs <- c("R/05_model_functions.R", "data/raw/Customer Churn.csv",
            "data/splits/holdout.csv", "data/splits/cv_folds.csv")
stopifnot(!anyDuplicated(lock$File), all(inputs %in% lock$File))
verify_inputs <- function() {
  stopifnot(identical(unname(tools::md5sum(inputs)), lock$MD5[match(inputs, lock$File)]))
}
verify_inputs()
source("R/05_model_functions.R")
project <- load_development()
dev <- project$data
folds <- project$folds
id <- folds$row_id
profile <- folds$group_id
outer <- folds$outer_fold
y <- dev$Churn
x <- dev[, setdiff(names(dev), "Churn"), drop = FALSE]
stopifnot(nrow(x) == 2523L, ncol(x) == 10L, sum(y) == 395L,
          !anyDuplicated(id), identical(sort(id), id), all(outer %in% 1:5),
          length(unique(profile)) == 2262L)

# Use the original row indices, not the row numbers after subsetting.
# Both endpoints of every pair must belong to the development partition.
# The exploratory 50-row hypothesis was suggested after the primary analysis.
period <- 50L
position <- (id - 1L) %% period + 1L
pair_indices <- function(lag) {
  b <- match(id + lag, id)
  a <- which(!is.na(b))
  list(a = a, b = b[a])
}

# 13.2 Examine repetition across row offsets

lag_summary <- function(lag) {
  z <- pair_indices(lag)
  a <- z$a
  b <- z$b
  n <- length(a)
  same <- rowSums(as.matrix(x[a, , drop = FALSE]) == as.matrix(x[b, , drop = FALSE]))
  agree <- y[a] == y[b]
  cross <- outer[a] != outer[b]
  expected <- mean(y[a]) * mean(y[b]) + mean(1 - y[a]) * mean(1 - y[b])
  stopifnot(!any(cross & profile[a] == profile[b]))
  data.frame(Lag = lag, Pairs = n, Identical = sum(same == 10),
             ExactlyNine = sum(same == 9), AtLeastNine = sum(same >= 9),
             IdenticalRate = mean(same == 10), NearOrExactRate = mean(same >= 9),
             OutcomeAgreement = mean(agree), ExpectedAgreement = expected,
             Kappa = if (expected < 1) (mean(agree) - expected) / (1 - expected) else NA_real_,
             ChurnChurn = sum(y[a] == 1 & y[b] == 1),
             NonChurnNonChurn = sum(y[a] == 0 & y[b] == 0),
             CrossFoldPairs = sum(cross), CrossFoldAgreementCount = sum(cross & agree),
             CrossFoldAgreement = if (any(cross)) mean(agree[cross]) else NA_real_)
}
lags <- do.call(rbind, lapply(1:200, lag_summary))
stopifnot(all(lags$Pairs > 0), all(lags$AtLeastNine == lags$Identical + lags$ExactlyNine))
cat("Development observations:", nrow(dev), "| churners:", sum(y), "\n")
cat("\nSelected original-row offsets:\n")
print(lags[lags$Lag %in% c(1, 49:51, 99:101, 149:151, 199:200),
           c("Lag", "Pairs", "Identical", "AtLeastNine", "OutcomeAgreement", "ExpectedAgreement",
             "Kappa", "CrossFoldPairs", "CrossFoldAgreement")], digits = 6, row.names = FALSE)
cat("\nHighest near-or-exact profile match rates:\n")
print(head(lags[order(-lags$NearOrExactRate), c("Lag", "Pairs", "Identical", "AtLeastNine",
                                                "NearOrExactRate", "OutcomeAgreement")], 10), row.names = FALSE)

# Nine equal predictors is a descriptive near-match definition, not evidence
# of a common customer. Equality of low-cardinality variables can occur by chance.
# Absolute differences are meaningful for quantitative and ordinal variables;
# categorical codes are compared by equality rather than numerical distance.
quantitative <- c("CallFailure", "SubscriptionLength", "ChargeAmount", "SecondsOfUse",
                  "FrequencyOfUse", "FrequencyOfSMS", "DistinctCalledNumbers")
selected_lags <- c(1, 49:51, 99:101, 149:151, 199:200)
variable_differences <- do.call(rbind, lapply(selected_lags, function(lag) {
  z <- pair_indices(lag)
  do.call(rbind, lapply(names(x), function(v) {
    a <- x[[v]][z$a]
    b <- x[[v]][z$b]
    numerical <- v %in% quantitative
    data.frame(Lag = lag, Predictor = v, Pairs = length(a),
               EqualRate = mean(a == b),
               MedianAbsoluteDifference = if (numerical) median(abs(a - b)) else NA_real_,
               MeanAbsoluteDifference = if (numerical) mean(abs(a - b)) else NA_real_)
  }))
}))
cat("\nPredictor differences at lag 50:\n")
print(variable_differences[variable_differences$Lag == 50, ], digits = 6, row.names = FALSE)

# 13.3 Position groups and overlap with original folds

position_summary <- do.call(rbind, lapply(seq_len(period), function(g) {
  a <- which(position == g)
  data.frame(Position = g, N = length(a), Churn = sum(y[a]), NonChurn = sum(1 - y[a]),
             ChurnRate = mean(y[a]), OriginalFolds = length(unique(outer[a])))
}))
stopifnot(sum(position_summary$N) == nrow(dev), sum(position_summary$Churn) == sum(y))
cat("\nPosition group summary:\n")
print(position_summary, digits = 5, row.names = FALSE)
cat("Zero-churn positions:", sum(position_summary$Churn == 0), "\n")
cat("All-churn positions:", sum(position_summary$NonChurn == 0), "\n")
cat("Positions represented in all five original folds:", sum(position_summary$OriginalFolds == 5), "\n")

# 13.4 Combine position and exact-profile grouping

# Two positions must stay together if any identical retained profile spans them.
# Taking connected components preserves both grouping restrictions transitively.
# Only predictors and original row positions determine these components.
component <- seq_len(period)
profile_positions <- lapply(split(position, profile), function(z) sort(unique(z)))
spanning <- sum(lengths(profile_positions) > 1L)
for (z in profile_positions) {
  linked <- unique(component[z])
  component[component %in% linked] <- min(linked)
}
alt_group <- component[position]
stopifnot(all(vapply(split(alt_group, profile), function(z) length(unique(z)) == 1L, logical(1))),
          all(vapply(split(alt_group, position), function(z) length(unique(z)) == 1L, logical(1))))
group_summary <- do.call(rbind, lapply(sort(unique(alt_group)), function(g) {
  a <- which(alt_group == g)
  data.frame(Group = g, Positions = paste(sort(unique(position[a])), collapse = ";"),
             N = length(a), Churn = sum(y[a]), NonChurn = sum(1 - y[a]),
             OriginalProfiles = length(unique(profile[a])))
}))
cat("\nOriginal profile groups spanning multiple positions:", spanning, "\n")
cat("Alternative connected groups:", nrow(group_summary), "\n")
cat("Largest alternative groups:\n")
print(head(group_summary[order(-group_summary$N), ], 10), row.names = FALSE)

# 13.5 Construct feasible alternative validation folds

# Balance class counts as far as intact groups allow. The largest component
# makes equal churn counts impossible. Search fold assignments using only class
# counts and group sizes, never model predictions or validation performance.
# The same deterministic routine can create training-side calibration folds.
make_dependence_folds <- function(y, group, k, seed, attempts = 250L, min_train_groups = 1L) {
  stopifnot(length(y) == length(group), all(y %in% 0:1), !anyNA(group))
  keys <- sort(unique(group))
  counts <- t(vapply(keys, function(g) c(sum(y[group == g] == 0), sum(y[group == g] == 1)), numeric(2)))
  target <- colSums(counts) / k
  stopifnot(nrow(counts) >= k, all(target > 0))
  weights <- apply(sweep(counts, 2, target, "/"), 1, max)
  set.seed(seed)
  best <- NULL
  best_loss <- Inf
  for (attempt in seq_len(attempts)) {
    order_groups <- order(weights * runif(length(keys), 0.8, 1.2), decreasing = TRUE)
    totals <- matrix(0, nrow = k, ncol = 2)
    assignment <- integer(length(keys))
    for (j in order_groups) {
      delta <- vapply(seq_len(k), function(f) {
        sum(((totals[f, ] + counts[j, ] - target) / target)^2 -
              ((totals[f, ] - target) / target)^2)
      }, numeric(1))
      candidates <- which(abs(delta - min(delta)) < 1e-12)
      f <- candidates[sample.int(length(candidates), 1L)]
      assignment[j] <- f
      totals[f, ] <- totals[f, ] + counts[j, ]
    }
    if (any(totals == 0)) next
    # Every training complement needs enough class-bearing groups to allow
    # the later grouped SVM calibration. This is necessary but not sufficient.
    feasible <- all(vapply(seq_len(k), function(f) {
      all(colSums(counts[assignment != f, , drop = FALSE] > 0) >= min_train_groups)
    }, logical(1)))
    if (!feasible) next
    loss <- sum(sweep(sweep(totals, 2, target, "-"), 2, target, "/")^2)
    if (loss < best_loss) {
      best <- assignment
      best_loss <- loss
    }
  }
  if (is.null(best)) stop("No feasible grouped fold assignment found.")
  out <- best[match(group, keys)]
  stopifnot(identical(sort(unique(out)), seq_len(k)),
            all(table(out, factor(y, levels = 0:1)) > 0),
            all(vapply(split(out, group), function(z) length(unique(z)) == 1L, logical(1))))
  out
}

alternative <- make_dependence_folds(y, alt_group, 5L, seed = 13001L, min_train_groups = 3L)
manifest <- data.frame(RowID = id, OriginalGroup = profile, Position = position,
                       AlternativeGroup = alt_group, OriginalFold = outer, AlternativeFold = alternative)
# Verify actual feasibility of three-fold calibration inside each alternative
# training partition. Store the assignments separately from the original CV.
for (o in 1:5) {
  tr <- which(alternative != o)
  va <- which(alternative == o)
  stopifnot(!length(intersect(alt_group[tr], alt_group[va])),
            !length(intersect(profile[tr], profile[va])), !length(intersect(position[tr], position[va])))
  cal <- make_dependence_folds(y[tr], alt_group[tr], 3L, seed = 13100L + o)
  column <- rep(NA_integer_, length(y))
  column[tr] <- cal
  manifest[[paste0("CalibrationForOuter", o)]] <- column
  stopifnot(all(is.na(column[va])), all(table(cal, factor(y[tr], levels = 0:1)) > 0))
}
fold_summary <- function(assignment, group, scheme) {
  do.call(rbind, lapply(1:5, function(f) {
    a <- which(assignment == f)
    data.frame(Scheme = scheme, Fold = f, N = length(a), NonChurn = sum(1 - y[a]),
               Churn = sum(y[a]), ChurnRate = mean(y[a]), Groups = length(unique(group[a])),
               Positions = length(unique(position[a])))
  }))
}
balance <- rbind(fold_summary(outer, profile, "Original"),
                 fold_summary(alternative, alt_group, "Alternative"))
cat("\nOriginal and alternative outer fold composition:\n")
print(balance, digits = 6, row.names = FALSE)
cat("\nAlternative training-side calibration class counts:\n")
for (o in 1:5) {
  cat("Outer fold", o, "\n")
  print(table(CalibrationFold = manifest[[paste0("CalibrationForOuter", o)]], Churn = y))
}

# 13.6 Export diagnostics and plots, without fitting any models

for (path in c("results", "figures")) dir.create(path, showWarnings = FALSE)
write.csv(lags, "results/dependence_lag_summary.csv", row.names = FALSE)
write.csv(variable_differences, "results/dependence_predictor_differences.csv", row.names = FALSE)
write.csv(position_summary, "results/dependence_position_summary.csv", row.names = FALSE)
write.csv(group_summary, "results/dependence_group_summary.csv", row.names = FALSE)
write.csv(balance, "results/dependence_fold_balance.csv", row.names = FALSE)
write.csv(manifest, "results/dependence_alternative_folds.csv", row.names = FALSE)

png("figures/26_dependence_lag_diagnostics.png", width = 2200, height = 1300, res = 200)
par(mfrow = c(1, 2), mar = c(4.7, 4.7, 3, 1), oma = c(0, 0, 2, 0))
plot(lags$Lag, lags$OutcomeAgreement, type = "l", lwd = 1.5, col = "steelblue",
     ylim = c(0, 1), xlab = "Original row offset", ylab = "Outcome agreement",
     main = "Observed and chance agreement")
abline(v = seq(50, 200, 50), col = "grey70", lty = 3)
lines(lags$Lag, lags$ExpectedAgreement, col = "grey40", lty = 2, lwd = 1.5)
legend("bottomright", c("Observed", "Expected from pair marginals"), col = c("steelblue", "grey40"),
       lty = c(1, 2), lwd = 1.5, bty = "n", cex = 0.85)
plot(lags$Lag, lags$NearOrExactRate, type = "l", lwd = 1.5, col = "purple4",
     ylim = c(0, max(lags$NearOrExactRate) * 1.1), xlab = "Original row offset",
     ylab = "Proportion of pairs", main = "Exact and near-exact profiles")
abline(v = seq(50, 200, 50), col = "grey70", lty = 3)
lines(lags$Lag, lags$IdenticalRate, col = "darkgreen", lwd = 1.5)
legend("topright", c("At least 9 of 10 predictors equal", "All 10 predictors equal"),
       col = c("purple4", "darkgreen"), lty = 1, lwd = 1.5, bty = "n", cex = 0.85)
mtext("Development-only diagnostics of row-order dependence", outer = TRUE, font = 2, cex = 1.1)
dev.off()

png("figures/27_dependence_position_groups.png", width = 2000, height = 1350, res = 200)
par(mar = c(5, 4.7, 3, 1))
cols <- ifelse(position_summary$ChurnRate == 1, "purple4", "steelblue")
barplot(position_summary$ChurnRate, names.arg = position_summary$Position,
        col = cols, border = NA, ylim = c(0, 1.05), las = 2, cex.names = 0.7,
        xlab = "Position within original 50-row cycle", ylab = "Observed churn proportion",
        main = "Development churn prevalence by periodic position")
abline(h = mean(y), col = "darkorange3", lty = 2, lwd = 2)
legend("topleft", "Overall development prevalence", col = "darkorange3", lty = 2, lwd = 2, bty = "n")
dev.off()

verify_inputs()
cat("\nLag records:", nrow(lags), "| predictor-difference records:", nrow(variable_differences), "\n")
cat("Position records:", nrow(position_summary), "| alternative groups:", nrow(group_summary), "\n")
cat("Alternative fold manifest rows:", nrow(manifest), "\n")
cat("Stage A complete. All alternative outer and training-side calibration folds verified.\n")
cat("Archived development input checksums unchanged. No models fitted or protected test rows analysed.\n")
