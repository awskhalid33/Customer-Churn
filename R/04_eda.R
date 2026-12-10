# MAST6100 Individual Project
# Predicting Customer Churn
# Section 4: Exploratory data analysis
# R version 4.5.2

data_file <- "data/raw/Customer Churn.csv"

stopifnot(unname(tools::md5sum(data_file)) ==
            "e5362c3e5787dadd4e21eb606509bc03")

raw_data <- read.csv(data_file, check.names = FALSE)
holdout <- read.csv("data/splits/holdout.csv")
cv_manifest <- read.csv("data/splits/cv_folds.csv")

stopifnot(identical(holdout$row_id, seq_len(nrow(raw_data))))

# Retain development observations only.

dev_index <- which(holdout$partition == "Development")

stopifnot(identical(dev_index, cv_manifest$row_id))

dev <- raw_data[dev_index, ]
rm(raw_data)

# Remove redundant and potentially problematic predictors
# according to the decisions made during the structural audit.

dev <- dev[, !names(dev) %in%
             c("Age", "Status", "Customer Value")]

# Shorter variable names simplify subsequent model formulae.

names(dev) <- c("CallFailure", "Complaints", "SubscriptionLength",
                "ChargeAmount", "SecondsOfUse", "FrequencyOfUse",
                "FrequencyOfSMS", "DistinctCalledNumbers",
                "AgeGroup", "TariffPlan", "Churn")

stopifnot(nrow(dev) == 2523,
          ncol(dev) == 11,
          sum(dev$Churn) == 395,
          !anyNA(dev))

quantitative <- c("CallFailure", "SubscriptionLength",
                  "SecondsOfUse", "FrequencyOfUse",
                  "FrequencyOfSMS", "DistinctCalledNumbers")

categorical <- c("Complaints", "ChargeAmount",
                 "AgeGroup", "TariffPlan")

dir.create("figures", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)

# 4.1 Response distribution

table(dev$Churn)
prop.table(table(dev$Churn))

prevalence <- mean(dev$Churn)
prevalence

# The majority-class classifier provides a simple accuracy
# benchmark, but identifies no churned customers.

majority_accuracy <- mean(dev$Churn == 0)
majority_accuracy

table(dev$Churn) / sum(dev$Churn)

png("figures/01_churn_distribution.png",
    width = 1600, height = 1200, res = 200)

barplot(table(dev$Churn),
        names.arg = c("Non-churn", "Churn"),
        col = c("steelblue", "darkorange"),
        ylab = "Number of observations",
        main = "Distribution of customer churn",
        ylim = c(0, 2400))

dev.off()

# 4.2 Quantitative predictor summaries

# The median and IQR supplement the mean and standard
# deviation when distributions are asymmetric.

describe <- function(x) {
  
  s <- sd(x)
  skewness <- if (s > 0) {
    mean((x - mean(x))^3) / mean((x - mean(x))^2)^(3/2)
  } else {
    NA_real_
  }
  
  c(Minimum = min(x),
    Q1 = unname(quantile(x, 0.25)),
    Median = median(x),
    Mean = mean(x),
    Q3 = unname(quantile(x, 0.75)),
    Maximum = max(x),
    SD = s,
    IQR = IQR(x),
    Skewness = skewness,
    Zeros = sum(x == 0),
    ZeroPercentage = 100 * mean(x == 0))
}

numeric_summary <- t(sapply(dev[, quantitative], describe))

print(round(numeric_summary, 3))

write.csv(numeric_summary,
          "results/eda_quantitative_summary.csv")

# Histograms reveal distributional shape and concentrations
# of observations that may not be evident from summaries.

png("figures/02_predictor_histograms.png",
    width = 2400, height = 1600, res = 200)

par(mfrow = c(2, 3), mar = c(4, 4, 3, 1))

for (v in quantitative) {
  
  hist(dev[[v]], breaks = 30,
       main = v, xlab = v,
       col = "steelblue", border = "white")
}

dev.off()

# 4.3 Categorical and ordinal predictors

category_results <- lapply(categorical, function(v) {
  
  tab <- table(dev[[v]], dev$Churn)
  
  data.frame(
    Variable = v,
    Level = rownames(tab),
    NonChurn = as.integer(tab[, "0"]),
    Churn = as.integer(tab[, "1"]),
    Total = rowSums(tab),
    ChurnRate = tab[, "1"] / rowSums(tab),
    row.names = NULL)
})

category_summary <- do.call(rbind, category_results)

print(category_summary)

write.csv(category_summary,
          "results/eda_categorical_summary.csv",
          row.names = FALSE)

# Unadjusted churn rates are descriptive associations rather
# than causal effects. Rates based on small groups are unstable.

png("figures/03_categorical_churn_rates.png",
    width = 2000, height = 1600, res = 200)

par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))

for (v in categorical) {
  
  tab <- table(dev[[v]], dev$Churn)
  
  rates <- tab[, "1"] / rowSums(tab)
  
  barplot(rates,
          names.arg = rownames(tab),
          main = v,
          xlab = "Recorded category",
          ylab = "Observed churn proportion",
          col = "steelblue",
          ylim = c(0, 1))
  
  abline(h = prevalence, col = "darkorange",
         lty = 2, lwd = 2)
}

dev.off()

# 4.4 Quantitative predictors by churn outcome

conditional_summary <- do.call(rbind,
                               lapply(quantitative, function(v) {
                                 
                                 do.call(rbind, lapply(0:1, function(y) {
                                   
                                   x <- dev[[v]][dev$Churn == y]
                                   
                                   data.frame(
                                     Variable = v,
                                     Churn = y,
                                     N = length(x),
                                     Mean = mean(x),
                                     SD = sd(x),
                                     Median = median(x),
                                     IQR = IQR(x),
                                     ZeroPercentage = 100 * mean(x == 0))
                                 }))
                               }))

print(conditional_summary, digits = 4)

write.csv(conditional_summary,
          "results/eda_conditional_summary.csv",
          row.names = FALSE)

png("figures/04_conditional_boxplots.png",
    width = 2400, height = 1600, res = 200)

par(mfrow = c(2, 3), mar = c(4, 4, 3, 1))

for (v in quantitative) {
  
  boxplot(dev[[v]] ~ dev$Churn,
          names = c("Non-churn", "Churn"),
          main = v,
          ylab = v,
          col = c("steelblue", "darkorange"))
}

dev.off()

# Inspect observations beyond the usual boxplot fences.
# Extreme values are not necessarily recording errors.

outlier_summary <- data.frame(
  Variable = quantitative,
  OutsideFences = sapply(dev[, quantitative],
                         function(x) length(boxplot.stats(x)$out)),
  row.names = NULL)

outlier_summary$Percentage <-
  100 * outlier_summary$OutsideFences / nrow(dev)

print(outlier_summary)

# ------------------------------------------------------------
# 4.5 Correlation structure
# ------------------------------------------------------------

# Pearson correlation measures linear association.
# Spearman correlation measures monotonic association.

pearson_cor <- cor(dev[, quantitative], method = "pearson")
spearman_cor <- cor(dev[, quantitative], method = "spearman")

print(round(pearson_cor, 3))
print(round(spearman_cor, 3))

write.csv(pearson_cor, "results/eda_pearson.csv")
write.csv(spearman_cor, "results/eda_spearman.csv")

# Identify strongly correlated predictor pairs for inspection.
# The threshold is descriptive, not an automatic exclusion rule.

strong_pairs <- which(
  abs(pearson_cor) >= 0.7 & upper.tri(pearson_cor),
  arr.ind = TRUE)

strong_correlations <- data.frame(
  Variable1 = rownames(pearson_cor)[strong_pairs[, 1]],
  Variable2 = colnames(pearson_cor)[strong_pairs[, 2]],
  Correlation = pearson_cor[strong_pairs])

print(strong_correlations)

png("figures/05_pearson_correlation.png",
    width = 1800, height = 1800, res = 200)

par(mar = c(10, 10, 4, 2))

p <- length(quantitative)

image(seq_len(p), seq_len(p),
      pearson_cor[, p:1],
      col = colorRampPalette(
        c("firebrick", "white", "steelblue"))(101),
      zlim = c(-1, 1),
      axes = FALSE, xlab = "", ylab = "",
      main = "Pearson correlation matrix")

axis(1, at = seq_len(p), labels = quantitative,
     las = 2, cex.axis = 0.8)

axis(2, at = seq_len(p), labels = rev(quantitative),
     las = 2, cex.axis = 0.8)

for (i in seq_len(p)) {
  for (j in seq_len(p)) {
    
    text(i, j, round(pearson_cor[i, p + 1 - j], 2),
         cex = 0.9)
  }
}

box()
dev.off()

# Scatterplot matrix for visual inspection of dependence
# and separation between the response classes.

png("figures/06_scatterplot_matrix.png",
    width = 2400, height = 2400, res = 200)

pairs(dev[, quantitative],
      col = adjustcolor(
        ifelse(dev$Churn == 1, "darkorange", "steelblue"),
        alpha.f = 0.4),
      pch = 16, cex = 0.4,
      main = "Relationships between quantitative predictors")

dev.off()


# Display the saved figures in the RStudio Plots pane.

display_figures <- function() {
  
  figure_files <- list.files("figures",
                             pattern = "\\.png$",
                             full.names = TRUE)
  
  for (f in figure_files) {
    
    img <- png::readPNG(f)
    
    grid::grid.newpage()
    grid::grid.raster(img, interpolate = TRUE)
  }
}

display_figures()

# End of initial exploratory analysis

cat("\nExploratory analysis completed.\n")
cat("Development observations:", nrow(dev), "\n")
cat("Predictors:", ncol(dev) - 1, "\n")
cat("Churn prevalence:", round(100 * prevalence, 3), "%\n")



