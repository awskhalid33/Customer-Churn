# MAST6100 Individual Project
# Section 15: Reproducible report figure from archived development results
# Base R only. No fitting, tuning, test outcomes or frozen-input changes.

fold_path <- "results/dependence_model_fold_scores.csv"
pooled_path <- "results/dependence_model_comparison.csv"
inputs <- c(fold_path, pooled_path)
stopifnot(all(file.exists(inputs)))
checksums <- tools::md5sum(inputs)
fold <- read.csv(fold_path, stringsAsFactors = FALSE)
pooled <- read.csv(pooled_path, stringsAsFactors = FALSE)
models <- c("Baseline", "MLE", "Ridge", "SVM", "RF", "DNN")
labels <- c("Prevalence", "Ordinary GLM", "Ridge", "SVM", "RF", "DNN")
schemes <- c("Original", "Alternative")
stopifnot(nrow(fold) == 60L, nrow(pooled) == 6L,
          setequal(pooled$Model, models), !anyDuplicated(pooled$Model),
          setequal(fold$Model, models), setequal(fold$Scheme, schemes),
          all(is.finite(fold$LogLoss)), all(fold$LogLoss > 0))
pooled <- pooled[match(models, pooled$Model), ]
for (m in models) for (s in schemes) {
  z <- fold[fold$Model == m & fold$Scheme == s, ]
  stopifnot(nrow(z) == 5L, setequal(z$Fold, 1:5), sum(z$N) == 2523L,
            abs(weighted.mean(z$LogLoss, z$N) -
                  pooled[pooled$Model == m, paste0(s, "LogLoss")]) < 1e-10)
}

# The two rows for each model show the five fold losses, their range and
# the row-weighted pooled loss. Ranges are descriptive, not confidence intervals.
# Write a vector graphic directly so that the layout and labels do not depend
# on the graphics device or the operating system's default plotting theme.
ink <- "#183646"; muted <- "#45596A"; teal <- "#006D77"; purple <- "#743E86"
left <- 550; right <- 1360
xp <- function(v) left + (log(v) - log(0.08)) / (log(2.6) - log(0.08)) * (right - left)
fmt <- function(x) sprintf("%.2f", x)
svg <- c('<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="690" viewBox="0 0 1400 690">',
         '<rect width="1400" height="690" fill="white"/>')
add <- function(s) svg <<- c(svg, s)
text_svg <- function(x, y, label, size = 22, colour = ink, weight = "normal", anchor = "start") {
  add(sprintf('<text x="%s" y="%s" font-family="Arial, sans-serif" font-size="%s" fill="%s" font-weight="%s" text-anchor="%s">%s</text>',
              fmt(x), fmt(y), size, colour, weight, anchor, label))
}
line_svg <- function(x1, y1, x2, y2, colour, width = 1, opacity = 1) {
  add(sprintf('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="%s" opacity="%s"/>',
              fmt(x1), fmt(y1), fmt(x2), fmt(y2), colour, width, opacity))
}
circle_svg <- function(x, y, colour, radius = 5) {
  add(sprintf('<circle cx="%s" cy="%s" r="%s" fill="%s"/>', fmt(x), fmt(y), radius, colour))
}
diamond_svg <- function(x, y, colour, radius = 9) {
  pts <- paste(paste(fmt(c(x, x + radius, x, x - radius)),
                     fmt(c(y - radius, y, y + radius, y)), sep = ","), collapse = " ")
  add(sprintf('<polygon points="%s" fill="%s" stroke="white" stroke-width="1.5"/>', pts, colour))
}
text_svg(20, 38, "Churn probability errors under two grouping rules", 31, ink, "bold")
text_svg(20, 73, "Fixed settings; five development folds. Lower log-loss is better.", 22, muted)
text_svg(20, 119, "Model", 23, ink, "bold")
text_svg(270, 119, "Original", 23, teal, "bold", "middle")
text_svg(420, 119, "Alternative", 23, purple, "bold", "middle")
circle_svg(575, 111, muted, 5); text_svg(589, 119, "One fold", 20, muted)
diamond_svg(735, 111, muted, 8); text_svg(750, 119, "Pooled loss", 20, muted)
text_svg(1360, 119, "Log-loss (log scale)", 20, muted, anchor = "end")
line_svg(20, 132, 1380, 132, "#9BAAB0", 1.4)
for (tick in c(.1, .15, .25, .4, .6, 1, 1.5, 2.5)) {
  x <- xp(tick); line_svg(x, 133, x, 586, "#D7DFE2")
  text_svg(x, 613, as.character(tick), 20, muted, anchor = "middle")
}
for (i in seq_along(models)) {
  y <- 170 + (i - 1) * 75
  text_svg(20, y + 7, labels[i], 23, ink, if (i == 1) "normal" else "bold")
  for (j in seq_along(schemes)) {
    s <- schemes[j]; colour <- c(teal, purple)[j]
    value <- pooled[i, paste0(s, "LogLoss")]
    best <- which.min(pooled[-1, paste0(s, "LogLoss")]) + 1L
    text_svg(c(270, 420)[j], y + 7, sprintf("%.4f", value), 23, colour,
             if (i == best) "bold" else "normal", "middle")
    v <- fold$LogLoss[fold$Model == models[i] & fold$Scheme == s]
    yy <- y + c(-13, 13)[j]
    line_svg(xp(min(v)), yy, xp(max(v)), yy, colour, 2.2, .45)
    for (v_i in v) circle_svg(xp(v_i), yy, colour, 5.5)
    diamond_svg(xp(value), yy, colour)
  }
  line_svg(20, y + 41, 1380, y + 41, "#D7DFE2")
}
text_svg(20, 653, "Original: exact profiles. Alternative: exact profiles and matching 50-row positions.", 21, muted)
text_svg(20, 678, "Lines span fold minima and maxima, not confidence intervals. Some fold points overlap.", 18, muted)
add('</svg>')
dir.create("figures", showWarnings = FALSE)
writeLines(svg, "figures/30_report_grouped_validation.svg", useBytes = TRUE)
stopifnot(identical(checksums, tools::md5sum(inputs)))
cat("Figure 30 saved: figures/30_report_grouped_validation.svg\n")
cat("All 12 pooled losses reconciled with the 60 fold scores; input checksums unchanged.\n")
