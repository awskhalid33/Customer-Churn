# MAST6100 Individual Project
# Predicting Customer Churn
# Section 3: Nested cross-validation partitions
# R version 4.5.2

data_file <- "data/raw/Customer Churn.csv"

# Verify that the dataset has not changed since the initial audit.

stopifnot(unname(tools::md5sum(data_file)) ==
            "e5362c3e5787dadd4e21eb606509bc03")

raw_data <- read.csv(data_file, check.names = FALSE)
holdout <- read.csv("data/splits/holdout.csv")

stopifnot(identical(holdout$row_id, seq_len(nrow(raw_data))),
          all(holdout$partition %in% c("Development", "Test")),
          sum(holdout$partition == "Development") == 2523,
          sum(holdout$partition == "Test") == 627)

# Reconstruct predictor groups to verify the saved partition.

primary_predictors <- setdiff(names(raw_data),
                              c("Churn", "Age", "Status", "Customer Value"))

profile_key <- do.call(paste,
                       c(raw_data[, primary_predictors], sep = "|"))

group_id <- match(profile_key, unique(profile_key))

stopifnot(identical(group_id, holdout$group_id))

dev_index <- which(holdout$partition == "Development")
test_index <- which(holdout$partition == "Test")

stopifnot(length(intersect(group_id[dev_index],
                           group_id[test_index])) == 0)

dev <- raw_data[dev_index, ]
dev_group <- group_id[dev_index]

# Generate approximately stratified grouped folds.
# Groups are classified as churn-only, non-churn-only or mixed.
# Random allocation within each stratum distributes groups
# across folds without separating identical predictor profiles.
# Grouped CV prevents identical retained predictor profiles from
# crossing training and validation boundaries, reducing the risk
# of optimistic performance estimates from duplicated records.

make_grouped_folds <- function(y, group, k = 5, seed = 6100) {
  
  group_y <- split(y, group)
  
  group_type <- vapply(group_y, function(z) {
    if (all(z == 0)) {
      "Non-churn"
    } else if (all(z == 1)) {
      "Churn"
    } else {
      "Mixed"
    }
  }, character(1))
  
  strata <- split(names(group_type), group_type)
  
  fold_by_group <- setNames(integer(length(group_y)),
                            names(group_y))
  
  set.seed(seed)
  
  for (g in strata) {
    
    g <- g[sample.int(length(g))]
    
    fold_order <- sample.int(k)
    
    fold_by_group[g] <- rep(fold_order,
                            length.out = length(g))
  }
  
  fold <- as.integer(fold_by_group[as.character(group)])
  
  # Verify that each group belongs to exactly one fold
  # and that every fold contains both response classes.
  
  stopifnot(!anyNA(fold),
            all(fold %in% seq_len(k)),
            all(vapply(split(fold, group), function(z) {
              length(unique(z)) == 1L
            }, logical(1))))
  
  class_counts <- table(
    factor(fold, levels = seq_len(k)),
    factor(y, levels = 0:1))
  
  stopifnot(all(class_counts > 0))
  
  return(fold)
}

# Outer folds estimate the performance of the complete
# modelling and hyperparameter selection procedures.
# Nested CV separates hyperparameter selection from the evaluation
# of the resulting modelling procedure.

k_outer <- 5
k_inner <- 5

outer_fold <- make_grouped_folds(
  y = dev$Churn, group = dev_group,
  k = k_outer, seed = 6101)

cat("\nOuter fold sizes and class distributions:\n")
print(table(outer_fold, dev$Churn))

print(round(prop.table(
  table(outer_fold, dev$Churn), margin = 1), 4))

# Create the development-only resampling manifest.
# Original row identifiers are retained for reproducibility.

cv_manifest <- data.frame(
  row_id = dev_index,
  group_id = dev_group,
  outer_fold = outer_fold)

# Inner folds are generated independently within each
# outer training partition. Outer validation observations
# are not eligible for inner-fold allocation.

for (o in seq_len(k_outer)) {
  
  outer_train <- which(outer_fold != o)
  outer_valid <- which(outer_fold == o)
  
  stopifnot(length(intersect(
    dev_group[outer_train], dev_group[outer_valid])) == 0)
  
  inner_fold <- make_grouped_folds(
    y = dev$Churn[outer_train],
    group = dev_group[outer_train],
    k = k_inner,
    seed = 6200 + o)
  
  inner_assignment <- rep(NA_integer_, nrow(dev))
  
  inner_assignment[outer_train] <- inner_fold
  
  cv_manifest[[paste0("inner_for_outer_", o)]] <-
    inner_assignment
  
  stopifnot(all(is.na(inner_assignment[outer_valid])),
            !anyNA(inner_assignment[outer_train]))
  
  # Verify every inner training-validation boundary.
  
  for (j in seq_len(k_inner)) {
    
    inner_train <- outer_train[inner_fold != j]
    inner_valid <- outer_train[inner_fold == j]
    
    stopifnot(length(intersect(
      dev_group[inner_train], dev_group[inner_valid])) == 0,
      length(intersect(inner_train, outer_valid)) == 0,
      length(intersect(inner_valid, outer_valid)) == 0)
  }
  
  cat("\nInner fold distributions for outer fold", o, ":\n")
  
  print(table(inner_fold, dev$Churn[outer_train]))
}

# Confirm that no final test observation or predictor
# group appears anywhere in the cross-validation manifest.

stopifnot(nrow(cv_manifest) == 2523,
          length(intersect(cv_manifest$row_id,
                           test_index)) == 0,
          length(intersect(cv_manifest$group_id,
                           group_id[test_index])) == 0)

# Save the common folds for all classification models.
# Existing allocations must not be silently overwritten.

cv_file <- "data/splits/cv_folds.csv"

if (file.exists(cv_file)) {
  
  stopifnot(identical(read.csv(cv_file), cv_manifest))
  
} else {
  
  write.csv(cv_manifest, cv_file, row.names = FALSE)
}

cat("\nCross-validation manifest verified.\n")
cat("Outer folds:", k_outer, "\n")
cat("Inner folds per outer training partition:", k_inner, "\n")
cat("Development observations:", nrow(dev), "\n")
cat("Protected test observations:", length(test_index), "\n")
cat("All group-overlap assertions passed.\n")