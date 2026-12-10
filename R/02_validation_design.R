# MAST6100 Individual Project
# Predicting Customer Churn
# Section 2: Development and test partition
# R version 4.5.2

raw_data <- read.csv("data/raw/Customer Churn.csv",
                     check.names = FALSE)

# Age is redundant with Age Group. Status and Customer Value
# are excluded from the primary analysis due to uncertainty
# surrounding their definitions and potential target leakage.

excluded <- c("Age", "Status", "Customer Value")

primary_predictors <- setdiff(names(raw_data),
                              c("Churn", excluded))

stopifnot(length(primary_predictors) == 10)

# Group observations with identical retained predictor values.
# Churn is excluded when constructing the group identifiers.

profile_key <- do.call(paste,
                       c(raw_data[, primary_predictors], sep = "|"))

group_id <- match(profile_key, unique(profile_key))

length(unique(group_id))
table(table(group_id))

stopifnot(length(unique(group_id)) == 2826)

# Groups are classified according to their outcome composition.
# Mixed groups contain both churned and non-churned customers.

group_outcomes <- split(raw_data$Churn, group_id)

group_type <- vapply(group_outcomes, function(y) {
  if (all(y == 0)) {
    "Non-churn"
  } else if (all(y == 1)) {
    "Churn"
  } else {
    "Mixed"
  }
}, character(1))

table(group_type)

# Sample approximately 20% of the groups from each stratum.
# Group sizes vary, so the resulting observation-level split
# will not necessarily be exactly 80:20.

set.seed(6100)

groups_by_type <- split(as.integer(names(group_type)),
                        group_type)

test_groups <- unlist(lapply(groups_by_type, function(g) {
  g[sample.int(length(g), size = round(0.20 * length(g)))]
}), use.names = FALSE)

test_index <- which(group_id %in% test_groups)
dev_index <- which(!group_id %in% test_groups)

# Verify that all observations are allocated and that no
# retained predictor profile crosses the partition boundary.

stopifnot(length(intersect(dev_index, test_index)) == 0,
          length(dev_index) + length(test_index) == nrow(raw_data),
          length(intersect(group_id[dev_index],
                           group_id[test_index])) == 0)

# Check sample sizes and class balance. These aggregate
# checks are used to verify partition construction only.

partition <- ifelse(group_id %in% test_groups,
                    "Test", "Development")

table(partition)
prop.table(table(partition))

table(partition, raw_data$Churn)
prop.table(table(partition, raw_data$Churn), margin = 1)

# Save the allocation so all models use identical partitions.
# No response values are included in the saved allocation.

split_manifest <- data.frame(
  row_id = seq_len(nrow(raw_data)),
  group_id = group_id,
  partition = partition)

dir.create("data/splits", recursive = TRUE,
           showWarnings = FALSE)

split_file <- "data/splits/holdout.csv"

if (file.exists(split_file)) {
  stopifnot(identical(read.csv(split_file), split_manifest))
} else {
  write.csv(split_manifest, split_file, row.names = FALSE)
}

# Subsequent exploratory analysis and model development
# must use development observations only.