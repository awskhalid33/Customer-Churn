# MAST6100 Individual Project
# Predicting Customer Churn
# Section 1: Data quality and structural checks
# R version 4.5.2
# Source: UCI Machine Learning Repository
# DOI: 10.24432/C5JW3Z
# Dataset licence: CC BY 4.0

# Load the original dataset without modifying column names.
# A relative file path allows the analysis to run on other computers.

data_file <- "data/raw/Customer Churn.csv"

stopifnot(file.exists(data_file))

raw_data <- read.csv(data_file, check.names = FALSE)

# Dataset dimensions, structure and variable names

dim(raw_data)
str(raw_data)
names(raw_data)

stopifnot(nrow(raw_data) == 3150,
          ncol(raw_data) == 14)

# Record a checksum to verify the original dataset.

tools::md5sum(data_file)

# Missing and non-finite values

sum(is.na(raw_data))
colSums(is.na(raw_data))

sapply(raw_data, function(x) sum(!is.finite(x)))

# Variable ranges and number of distinct observations

quality_summary <- data.frame(
  Variable = names(raw_data),
  Missing = sapply(raw_data, function(x) sum(is.na(x))),
  Unique = sapply(raw_data, function(x) length(unique(x))),
  Minimum = sapply(raw_data, min),
  Maximum = sapply(raw_data, max),
  row.names = NULL)

print(quality_summary)

# Confirm that the response and categorical variables
# contain the expected codes.

stopifnot(all(raw_data$Churn %in% c(0, 1)),
          all(raw_data$Complains %in% c(0, 1)),
          all(raw_data[["Tariff Plan"]] %in% c(1, 2)),
          all(raw_data$Status %in% c(1, 2)),
          all(raw_data[["Age Group"]] %in% 1:5))

# Response distribution

table(raw_data$Churn)
prop.table(table(raw_data$Churn))

# Duplicate observations
# Identical rows may represent different customers.
# No records are removed at this stage.

sum(duplicated(raw_data))

sum(duplicated(raw_data) |
      duplicated(raw_data, fromLast = TRUE))

nrow(unique(raw_data))

# Examine duplicates using predictor values only.

predictors <- raw_data[, names(raw_data) != "Churn"]

sum(duplicated(predictors))
nrow(unique(predictors))

# Identical predictor profiles with conflicting response labels

profile_id <- do.call(paste, c(predictors, sep = "|"))

profile_outcomes <- split(raw_data$Churn, profile_id)

conflicting <- sapply(profile_outcomes,
                      function(x) length(unique(x)) > 1)

sum(conflicting)
sum(lengths(profile_outcomes)[conflicting])

# Check whether Age and Age Group provide distinct information.

table(raw_data[["Age Group"]], raw_data$Age)

# The source documentation specifies Charge Amount from 0 to 9.
# Inspect the observed values before making any recoding decisions.

table(raw_data[["Charge  Amount"]])
sum(raw_data[["Charge  Amount"]] == 10)

# Preserve the original dataset. Cleaning and transformations
# will be implemented separately once the validation design
# has been established.

sessionInfo()