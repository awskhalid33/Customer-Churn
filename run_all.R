# MAST6100 Individual Project
# Reproduce the development analysis from the project root.
# The protected test set is not evaluated by this script.

stopifnot(file.exists("data/raw/Customer Churn.csv"),
          dir.exists("R"))

required <- c("glmnet", "e1071", "pROC", "brglm2", "hnp", "png")
planned <- c("randomForest", "keras3", "tensorflow", "reticulate")
packages <- unique(c(required, planned))

installed <- vapply(packages, requireNamespace, logical(1), quietly = TRUE)
versions <- vapply(packages, function(p) {
  if (installed[[p]]) as.character(packageVersion(p)) else NA_character_
}, character(1))

version_record <- data.frame(Package = packages, Version = unname(versions),
                             Installed = unname(installed))
print(R.version.string)
print(version_record, row.names = FALSE)
stopifnot(all(installed[required]))

dir.create("results", showWarnings = FALSE)
write.csv(version_record, "results/package_versions.csv", row.names = FALSE)

# Explicit execution order. Extend the list when later scripts are verified.
scripts <- c("01_data_quality.R", "02_validation_design.R",
             "03_cv_folds.R", "04_eda.R", "05_model_functions.R",
             "06_logistic_regression.R", "07_support_vector_machine.R",
             "08_glm_supplementary.R")

paths <- file.path("R", scripts)
stopifnot(all(file.exists(paths)))

# Separate script environments avoid accidental reuse of intermediate objects.
# The existing model scripts load their shared functions explicitly.
for (path in paths) {
  cat("\nRunning", path, "\n")
  source(path, local = new.env(parent = globalenv()), echo = FALSE)
}

writeLines(capture.output(sessionInfo()), "results/session_info.txt")
cat("\nDevelopment pipeline completed. Final test evaluation not performed.\n")
