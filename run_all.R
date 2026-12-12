# MAST6100 Individual Project
# Reproduce the development analysis from the project root.
# The protected test set is not evaluated by this script.

stopifnot(file.exists("data/raw/Customer Churn.csv"),
          dir.exists("R"))

required <- c("glmnet", "e1071", "pROC", "brglm2", "hnp", "png",
              "randomForest", "keras3", "tensorflow", "reticulate")

packages <- required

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
             "08_glm_supplementary.R", "09_random_forest.R", "10_deep_neural_network.R")

paths <- file.path("R", scripts)
stopifnot(all(file.exists(paths)))

# Separate script environments avoid accidental reuse of intermediate objects.
# The existing model scripts load their shared functions explicitly.
runtime <- data.frame(Script = scripts,
                      ElapsedSeconds = NA_real_,
                      ElapsedMinutes = NA_real_)

for (i in seq_along(paths)) {
  cat("\nRunning", paths[i], "\n")
  
  elapsed <- system.time(
    source(paths[i], local = new.env(parent = globalenv()), echo = FALSE))
  
  runtime$ElapsedSeconds[i] <- unname(elapsed["elapsed"])
  runtime$ElapsedMinutes[i] <- runtime$ElapsedSeconds[i] / 60
}

cat("\nScript execution times:\n")
print(runtime, row.names = FALSE)

cat("\nTotal execution time in minutes:",
    round(sum(runtime$ElapsedMinutes), 2), "\n")

write.csv(runtime, "results/runtime.csv", row.names = FALSE)

# Verify the deep learning environment using synthetic observations only.
# This is an installation check, not a fitted customer churn model.

cat("\nChecking Keras and TensorFlow backend:\n")

keras3::use_backend("tensorflow", gpu = FALSE)
keras3::set_random_seed(6100)

print(tensorflow::tf_config())

backend_versions <- data.frame(
  Component = c("Python", "Keras", "TensorFlow"),
  Version = c(
    reticulate::import("platform")$python_version(),
    reticulate::import("keras")$`__version__`,
    tensorflow::tf$`__version__`))

print(backend_versions, row.names = FALSE)

x_check <- matrix(c(0, 0, 0, 1, 1, 0, 1, 1),
                  nrow = 4, byrow = TRUE)
y_check <- c(0, 1, 1, 0)

check_model <- keras3::keras_model_sequential(input_shape = c(2L)) |>
  keras3::layer_dense(units = 4, activation = "relu") |>
  keras3::layer_dense(units = 1, activation = "sigmoid")

keras3::compile(check_model,
                optimizer = "adam",
                loss = "binary_crossentropy")

check_history <- keras3::fit(check_model, x_check, y_check,
                             epochs = 2, batch_size = 4, verbose = 0)

check_predictions <- as.numeric(
  predict(check_model, x_check, verbose = 0))

stopifnot(length(check_predictions) == 4,
          all(is.finite(check_predictions)),
          all(check_predictions >= 0 & check_predictions <= 1))

write.csv(backend_versions, "results/backend_versions.csv",
          row.names = FALSE)

cat("Keras and TensorFlow training and prediction check passed.\n")

rm(check_model, check_history, check_predictions, x_check, y_check)

writeLines(capture.output(sessionInfo()), "results/session_info.txt")
cat("\nDevelopment pipeline completed. Final test evaluation not performed.\n")
