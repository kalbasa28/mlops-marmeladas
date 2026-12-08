output "dvc_remote_url" {
  value = "gs://${google_storage_bucket.dvc_remote.name}"
}

output "dvc_reader_email" {
  value = google_service_account.dvc_reader.email
}

# Repository variables for .github/workflows/gpu-train.yml
output "gpu_workflow_variables" {
  value = {
    GCP_PROJECT_ID    = var.project_id
    GCP_WIF_PROVIDER  = google_iam_workload_identity_pool_provider.github.name
    GCP_GPU_LAUNCHER  = google_service_account.gpu_launcher.email
    GCP_GPU_TEMPLATE  = google_compute_instance_template.gpu_train.name
    GCP_GPU_ZONES     = join(" ", var.gpu_zones)
    GCP_TRAINING_RUNS = "gs://${google_storage_bucket.training_runs.name}"
  }
}
