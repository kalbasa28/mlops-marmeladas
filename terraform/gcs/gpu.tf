# GPU training on a spot T4 VM, started by GitHub Actions (.github/workflows/gpu-train.yml).
# The VM runs gcp/gpu-train.sh, uploads the results to the runs bucket and deletes itself.

variable "github_repository" {
  type    = string
  default = "kalbasa28/mlops-marmeladas"
}

variable "gpu_zones" {
  description = "Zones with T4 GPUs; the workflow tries them in order (spot T4s often run out in one region)"
  type        = list(string)
  default = [
    "europe-central2-b", "europe-central2-c",
    "europe-west4-a", "europe-west4-b", "europe-west4-c",
    "europe-west1-b", "europe-west1-c", "europe-west1-d",
    "europe-west3-b",
  ]
}

resource "google_project_service" "gpu_training" {
  for_each           = toset(["iamcredentials.googleapis.com", "sts.googleapis.com", "logging.googleapis.com"])
  service            = each.value
  disable_on_destroy = false
}

# One folder per run: MLflow database and artifacts, metrics.json, logs, exit status
resource "google_storage_bucket" "training_runs" {
  name                        = "${var.project_id}-training-runs"
  location                    = var.region
  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = false

  lifecycle_rule {
    condition {
      age = 90
    }
    action {
      type = "Delete"
    }
  }

  depends_on = [google_project_service.storage]
}

# --- The VM's identity: write results, write logs, delete itself ---

resource "google_service_account" "gpu_trainer" {
  account_id   = "gpu-trainer"
  display_name = "GPU training VM"

  depends_on = [google_project_service.iam]
}

resource "google_storage_bucket_iam_member" "gpu_trainer_writes_runs" {
  bucket = google_storage_bucket.training_runs.name
  role   = "roles/storage.objectCreator"
  member = "serviceAccount:${google_service_account.gpu_trainer.email}"
}

resource "google_project_iam_member" "gpu_trainer_logs" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.gpu_trainer.email}"
}

resource "google_project_iam_custom_role" "instance_self_delete" {
  role_id     = "instanceSelfDelete"
  title       = "Delete a Compute Engine instance"
  permissions = ["compute.instances.delete"]
}

# Only instances named gpu-train-*
resource "google_project_iam_member" "gpu_trainer_self_delete" {
  project = var.project_id
  role    = google_project_iam_custom_role.instance_self_delete.id
  member  = "serviceAccount:${google_service_account.gpu_trainer.email}"

  condition {
    title      = "gpu-train instances only"
    expression = "resource.name.extract('/instances/{name}').startsWith('gpu-train-')"
  }
}

# --- The VM's shape: n1-standard-4 + 1 T4, spot, deleted on preemption or after 2 h ---

resource "google_compute_instance_template" "gpu_train" {
  # Templates are immutable: a change replaces it under the same name
  name         = "gpu-train"
  machine_type = "n1-standard-4"

  disk {
    source_image = "cos-cloud/cos-stable"
    disk_type    = "pd-balanced"
    disk_size_gb = 50
    boot         = true
    auto_delete  = true
  }

  guest_accelerator {
    type  = "nvidia-tesla-t4"
    count = 1
  }

  scheduling {
    provisioning_model          = "SPOT"
    preemptible                 = true
    automatic_restart           = false
    on_host_maintenance         = "TERMINATE"
    instance_termination_action = "DELETE"
    # Backstop in case the script never reaches its own delete
    max_run_duration {
      seconds = 7200
    }
  }

  # Ephemeral public IP to pull images and the dataset; no inbound rules are added
  network_interface {
    network = "default"
    access_config {}
  }

  service_account {
    email  = google_service_account.gpu_trainer.email
    scopes = ["cloud-platform"]
  }

  labels = {
    purpose = "gpu-training"
  }

  depends_on = [google_project_service.compute]
}

# --- GitHub Actions: keyless login through Workload Identity Federation ---

resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github"
  display_name              = "GitHub Actions"

  depends_on = [google_project_service.gpu_training]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github-actions"
  display_name                       = "GitHub Actions OIDC"

  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
  }
  # Tokens from this repository only
  attribute_condition = "assertion.repository == '${var.github_repository}'"

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

resource "google_service_account" "gpu_launcher" {
  account_id   = "gpu-launcher"
  display_name = "GitHub Actions: start GPU training VMs"

  depends_on = [google_project_service.iam]
}

resource "google_service_account_iam_member" "github_is_gpu_launcher" {
  service_account_id = google_service_account.gpu_launcher.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository/${var.github_repository}"
}

resource "google_project_iam_member" "gpu_launcher_instances" {
  project = var.project_id
  role    = "roles/compute.instanceAdmin.v1"
  member  = "serviceAccount:${google_service_account.gpu_launcher.email}"
}

# May start VMs as gpu-trainer, and as no other account
resource "google_service_account_iam_member" "gpu_launcher_acts_as_trainer" {
  service_account_id = google_service_account.gpu_trainer.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.gpu_launcher.email}"
}

resource "google_storage_bucket_iam_member" "gpu_launcher_reads_runs" {
  bucket = google_storage_bucket.training_runs.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.gpu_launcher.email}"
}
