terraform {
  required_version = ">= 1.16.0"

  backend "gcs" {
    bucket = "mlops-marmeladas-tfstate"
    prefix = "gcs"
  }

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.7"
    }
  }
}
