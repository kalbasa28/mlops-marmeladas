import os
import sys

import mlflow
import optuna
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from train import PARAMS_FILE, TARGET, TRAIN, VAL, cutoff, dvc_raw_md5, git_commit, pipeline

# The keys of params.yaml: train that Optuna changes, within the ranges in params.yaml: tune
SEARCHED = ("C", "ngram_max", "min_df", "max_features")


# A float range is searched on a log scale, an integer range step by step
def suggest(trial: optuna.Trial, key: str, low: float, high: float) -> float:
    if isinstance(low, float):
        return trial.suggest_float(key, low, high, log=True)
    return trial.suggest_int(key, low, high)


def main() -> None:
    if "MLFLOW_TRACKING_URI" not in os.environ:
        sys.exit("MLFLOW_TRACKING_URI is not set, e.g. export MLFLOW_TRACKING_URI=http://127.0.0.1:5001")

    with open(PARAMS_FILE) as f:
        all_params = yaml.safe_load(f)
    params, space = all_params["train"], all_params["tune"]

    train = pd.read_parquet(TRAIN)
    val = pd.read_parquet(VAL)

    # One fit per trial, scored on the validation split at its own best cut-off
    def objective(trial: optuna.Trial) -> float:
        candidate = params | {key: suggest(trial, key, *space[key]) for key in SEARCHED}
        with mlflow.start_run(run_name=f"trial-{trial.number:02d}", nested=True):
            mlflow.log_params({key: candidate[key] for key in SEARCHED})
            model = pipeline(candidate).fit(train[["text"]], train[TARGET])
            probabilities = model.predict_proba(val[["text"]])[:, 1]
            threshold = cutoff(val[TARGET], probabilities)
            val_f1 = f1_score(val[TARGET], probabilities >= threshold)
            mlflow.log_metrics({"val_f1": val_f1, "threshold": threshold})
        mlflow.log_metric("trial/val_f1", val_f1, step=trial.number)
        return val_f1

    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "toxicity"))
    mlflow.set_system_metrics_sampling_interval(1)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=params["random_seed"]))
    # params.yaml is the first trial, so the search can only match or beat it
    study.enqueue_trial({key: params[key] for key in SEARCHED})

    with mlflow.start_run(run_name=f"hpo-optuna-{space['n_trials']}", log_system_metrics=True):
        mlflow.set_tags(
            {
                "git_commit": git_commit(),
                "dvc_raw_md5": dvc_raw_md5(),
                "seed": params["random_seed"],
                "run_type": "hpo",
            }
        )
        study.optimize(objective, n_trials=space["n_trials"])
        mlflow.log_metric("best_val_f1", study.best_value)

    print(f"best: {study.best_params}")
    print(f"  validation F1 {study.best_value:.4f}")


if __name__ == "__main__":
    main()
