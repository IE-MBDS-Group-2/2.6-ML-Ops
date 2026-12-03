"""
tracking.py  [Experiment tracking with Weights & Biases]
========================================================
Purpose   Record each run's settings, data version, metrics and model in W&B, and fetch the promoted model
Input     The config (tracking section), the values from .env, metrics, tables and file paths
Output    A W&B run, or None when tracking is off; download_model returns the model file's path
Used by   main.py (training run) and api.py (download_model, the serve run, log_prediction_batch);
          main.py never imports wandb itself

Why it matters
- Every training run can be compared and audited afterwards: same settings, same data, same metrics
- Lineage: every run's config holds lineage.git_commit and lineage.raw_data_md5, so a model traces back to the
  exact code and data it came from (the md5 matches data/raw/prices.csv.dvc at that commit)
- Tracking is optional (D13): with WANDB_MODE=disabled or tracking.enabled false, every function does nothing,
  so tests and CI run offline and never need a key
- Only a model that passed the quality gate is registered (D8); a person promotes it to "prod" in the W&B UI

Tests     tests/test_tracking.py
"""

import hashlib
import logging
import subprocess
from pathlib import Path

import pandas as pd
import wandb

from src import config

logger = logging.getLogger(__name__)

# W&B's own name for "the newest version". "prod" is never set in code: a person promotes a model in the W&B UI.
LATEST_ALIAS = "latest"
PREDICTION_TABLE = "serve/predictions"   # the W&B table each batch of live answers is logged to
# What a W&B call can raise (its own errors, network and file errors, bad values). api.py catches these, so a
# tracking failure never reaches a client.
TRACKING_ERRORS = (wandb.Error, OSError, ValueError, RuntimeError)
LINEAGE_KEY = "lineage"        # the config section every run gets: git commit and raw data fingerprint
MD5_CHUNK_BYTES = 1 << 20


def git_commit(env: dict[str, str], root: Path = config.PROJECT_ROOT) -> str:
    """The commit the code runs from.

    Inputs:  env, the values from config.load_env (APP_COMMIT, baked into the release image); root, the checkout.
    Outputs: the full commit hash from git; inside the image, where there is no .git folder, APP_COMMIT.
    Why:     lineage: "which code made this model?" must have one answer, on a laptop, in CI and live.
    """
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return env.get("APP_COMMIT", "unknown")


def file_md5(path: Path) -> str | None:
    """The md5 of a file, the same fingerprint DVC writes in its .dvc pointer; None when the file is absent.

    Inputs:  path, the file.
    Outputs: the hex md5, or None.
    Why:     comparing it with the .dvc file at the run's commit proves which data snapshot trained the model.
    """
    if not path.is_file():
        return None
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(MD5_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lineage(cfg: dict, env: dict[str, str], root: Path = config.PROJECT_ROOT) -> dict[str, str | None]:
    """Where a run comes from: the code commit and the raw data file with its md5.

    Inputs:  cfg, the loaded config (paths.raw_data, when present); env, from config.load_env; root, the project.
    Outputs: {"git_commit", "raw_data_path", "raw_data_md5"}; the md5 is None when the raw file is not there
             (the serving image carries no training data).
    Why:     logged with every run, so W&B answers "which code and which data made this model?" on its own.
    """
    raw = cfg.get("paths", {}).get("raw_data")
    return {"git_commit": git_commit(env, root), "raw_data_path": raw,
            "raw_data_md5": file_md5(Path(root) / raw) if raw else None}


def _login(env: dict[str, str]) -> None:
    """Hand the API key from .env to W&B, when there is one.

    Inputs:  env, the values from config.load_env.
    Outputs: None.
    Why:     load_env reads .env into a dictionary, not into the process environment where W&B looks for the
             key; without this, an online run would ask for a key even though .env holds one. Only called for
             online runs: logging in is a network call, and an offline run syncs later with `wandb sync`.
    """
    if env["WANDB_API_KEY"]:
        wandb.login(key=env["WANDB_API_KEY"])


def start_run(cfg: dict, env: dict[str, str], job_type: str = "train") -> wandb.Run | None:
    """Start a W&B run with the project, team and names from the config, or return None when tracking is off.

    Inputs:  cfg, the loaded config (uses the tracking section and logs the whole config with the run);
             env, the values from config.load_env (WANDB_MODE, WANDB_ENTITY, WANDB_API_KEY);
             job_type, what the run does, for example "train" or "serve".
    Outputs: the W&B run, or None when WANDB_MODE is "disabled" or tracking.enabled is false. The run's config is
             the whole config plus a lineage section (git_commit, raw_data_path, raw_data_md5).
    Why:     one place decides whether tracking is on; every other function accepts None and does nothing.
    """
    settings = cfg["tracking"]
    mode = env["WANDB_MODE"]
    if mode == "disabled" or not settings["enabled"]:
        logger.info("Tracking off (WANDB_MODE %s, tracking.enabled %s): no W&B run", mode, settings["enabled"])
        return None
    if mode == "online":
        _login(env)
    run = wandb.init(
        project=settings["project"],
        entity=env["WANDB_ENTITY"] or None,
        name=settings["name"],
        group=settings["group"],
        tags=settings["tags"],
        job_type=job_type,
        config={**cfg, LINEAGE_KEY: lineage(cfg, env)},
        mode=mode,
    )
    logger.info("W&B run started in project %s (mode %s, job type %s)", settings["project"], mode, job_type)
    return run


def log_metrics(run: wandb.Run | None, metrics: dict[str, float], prefix: str = "") -> None:
    """Log a set of metrics to the run, each name with the same prefix (for example "val/" or "test/").

    Inputs:  run, the W&B run or None; metrics, name -> value; prefix, put in front of every name.
    Outputs: None. With run=None nothing happens.
    Why:     the same metric names are logged for validation, test and the grid search; the prefix keeps them
             apart in W&B.
    """
    if run is None:
        return
    run.log({f"{prefix}{name}": value for name, value in metrics.items()})
    logger.info("Logged %d metrics to W&B with prefix %r", len(metrics), prefix)


def log_table(run: wandb.Run | None, name: str, table: pd.DataFrame) -> None:
    """Log a DataFrame to the run as a W&B table (for example the predictions).

    Inputs:  run, the W&B run or None; name, the table's name in W&B; table, the rows to log.
    Outputs: None. With run=None nothing happens.
    Why:     a table can be filtered and compared between runs in the W&B UI.
    """
    if run is None:
        return
    run.log({name: wandb.Table(dataframe=table)})
    logger.info("Logged table %s to W&B: %d rows", name, len(table))


def log_prediction_batch(run: wandb.Run | None, rows: list[dict]) -> None:
    """Log a batch of live answers from the API to the serve run as one W&B table.

    Inputs:  run, the serve run or None; rows, one dictionary per answer (as_of, recommendation, probability,
             fallback, model_version, latency_ms, correlation_id).
    Outputs: None. With run=None, or no rows, nothing happens.
    Why:     monitoring: the fallback rate and the recommendations over time show when a retrain is due; one table
             per batch keeps the number of W&B calls small.
    """
    if run is None or not rows:
        return
    run.log({PREDICTION_TABLE: wandb.Table(dataframe=pd.DataFrame(rows))})
    logger.info("Logged a batch of %d predictions to W&B", len(rows))


def finish_run(run: wandb.Run | None, failed: bool = False) -> None:
    """Close the run and mark it failed when the pipeline stopped with an error.

    Inputs:  run, the W&B run or None; failed, True when the pipeline raised.
    Outputs: None. With run=None nothing happens.
    Why:     a failed run must not look like a finished one in W&B (exit code 1 shows it as failed).
    """
    if run is None:
        return
    exit_code = 1 if failed else 0
    run.finish(exit_code=exit_code)
    logger.info("W&B run finished with exit code %d", exit_code)


def _file_artifact(path: Path, name: str, artifact_type: str, **options: object) -> wandb.Artifact:
    """Build a W&B artifact that holds one file.

    Inputs:  path, the file to store; name, the artifact's name in W&B; artifact_type, "dataset" or "model";
             options, extra settings for wandb.Artifact (for example metadata).
    Outputs: the artifact, ready to be logged to a run.
    Why:     the dataset and the model are stored the same way; one helper keeps the two functions short.
    """
    artifact = wandb.Artifact(name, type=artifact_type, **options)
    artifact.add_file(str(path))
    return artifact


def log_dataset(run: wandb.Run | None, path: Path, name: str) -> None:
    """Store the data file the run trained on as a W&B dataset artifact, so every run names its data version.

    Inputs:  run, the W&B run or None; path, the data file (the cleaned prices); name, the artifact's name
             (tracking.dataset_artifact in config.yaml).
    Outputs: None. With run=None nothing happens.
    Why:     W&B keeps one version per distinct file, so two runs on the same data point to the same version (D20).
    """
    if run is None:
        return
    run.log_artifact(_file_artifact(path, name, "dataset"))
    logger.info("Logged dataset %s to W&B from %s", name, path)


def log_model(run: wandb.Run | None, path: Path, name: str, metadata: dict) -> None:
    """Register a model file in W&B as a model artifact with the alias "latest".

    Inputs:  run, the W&B run or None; path, the saved model file (.joblib); name, the artifact's name
             (tracking.model_artifact in config.yaml); metadata, facts stored with it (for example gate results).
    Outputs: None. With run=None nothing happens.
    Why:     only called after the quality gate passed (D8); a person then promotes it to "prod" in the W&B UI,
             and the API downloads that alias.
    """
    if run is None:
        return
    run.log_artifact(_file_artifact(path, name, "model", metadata=metadata), aliases=[LATEST_ALIAS])
    logger.info("Logged model %s to W&B from %s with alias %s", name, path, LATEST_ALIAS)


def _find_joblib(folder: Path, address: str) -> Path:
    """Return the .joblib file inside a downloaded artifact folder.

    Inputs:  folder, where W&B put the artifact's files; address, the artifact address (for the error message).
    Outputs: the path of the model file.
    Why:     W&B downloads a folder, but the API needs the one file it can load with joblib.
    Raises:  FileNotFoundError if the folder holds no .joblib file.
    """
    model_files = sorted(folder.glob("*.joblib"))
    if not model_files:
        raise FileNotFoundError(f"The W&B artifact {address} was downloaded to {folder} but holds no .joblib file. "
                                "Check that the model was registered with tracking.log_model.")
    return model_files[0]


def download_model(env: dict[str, str], project: str, name: str, alias: str) -> Path:
    """Download a registered model from W&B by its alias and return the path of its .joblib file.

    Inputs:  env, the values from config.load_env (WANDB_ENTITY, WANDB_API_KEY); project, the W&B project;
             name, the model artifact's name; alias, which version to fetch (normally "prod").
    Outputs: the local path of the downloaded .joblib file.
    Why:     api.py serves the model a person promoted in the W&B UI; no training run is needed to fetch it.
    Raises:  FileNotFoundError if no version has that alias, W&B cannot be reached or refuses the key, or the
             download holds no .joblib file. One error type, so api.py has one case to catch: serve the rule only.
    """
    address = f"{env['WANDB_ENTITY']}/{project}/{name}:{alias}"
    try:
        api = wandb.Api(api_key=env["WANDB_API_KEY"] or None)
        folder = Path(api.artifact(address).download())
    except ValueError as error:
        raise FileNotFoundError(f"Model {address} not found in W&B: no version has the alias {alias!r}. Promote a "
                                f"model to {alias!r} in the W&B UI, or set MODEL_SOURCE=local.") from error
    except wandb.errors.Error as error:
        raise FileNotFoundError(f"Model {address} could not be downloaded from W&B ({type(error).__name__}). "
                                "Check WANDB_API_KEY, WANDB_ENTITY and the network, or set MODEL_SOURCE=local."
                                ) from error
    model_file = _find_joblib(folder, address)
    logger.info("Downloaded model %s to %s", address, model_file)
    return model_file


def fetch_prediction_batches(env: dict[str, str], project: str) -> pd.DataFrame:
    """Download every batch of live answers the API logged (PREDICTION_TABLE in each serve run) as one table.

    Inputs:  env, the values from config.load_env (WANDB_ENTITY, WANDB_API_KEY); project, the W&B project.
    Outputs: one row per logged answer (as_of, recommendation, probability, fallback, model_version,
             latency_ms); empty when no serve run has logged a batch yet.
    Why:     the monitoring run measures the weekly fallback rate from what the service really answered.
    Raises:  FileNotFoundError if W&B cannot be reached or refuses the key.
    """
    path = f"{env['WANDB_ENTITY']}/{project}"
    try:
        api = wandb.Api(api_key=env["WANDB_API_KEY"] or None)
        found = [artifact.get(PREDICTION_TABLE)
                 for run in api.runs(path, filters={"jobType": "serve"})
                 for artifact in run.logged_artifacts() if artifact.type == "run_table"]
        tables = [table.get_dataframe() for table in found if table is not None]
    except wandb.errors.Error as error:
        raise FileNotFoundError(f"Could not read the serve runs of {path} from W&B ({type(error).__name__}). "
                                "Check WANDB_API_KEY, WANDB_ENTITY and the network.") from error
    logger.info("Fetched %d prediction batches from the serve runs of %s", len(tables), path)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def log_limit_chart(run: wandb.Run | None, name: str, values: pd.Series, limit: float, title: str) -> None:
    """Log a weekly series and its retrain limit as one W&B line chart, with the series also kept as a table.

    Inputs:  run, the W&B run or None; name, the chart's key in W&B; values, one number per week (indexed by
             week); limit, the retrain threshold drawn as a flat line; title, the chart title.
    Outputs: None. With run=None nothing happens.
    Why:     the chart shows at a glance how close each week came to the threshold that triggers a retrain.
    """
    if run is None:
        return
    weeks = list(range(1, len(values) + 1))
    chart = wandb.plot.line_series(xs=weeks, ys=[values.tolist(), [limit] * len(values)],
                                   keys=[values.name or "value", "retrain limit"], title=title, xname="week")
    table = pd.DataFrame({"week": [str(day.date()) for day in values.index], "value": values.values,
                          "retrain_limit": limit})
    run.log({name: chart, f"{name}_table": wandb.Table(dataframe=table)})
    logger.info("Logged chart %s to W&B: %d weeks, limit %s", name, len(values), limit)
