"""The release image carries the prod model: deploy.yml fetches it and builds with MODEL_VERSION; Docker copies it."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _publish_steps() -> list[dict]:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8"))
    return workflow["jobs"]["publish"]["steps"]


def test_unit_publish_fetches_prod_with_the_wandb_secret_and_variable_before_building():
    steps = _publish_steps()
    names = [step.get("name", "") for step in steps]
    fetch = next(step for step in steps if step.get("id") == "model")
    build = next(step for step in steps if "docker build" in step.get("run", ""))
    assert fetch["run"] == "python -m scripts.fetch_prod_model"
    assert fetch["env"] == {"WANDB_API_KEY": "${{ secrets.WANDB_API_KEY }}", "WANDB_ENTITY": "${{ vars.WANDB_ENTITY }}"}
    assert names.index(fetch["name"]) < names.index(build["name"])
    assert build["env"]["MODEL_VERSION"] == "${{ steps.model.outputs.MODEL_VERSION }}"
    assert '--build-arg MODEL_VERSION="$MODEL_VERSION"' in build["run"]


def test_unit_the_image_copies_only_the_model_file_and_serves_it_locally():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "COPY --chown=$MAMBA_USER:$MAMBA_USER model[s] /app/models/" in dockerfile
    assert "MODEL_SOURCE=local" in dockerfile and "MODEL_VERSION=$MODEL_VERSION" in dockerfile
    assert "!models/model.joblib" in ignore and "!models/" not in ignore


def test_unit_the_release_passes_the_dagshub_token_to_the_ci_it_calls():
    # A called workflow gets no secrets by default; without the token dvc pull fails (the v1.2.0 release run did)
    workflows = ROOT / ".github" / "workflows"
    deploy = yaml.safe_load((workflows / "deploy.yml").read_text(encoding="utf-8"))
    ci = yaml.safe_load((workflows / "ci.yml").read_text(encoding="utf-8"))
    triggers = ci.get("on", ci.get(True))
    assert "DAGSHUB_TOKEN" in triggers["workflow_call"]["secrets"]
    assert deploy["jobs"]["ci"]["secrets"]["DAGSHUB_TOKEN"] == "${{ secrets.DAGSHUB_TOKEN }}"
