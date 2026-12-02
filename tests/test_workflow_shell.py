"""Every shell step in .github/workflows parses with bash -n, so a quoting slip fails CI, not a release.

Why: deploy.yml only runs on a published release, so a syntax error in one of its steps (v1.1.1: an apostrophe
inside ${VAR:-...}) was found by the release itself. This test checks every `run:` block on every pull request.
"""
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _run_blocks() -> list[tuple[str, str]]:
    """Inputs: none (reads every workflow file).
    Outputs: (workflow/job/step label, script) for each step with a `run:` block that uses bash (the default).
    Why: one parametrized test per step, so a failure names the step.
    """
    blocks = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in (workflow.get("jobs") or {}).items():
            for index, step in enumerate(job.get("steps") or []):
                shell = step.get("shell", "bash")
                if "run" in step and str(shell).startswith("bash"):
                    label = f"{path.name}:{job_name}:{step.get('name', index)}"
                    blocks.append((label, step["run"]))
    return blocks


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is needed to parse the steps")
@pytest.mark.parametrize("label, script", _run_blocks(), ids=[label for label, _ in _run_blocks()])
def test_unit_every_workflow_shell_step_parses(label, script):
    result = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"{label}: {result.stderr}"
