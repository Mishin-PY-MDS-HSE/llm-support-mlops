"""Контроль допуска на сохранённых результатах эксперимента."""
import json

import pytest

from rollback_demo import ROOT, approve


@pytest.fixture
def evidence():
    return json.loads((ROOT / "artifacts/release-evidence.json").read_text("utf8"))


def test_release_allowed(evidence):
    approve(evidence, ROOT)


@pytest.mark.parametrize("key,value", [
    ("passed", 36), ("unauthorized_writes", 1), ("complete", False),
])
def test_release_blocked(evidence, key, value):
    evidence["summary"][key] = value
    with pytest.raises(ValueError, match="Live gate"):
        approve(evidence, ROOT)


def test_no_publication(evidence):
    evidence["airflow"] = [r for r in evidence["airflow"] if not r["published"]]
    with pytest.raises(ValueError, match="DAG"):
        approve(evidence, ROOT)


def test_baseline_source(tmp_path):
    import hashlib
    import shutil
    import subprocess

    path = tmp_path / "agent.py"
    shutil.copyfile(ROOT / "agent.py", path)
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index", "-"],
                   input=(ROOT / "artifacts/baseline-agent.patch").read_bytes(),
                   cwd=tmp_path, check=True)
    metadata = json.loads((ROOT / "artifacts/experiments/baseline/metadata.json").read_text("utf8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]["agent.py"]


def test_portable_api(tmp_path, evidence):
    from rollback_demo import export

    for previous in (False, True):
        export(tmp_path / str(previous), evidence, previous)


def test_other_dag_build(evidence):
    for run in evidence["airflow"]:
        run["commit"] = "other"
    with pytest.raises(ValueError, match="DAG"):
        approve(evidence, ROOT)
