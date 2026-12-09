"""Keep the held-out configs paired on the same frozen CrossCodeEval sample."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
SAMPLE = "data/samples/cce_500_seed0.json"


def test_frozen_crosscodeeval_sample():
    ids = json.loads((ROOT / SAMPLE).read_text())
    assert len(ids) == len(set(ids)) == 500
    assert all(isinstance(task_id, str) and task_id.strip() for task_id in ids)
    # Canonical JSON avoids treating checkout line endings as a sample change.
    canonical = json.dumps(ids, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == (
        "32db46b4dec706a707da5742c1cddfe8a984d7022aa8cd8925af1488928ad3d9")


@pytest.mark.parametrize("budget", [512, 4096])
def test_crosscodeeval_config_contract(budget):
    config = yaml.safe_load((ROOT / "configs" / f"cce_n{budget}.yaml").read_text())
    assert config["run_name"] == f"cce_n{budget}"
    assert config["model"] == {"name": "deepseek-ai/deepseek-coder-1.3b-base", "quant": "4bit"}
    assert config["data"] == {
        "dataset": "crosscodeeval",
        "path": "data/raw/crosscodeeval/python/line_completion_rg1_bm25.jsonl",
        "sample": SAMPLE,
    }
    assert config["methods"] == ["none", "bm25_long"]
    assert config["budgets"] == [budget]
    assert config["generation"] == {"max_new_tokens": 64}
    assert config["output_dir"] == "outputs"
