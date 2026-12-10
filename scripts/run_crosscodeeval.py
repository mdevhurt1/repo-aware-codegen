"""Run only the two frozen 1.3B CrossCodeEval configs, recording GPU usage.

Usage: python scripts/run_crosscodeeval.py
Completed runs are skipped. Logs and measurements remain under ignored outputs/.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def gpu_usage():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        {
            "gpu_index": int(index),
            "total_used_mib": int(memory),
            "utilization_pct": int(utilization),
        }
        for index, memory, utilization in csv.reader(result.stdout.splitlines())
    ]


def main():
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    hardware = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    for budget in (512, 4096):
        name = f"cce_n{budget}"
        config_path = ROOT / "configs" / f"{name}.yaml"
        config = yaml.safe_load(config_path.read_text())
        assert config["model"] == {"name": "deepseek-ai/deepseek-coder-1.3b-base", "quant": "4bit"}
        assert config["methods"] == ["none", "bm25_long"]
        run_dir = ROOT / config["output_dir"] / name
        if (run_dir / "summary.json").exists():
            print(f"Skipping completed {name}", flush=True)
            continue
        # The runner creates the run directory only after a successful model load.
        metadata = {
            "run_name": name,
            "hardware": hardware,
            "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_sha256": hashlib.sha256(
                (ROOT / config["data"]["path"]).read_bytes()
            ).hexdigest(),
            "sample_sha256": hashlib.sha256(
                (ROOT / config["data"]["sample"]).read_bytes()
            ).hexdigest(),
        }
        print(f"Starting {name} on {hardware}", flush=True)
        start = time.monotonic()
        samples = []
        with (outputs / f"{name}.log").open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "rac", "run", str(config_path)],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            with (outputs / "cce_gpu.jsonl").open("a", encoding="utf-8") as gpu_log:
                while True:
                    for sample in gpu_usage():
                        sample.update(
                            run_name=name,
                            timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        )
                        samples.append(sample)
                        gpu_log.write(json.dumps(sample) + "\n")
                    gpu_log.flush()
                    if process.poll() is not None:
                        break
                    time.sleep(10)
        metadata.update(
            elapsed_seconds=time.monotonic() - start,
            peak_sampled_total_gpu_mib=max(s["total_used_mib"] for s in samples),
            gpu_sample_count=len(samples),
            returncode=process.returncode,
        )
        (outputs / f"{name}_resources.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if process.returncode:
            raise RuntimeError(f"{name} failed; see outputs/{name}.log")
        print(f"Completed {name} in {metadata['elapsed_seconds'] / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
