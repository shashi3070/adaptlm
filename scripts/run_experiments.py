from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from adaptlm.utils.common import RunPaths, load_yaml, save_json


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Plan or execute the AdaptLM ablation suite")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default="")
    p.add_argument("--train-file", default="")
    p.add_argument("--eval-file", default="")
    p.add_argument("--test-file", default="")
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--seeds", default="")
    args = p.parse_args()
    raw = load_yaml(args.config)
    raw["output_dir"] = args.output_dir or raw.get("output_dir", "outputs/ablations")
    defaults = raw.get("defaults", {})
    experiments = raw.get("experiments", [])
    paths = RunPaths.from_output_dir(raw["output_dir"])
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] or [
        int(defaults.get("training", {}).get("seed", 42))
    ]
    plan = []
    for exp in experiments:
        exp_name = str(exp.get("name", "experiment"))
        merged = deep_merge(defaults, {k: v for k, v in exp.items() if k != "name"})
        merged["name"] = exp_name
        merged["output_dir"] = str(paths.root / exp_name)
        cfg_path = paths.root / "configs" / f"{exp_name}.yaml"
        import yaml

        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(merged, sort_keys=False), encoding="utf-8")
        plan.append({"name": exp_name, "config": str(cfg_path), "seeds": seeds})
    save_json(paths.reports / "experiment_plan.json", plan)
    print(
        json.dumps(
            {
                "planned_experiments": [p["name"] for p in plan],
                "execute": args.execute,
                "output_dir": str(paths.root),
            },
            indent=2,
        )
    )
    if not args.execute:
        return
    if not args.train_file:
        raise SystemExit("--train-file is required with --execute")
    env = os.environ.copy()
    project_dir = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(project_dir / "src") + os.pathsep + env.get("PYTHONPATH", "")
    train_script = str(project_dir / "scripts" / "train.py")
    evaluate_script = str(project_dir / "scripts" / "evaluate.py")
    for item in plan:
        for seed in seeds:
            out_dir = str(Path(paths.root) / item["name"] / f"seed_{seed}")
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node",
                str(args.nproc),
                train_script,
                "--config",
                item["config"],
                "--train-file",
                args.train_file,
                "--output-dir",
                out_dir,
            ]
            if args.eval_file:
                cmd.extend(["--eval-file", args.eval_file])
            print("Running:", " ".join(cmd))
            rc = subprocess.run(cmd, env=env, check=False).returncode
            if rc != 0:
                raise SystemExit(f"Experiment {item['name']} seed {seed} failed with rc={rc}")
            if args.test_file:
                eval_cmd = [
                    sys.executable,
                    evaluate_script,
                    "--config",
                    item["config"],
                    "--model-name",
                    str(Path(out_dir) / "checkpoints" / "final"),
                    "--test-file",
                    args.test_file,
                ]
                if args.eval_file:
                    eval_cmd.extend(["--general-file", args.eval_file])
                print("Evaluating:", " ".join(eval_cmd))
                rc = subprocess.run(eval_cmd, env=env, check=False).returncode
                if rc != 0:
                    raise SystemExit(
                        f"Evaluation for {item['name']} seed {seed} failed with rc={rc}"
                    )


if __name__ == "__main__":
    main()
