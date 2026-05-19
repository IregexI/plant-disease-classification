from __future__ import annotations
import argparse, subprocess, sys, yaml
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline_resnet.yaml")
    parser.add_argument("--experiments", default="configs/experiments_to_run.yaml")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    exp_cfg = yaml.safe_load(Path(args.experiments).read_text(encoding="utf-8"))
    common = exp_cfg.get("common", {})
    for exp in exp_cfg["experiments"]:
        cmd = [sys.executable, "src/train.py", "--config", args.config, "--model_name", exp["model_name"]]
        if "epochs" in common:
            cmd += ["--epochs", str(common["epochs"])]
        if args.smoke_test:
            cmd.append("--smoke_test")
        print("RUN:", " ".join(cmd))
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
