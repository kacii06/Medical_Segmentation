"""Run selected data-efficiency experiments sequentially."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_IDS = [f"DE{i:02d}" for i in range(1, 7)]
PROJECT = "medseg-vuhaianh-20261214"


def _next_attempt(run_id):
    match = re.fullmatch(r"(.+)-attempt(\d+)", run_id)
    if match:
        return f"{match.group(1)}-attempt{int(match.group(2)) + 1}"
    return f"{run_id}-attempt2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", choices=RUN_IDS, help="Defaults to all six runs.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    selected = args.runs or RUN_IDS
    failed = []

    for run_id in selected:
        config = ROOT / "configs" / f"{run_id}.json"
        output = (
            ROOT
            / "checkpoint"
            / "data_efficiency"
            / "models"
            / PROJECT
            / run_id
        )
        if not config.is_file():
            raise FileNotFoundError(f"Missing run config {config}; run prepare_configs.py first.")
        run_config = json.loads(config.read_text(encoding="utf-8"))
        output_run_id = run_config.get("run_id", run_id)
        output = output.parent / output_run_id
        if output.exists():
            if (output / "run_summary.json").is_file():
                raise FileExistsError(
                    f"Completed output already exists at {output}; preserving it. Select only missing experiment IDs."
                )
            previous_run_id = output_run_id
            attempt = _next_attempt(previous_run_id)
            attempt_path = output.parent / attempt
            while attempt_path.exists():
                attempt = _next_attempt(attempt)
                attempt_path = output.parent / attempt
            if args.dry_run:
                print(f"[{run_id}] would preserve incomplete {previous_run_id}; retry as {attempt}.", flush=True)
            else:
                notes_path = ROOT / "results" / "reports" / "run_attempts.json"
                notes_path.parent.mkdir(parents=True, exist_ok=True)
                notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.is_file() else []
                if not any(item.get("run_id") == previous_run_id for item in notes):
                    notes.append(
                        {
                            "experiment_id": run_id,
                            "run_id": previous_run_id,
                            "status": "incomplete_output_preserved",
                            "note": "A new attempt ID is used so the previous output is retained.",
                        }
                    )
                    notes_path.write_text(json.dumps(notes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                run_config["run_id"] = attempt
                if run_config.get("wandb_run_name"):
                    run_config["wandb_run_name"] = re.sub(
                        r"-attempt\d+$", "", run_config["wandb_run_name"]
                    ) + f"-attempt{attempt.rsplit('attempt', 1)[-1]}"
                config.write_text(json.dumps(run_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            output_run_id = attempt
            output = attempt_path
            if not args.dry_run:
                print(f"[{run_id}] preserving incomplete {previous_run_id}; retrying as {attempt}.", flush=True)
            if output.exists():
                raise FileExistsError(f"Retry output already exists at {output}; preserving it.")
        command = [sys.executable, str(ROOT / "main.py"), "-c", str(config)]
        print(f"[{run_id}] {' '.join(command)}", flush=True)
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            failed.append((run_id, result.returncode))
            if not args.continue_on_error:
                break

    if failed:
        print("Failed runs:", ", ".join(f"{run_id} (exit {code})" for run_id, code in failed))
        raise SystemExit(1)
    print("Selected runs completed successfully." if not args.dry_run else "Dry run complete.")


if __name__ == "__main__":
    main()
