"""Daily run: refresh data, score published weeks, nowcast, ensemble, commit outputs.

Run by Windows Task Scheduler (see scripts/install_daily_task.ps1), or by hand:
    .venv\\Scripts\\python.exe scripts\\daily.py [--no-push]

Steps (each one is logged; a failure stops the later steps):
  1. run.py data      - new EIA storage, weather, grid, LNG, rigs
  2. run.py check     - score logged nowcasts against any newly published EIA week
  3. run.py nowcast   - production estimate for unreported weeks -> outputs/nowcast_log.csv
  4. run.py ensemble  - weather-range estimate                    -> outputs/ensemble_log.csv
  5. git commit outputs/ and push. Only on branch main, and only files under
     outputs/ are committed, so work in progress elsewhere is never swept in.

Log: outputs/daily_YYYY-MM-DD.log (git-ignored, like the other *.log files).
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
# Run by Task Scheduler under pythonw.exe (no console, so closing a window can't
# kill the run). Then there is no stdout, and child processes must not open
# their own console windows.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
STEPS = ["data", "check", "nowcast", "ensemble"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-push", action="store_true", help="commit locally but don't push")
    ap.add_argument("--no-commit", action="store_true", help="don't touch git at all")
    a = ap.parse_args()

    today = datetime.now().strftime("%Y-%m-%d")
    log_path = ROOT / "outputs" / f"daily_{today}.log"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}

    with open(log_path, "a", encoding="utf-8") as log:
        def say(msg: str):
            line = f"[{datetime.now():%H:%M:%S}] {msg}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        def run(args: list[str]) -> subprocess.CompletedProcess:
            p = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
            log.write(p.stdout + p.stderr)
            log.flush()
            return p

        say(f"=== daily run {today} ===")
        for step in STEPS:
            say(f"run.py {step}")
            p = run([PY, "run.py", step])
            if p.returncode != 0:
                say(f"FAILED: run.py {step} (exit {p.returncode}); stopping. See this log.")
                return p.returncode
            if step in ("check", "nowcast", "ensemble"):
                print(p.stdout, flush=True)

        if a.no_commit:
            say("done (no commit)")
            return 0
        branch = run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
        if branch != "main":
            say(f"on branch '{branch}', not main: outputs left uncommitted")
            return 0
        run(["git", "add", "outputs"])
        if run(["git", "diff", "--cached", "--quiet", "--", "outputs"]).returncode == 0:
            say("no output changes to commit")
            return 0
        p = run(["git", "commit", "-m", f"Daily run {today}", "--", "outputs"])
        if p.returncode != 0:
            say("FAILED: git commit")
            return p.returncode
        say("committed outputs")
        if not a.no_push:
            p = run(["git", "push"])
            say("pushed" if p.returncode == 0 else "FAILED: git push (commit kept locally)")
            return p.returncode
        return 0


if __name__ == "__main__":
    sys.exit(main())
