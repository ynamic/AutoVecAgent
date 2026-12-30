"""Run reproducible AutoVecAgent performance experiments.

Examples
--------
    python experiment.py --case s1113
    python experiment.py --case test_case/s231.c --budget 10
    python experiment.py --all --seed 2026

Each selected case gets its own optimization budget. The default acceptance gate
requires speedup >= 1.05 and keeps the existing p95 regression limit of 5%.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
TEST_CASE_DIR = PROJECT_ROOT / "test_case"
AGENT = PROJECT_ROOT / "agent.py"


def agent_python() -> str:
    """Use the active environment, with a fallback to the configured conda env."""
    if importlib.util.find_spec("dotenv") is not None:
        return sys.executable
    candidates = []
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "bin" / "python")
    candidates.append(Path.home() / "miniconda3" / "envs" / "autovec-agent" / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def output_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def resolve_case(value: str) -> Path:
    """Resolve a test-case name or path without changing the test corpus."""
    supplied = Path(value).expanduser()
    candidates = [supplied]
    if not supplied.is_absolute():
        candidates.append(PROJECT_ROOT / supplied)
        candidates.append(TEST_CASE_DIR / supplied)
        if supplied.suffix != ".c":
            candidates.append(TEST_CASE_DIR / f"{supplied}.c")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"test case not found: {value}")


def selected_cases(case_value: str | None, run_all: bool) -> list[Path]:
    if run_all:
        cases = sorted(TEST_CASE_DIR.glob("*.c"))
        if not cases:
            raise FileNotFoundError(f"no C test cases under {TEST_CASE_DIR}")
        return cases
    if case_value is None:
        raise ValueError("choose --case CASE or --all")
    return [resolve_case(case_value)]


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def read_history(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    history: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            history.append(value)
    return history


def summarize(case: Path, run_dir: Path, process: subprocess.CompletedProcess[str] | None, error: str = "") -> dict[str, Any]:
    benchmark = read_json(run_dir / "benchmark.json")
    verification = read_json(run_dir / "verification.json")
    history = read_history(run_dir / "history.jsonl")
    latest = history[-1] if history else {}
    return {
        "case": case.name,
        "source": str(case),
        "work_dir": str(run_dir),
        "exit_code": None if process is None else process.returncode,
        "iterations": len(history),
        "accepted": bool(latest.get("accepted", False)),
        "verification_passed": bool(verification.get("passed", False)),
        "differential_passed": bool(verification.get("differential", {}).get("passed", False)),
        "sanitizer_passed": bool(verification.get("sanitizer", {}).get("passed", False)),
        "benchmark_passed": bool(benchmark.get("passed", False)),
        "speedup": benchmark.get("speedup"),
        "baseline_p95_ms": benchmark.get("baseline_p95_ms"),
        "candidate_p95_ms": benchmark.get("candidate_p95_ms"),
        "min_speedup": benchmark.get("min_speedup"),
        "error": error,
    }


def print_summary(item: dict[str, Any]) -> None:
    speedup = item["speedup"]
    speedup_text = "-" if speedup is None else f"{float(speedup):.2f}x"
    print(
        f"{item['case']:<24} "
        f"iterations={item['iterations']:<2} "
        f"remaining={item.get('remaining_budget', '-'):<2} "
        f"accepted={'yes' if item['accepted'] else 'no':<3} "
        f"verify={'yes' if item['verification_passed'] else 'no':<3} "
        f"speedup={speedup_text:<7} "
        f"benchmark={'yes' if item['benchmark_passed'] else 'no'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AutoVecAgent optimization experiments")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case", help="case name such as s1113 or a .c path")
    selection.add_argument("--all", action="store_true", help="run every test case")
    parser.add_argument("--budget", "--max-iterations", dest="budget", type=int, default=10,
                        help="optimization attempts per case, default: 10")
    parser.add_argument("--min-speedup", type=float, default=1.05,
                        help="minimum accepted speedup, default: 1.05")
    parser.add_argument("--seed", type=int, default=2026, help="base seed, incremented per case")
    parser.add_argument("--work-dir", default=".autovec-experiments",
                        help="directory for run artifacts and summary.json")
    parser.add_argument("--timeout", type=int, default=3600,
                        help="per-case timeout in seconds, default: 3600")
    args = parser.parse_args()

    if args.budget < 1:
        parser.error("--budget must be at least 1")
    if args.min_speedup <= 0:
        parser.error("--min-speedup must be positive")
    if args.timeout < 1:
        parser.error("--timeout must be at least 1 second")

    try:
        cases = selected_cases(args.case, args.all)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    work_root = Path(args.work_dir).expanduser()
    if not work_root.is_absolute():
        work_root = PROJECT_ROOT / work_root
    work_root = work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    print(f"cases={len(cases)} budget={args.budget} min_speedup={args.min_speedup:.2f} seed={args.seed}")
    results: list[dict[str, Any]] = []
    had_process_error = False
    for index, case in enumerate(cases):
        run_seed = args.seed + index
        run_dir = work_root / f"{case.stem}-{run_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [
            agent_python(),
            str(AGENT),
            str(case),
            "--seed", str(run_seed),
            "--max-iterations", str(args.budget),
            "--min-speedup", str(args.min_speedup),
            "--work-dir", str(work_root),
        ]
        try:
            process = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
            (run_dir / "agent.log").write_text(
                process.stdout + ("\n[stderr]\n" + process.stderr if process.stderr else ""),
                encoding="utf-8",
            )
            if process.returncode != 0:
                had_process_error = True
            result = summarize(case, run_dir, process)
        except subprocess.TimeoutExpired as exc:
            had_process_error = True
            stdout = output_text(exc.stdout)
            stderr = output_text(exc.stderr)
            output = stdout + ("\n[stderr]\n" + stderr if stderr else "")
            (run_dir / "agent.log").write_text(output, encoding="utf-8")
            result = summarize(case, run_dir, None, f"timeout after {args.timeout}s")
        except OSError as exc:
            had_process_error = True
            result = summarize(case, run_dir, None, f"{type(exc).__name__}: {exc}")
        result["remaining_budget"] = max(0, args.budget - result["iterations"])
        results.append(result)
        print_summary(result)

    summary = {
        "budget": args.budget,
        "min_speedup": args.min_speedup,
        "p95_limit": 1.05,
        "seed": args.seed,
        "results": results,
    }
    (work_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary={work_root / 'summary.json'}")
    return 1 if had_process_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
