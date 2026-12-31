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

from harness import run_paired_benchmark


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
    result = read_json(run_dir / "result.json")
    if result and not benchmark:
        benchmark = result.get("evaluation", {})
    if result and not verification:
        evaluation = result.get("evaluation", {})
        if isinstance(evaluation, dict):
            verification = {
                "passed": evaluation.get("verification_passed", False),
                "differential": evaluation.get("verification", {}),
                "sanitizer": evaluation.get("sanitizer", {}),
            }
    history = read_history(run_dir / "history.jsonl")
    if not history:
        history = read_history(run_dir / "evolution_history.jsonl")
    latest = history[-1] if history else {}
    run_config = read_json(run_dir / "run.json")
    return {
        "case": case.name,
        "source": str(case),
        "work_dir": str(run_dir),
        "exit_code": None if process is None else process.returncode,
        "iterations": len(history),
        "accepted": bool(result.get("accepted", latest.get("accepted", False))),
        "verification_passed": bool(verification.get("passed", False)),
        "differential_passed": bool(verification.get("differential", {}).get("passed", False)),
        "sanitizer_passed": bool(verification.get("sanitizer", {}).get("passed", False)),
        "benchmark_passed": bool(benchmark.get("passed", False)),
        "speedup": benchmark.get("speedup"),
        "baseline_p95_ms": benchmark.get("baseline_p95_ms"),
        "candidate_p95_ms": benchmark.get("candidate_p95_ms"),
        "min_speedup": benchmark.get("min_speedup"),
        "seed": run_config.get("seed"),
        "search_mode": run_config.get("search_mode", "single"),
        "variation_mode": run_config.get("variation_mode", "single"),
        "error": error,
    }


def print_summary(item: dict[str, Any]) -> None:
    speedup = item["speedup"]
    speedup_text = "-" if speedup is None else f"{float(speedup):.2f}x"
    print(
        f"{item['case']:<24} "
        f"iterations={item['iterations']:<2} "
        f"variation={item.get('variation_mode', '-'):<14} "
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
    parser.add_argument("--budget", type=int, default=10,
                        help="optimization rounds per case, default: 10")
    parser.add_argument("--min-speedup", type=float, default=1.05,
                        help="minimum accepted speedup, default: 1.05")
    parser.add_argument("--search-mode", choices=["single", "evolutionary", "compare"], default="single",
                        help="single, evolutionary, or compare both strategies")
    parser.add_argument("--population-size", type=int, default=8,
                        help="evolutionary population size, default: 8")
    parser.add_argument("--elite-count", type=int, default=2,
                        help="evolutionary elites, default: 2")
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
    if args.search_mode in {"evolutionary", "compare"} and args.population_size < 2:
        parser.error("--population-size must be at least 2")
    if args.search_mode in {"evolutionary", "compare"} and (args.elite_count < 0 or args.elite_count >= args.population_size):
        parser.error("--elite-count must be non-negative and smaller than population size")

    try:
        cases = selected_cases(args.case, args.all)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    work_root = Path(args.work_dir).expanduser()
    if not work_root.is_absolute():
        work_root = PROJECT_ROOT / work_root
    work_root = work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    strategies = [("evolutionary", "full"), ("single", "")]
    if args.search_mode != "compare":
        strategies = [(args.search_mode, "full" if args.search_mode == "evolutionary" else "")]
    print(
        f"cases={len(cases)} budget={args.budget} min_speedup={args.min_speedup:.2f} "
        f"seed={args.seed} modes={','.join(mode for mode, _ in strategies)}"
    )
    results: list[dict[str, Any]] = []
    had_process_error = False
    total_runs = len(cases) * len(strategies)
    completed_runs = 0
    for index, case in enumerate(cases):
        run_seed = args.seed + index
        for search_mode, variation_mode in strategies:
            run_number = completed_runs + 1
            print(
                f"[{run_number}/{total_runs}] running case={case.name} mode={search_mode} seed={run_seed}",
                flush=True,
            )
            mode_root = work_root / search_mode if args.search_mode == "compare" else work_root
            run_dir = mode_root / f"{case.stem}-{run_seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            max_iterations = args.budget * args.population_size if search_mode == "single" and args.search_mode == "compare" else args.budget
            command = [
                agent_python(), str(AGENT), str(case),
                "--seed", str(run_seed), "--max-iterations", str(max_iterations),
                "--min-speedup", str(args.min_speedup), "--search-mode", search_mode,
                "--population-size", str(args.population_size),
                "--max-generations", str(args.budget), "--elite-count", str(args.elite_count),
                "--work-dir", str(mode_root),
            ]
            if variation_mode:
                command.extend(["--variation-mode", variation_mode])
            if args.search_mode == "compare":
                command.append("--continue-after-accept")
            try:
                process = subprocess.run(
                    command, cwd=PROJECT_ROOT, capture_output=True, text=True,
                    timeout=args.timeout, check=False,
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
            result["search_mode"] = search_mode
            result["variation_mode"] = variation_mode
            result["remaining_budget"] = max(0, max_iterations - result["iterations"])
            results.append(result)
            print_summary(result)
            completed_runs += 1

    comparisons: list[dict[str, Any]] = []
    paired_benchmarks: list[dict[str, Any]] = []
    if args.search_mode == "compare":
        grouped: dict[str, dict[str, dict[str, Any]]] = {}
        for result in results:
            grouped.setdefault(result["source"], {})[result["search_mode"]] = result
        for source, group in sorted(grouped.items()):
            evolutionary = group.get("evolutionary", {})
            single = group.get("single", {})
            evolutionary_speedup = evolutionary.get("speedup")
            single_speedup = single.get("speedup")
            paired: dict[str, Any] = {}
            if evolutionary.get("work_dir") and single.get("work_dir"):
                evolutionary_candidate = Path(evolutionary["work_dir"]) / "optimized.c"
                single_candidate = Path(single["work_dir"]) / "optimized.c"
                baseline = Path(evolutionary["work_dir"]) / "baseline.c"
                if baseline.is_file() and evolutionary_candidate.is_file() and single_candidate.is_file():
                    paired_dir = work_root / "paired" / Path(source).stem
                    try:
                        paired = run_paired_benchmark(
                            baseline,
                            {"evolutionary": evolutionary_candidate, "single": single_candidate},
                            paired_dir,
                            int(evolutionary.get("seed") or args.seed),
                            ["-O3"],
                            args.min_speedup,
                        )
                    except Exception as exc:
                        paired = {"passed": False, "stage": "exception", "error": f"{type(exc).__name__}: {exc}"}
                    (paired_dir / "paired_benchmark.json").write_text(
                        json.dumps(paired, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    paired_benchmarks.append({
                        "case": Path(source).name, "result": paired,
                    })
                    evolutionary_speedup = paired.get("candidates", {}).get("evolutionary", {}).get("speedup")
                    single_speedup = paired.get("candidates", {}).get("single", {}).get("speedup")
            comparisons.append({
                "source": source,
                "case": Path(source).name,
                "seed": evolutionary.get("seed"),
                "evolutionary_speedup": evolutionary_speedup,
                "single_speedup": single_speedup,
                "speedup_delta": None if evolutionary_speedup is None or single_speedup is None else evolutionary_speedup - single_speedup,
                "evolutionary_accepted": bool(evolutionary.get("accepted")),
                "single_accepted": bool(single.get("accepted")),
                "evolutionary_better": bool(evolutionary_speedup is not None and single_speedup is not None and evolutionary_speedup > single_speedup),
                "paired": bool(paired),
            })

    summary = {
        "budget": args.budget,
        "search_mode": args.search_mode,
        "population_size": args.population_size,
        "elite_count": args.elite_count,
        "min_speedup": args.min_speedup,
        "p95_limit": 1.05,
        "seed": args.seed,
        "results": results,
        "comparisons": comparisons,
        "paired_benchmarks": paired_benchmarks,
    }
    (work_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary={work_root / 'summary.json'}")
    return 1 if had_process_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
