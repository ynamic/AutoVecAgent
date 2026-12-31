"""AutoVecAgent coordinator and LangGraph optimization loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "deepagents"))

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

from evolution import (
    EvolutionConfig,
    Genome,
    Individual,
    accepted as evolution_accepted,
    crossover_genomes,
    deduplicate_individuals,
    fitness_value,
    mutate_genome,
    ranking_key,
    seed_genomes,
    select_elites,
    source_digest,
    tournament,
)
from harness import evaluate_candidate, run_benchmark

from prompts import (
    COORDINATOR_PROMPT,
    FEEDBACK_PROMPT,
    LOOP_ANALYSIS_PROMPT,
    PERFORMANCE_PROMPT,
    TRANSFORMATION_PROMPT,
    VERIFY_DRIVER_PROMPT,
    ITERATION_RULES,
    EVOLUTION_GENOME_PROMPT,
    EVOLUTION_MATERIALIZATION_PROMPT,
    ALIAS_ANALYSIS_PROMPT,
    PERFORMANCE_ANALYSIS_PROMPT,
)

AGENT_PLAN_BASE_URL = "https://ark.cn-beijing.volces.com/api/plan/v3"
AGENT_PLAN_MODEL = "ark-code-latest"
TEST_CASE_DIR = PROJECT_ROOT / "test_case"
HARNESS = PROJECT_ROOT / "harness.py"
load_dotenv(PROJECT_ROOT / ".env")


def merge_fanout_results(
    current: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Reducer for Send fan-out results with an explicit generation reset."""

    if isinstance(update, dict) and "__replace__" in update:
        return list(update["__replace__"])
    return list(current or []) + list(update or [])


class VectorizerState(TypedDict, total=False):
    source_path: str
    work_dir: str
    source_code: str
    candidate_code: str
    best_code: str
    compiler_feedback: str
    loop_analysis: str
    verification: dict[str, Any]
    benchmark: dict[str, Any]
    feedback_report: str
    compile_result: dict[str, Any]
    iteration: int
    max_iterations: int
    seed: int
    verify_command: str
    sanitize_command: str
    benchmark_command: str
    min_speedup: float
    accepted: bool
    status: str
    reason: str
    history: list[dict[str, Any]]
    best_source_path: str


class EvolutionState(TypedDict, total=False):
    source_path: str
    work_dir: str
    source_code: str
    generation: int
    max_generations: int
    population_size: int
    elite_count: int
    mutation_rate: float
    crossover_rate: float
    immigrant_rate: float
    variation_mode: str
    stop_on_accept: bool
    ever_accepted: bool
    seed: int
    min_speedup: float
    p95_limit: float
    population: list[dict[str, Any]]
    archive: list[dict[str, Any]]
    history: list[dict[str, Any]]
    best_code: str
    best_evaluation: dict[str, Any]
    best_source_path: str
    loop_analysis: str
    compiler_feedback: str
    accepted: bool
    status: str
    reason: str
    analysis_results: Annotated[list[dict[str, Any]], merge_fanout_results]
    materialized_results: Annotated[list[dict[str, Any]], merge_fanout_results]
    candidate_results: Annotated[list[dict[str, Any]], merge_fanout_results]


class RoleAgent:
    """A focused model role used by a LangGraph node."""

    def __init__(self, model: Any, instructions: str) -> None:
        self.model = model
        self.instructions = instructions

    def invoke(self, task: str) -> str:
        prompt = f"{self.instructions}\n\n{task}" if self.instructions else task
        response = self.model.invoke(prompt)
        return response_text(response)


def response_text(response: Any) -> str:
    content = response.content if hasattr(response, "content") else response
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(item.get("text", "") if isinstance(item, dict) else str(item) for item in content)
    return str(content)


def extract_source(text: str) -> str:
    blocks = re.findall(r"```(?:c|cpp|c\+\+)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def run(command: str, work_dir: str, env: dict[str, str]) -> dict[str, Any]:
    try:
        result = subprocess.run(
            shlex.split(command),
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": -1, "stdout": "", "stderr": str(exc), "passed": False}
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr, "passed": result.returncode == 0}


def last_json(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def save_json(work_dir: str, filename: str, value: Any) -> None:
    Path(work_dir, filename).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def append_jsonl(work_dir: str, filename: str, value: Any) -> None:
    path = Path(work_dir, filename)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


def create_checkpointer(work_dir: str | Path | None) -> Any:
    """Create a persistent LangGraph checkpoint when the SQLite extra exists."""

    if work_dir is None:
        return None
    path = Path(work_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        connection = sqlite3.connect(str(path / "graph.sqlite"), check_same_thread=False)
        checkpointer = SqliteSaver(connection)
        checkpointer.setup()
        return checkpointer
    except (ImportError, ModuleNotFoundError):
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()


def resolve_workspace_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        return (PROJECT_ROOT / path).resolve()
    resolved = path.resolve()
    if resolved == PROJECT_ROOT or PROJECT_ROOT in resolved.parents or path.exists():
        return resolved
    return (PROJECT_ROOT / path.relative_to(path.anchor)).resolve()


def prepare(state: VectorizerState) -> dict[str, Any]:
    work_dir = Path(state["work_dir"]).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    source = Path(state["source_path"]).resolve()
    code = source.read_text(encoding="utf-8")
    (work_dir / "source.c").write_text(code, encoding="utf-8")
    save_json(work_dir, "run.json", {
        "source": str(source),
        "search_mode": "single",
        "variation_mode": "single",
        "seed": state["seed"],
        "max_iterations": state["max_iterations"],
        "min_speedup": state.get("min_speedup", 1.05),
    })
    return {
        "source_path": str(source),
        "work_dir": str(work_dir),
        "source_code": code,
        "candidate_code": code,
        "best_code": code,
        "iteration": 0,
        "history": [],
        "status": "running",
    }


def compile_code(code: str, output: Path) -> dict[str, Any]:
    source = output.with_suffix(".c")
    source.write_text(code, encoding="utf-8")
    command = [
        "clang", "-std=c11", "-O3", "-include", "stdbool.h", "-include", "math.h", "-S", "-emit-llvm",
        "-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize", "-Rpass-analysis=loop-vectorize",
        str(source), "-o", str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return {"passed": result.returncode == 0, "returncode": result.returncode, "stdout": result.stdout,
            "stderr": result.stderr, "source": str(source), "output": str(output)}


def analyze(state: VectorizerState, role: RoleAgent) -> dict[str, Any]:
    result = compile_code(state["best_code"], Path(state["work_dir"]) / "analysis.ll")
    analysis = role.invoke(
        f"Original source:\n```c\n{state['source_code']}\n```\n\nCurrent best source:\n```c\n"
        f"{state['best_code']}\n```\n\nClang feedback:\n{result['stderr']}"
    )
    save_json(state["work_dir"], "compiler_feedback.json", result)
    save_json(state["work_dir"], "loop_analysis.json", {"report": analysis})
    return {"compiler_feedback": result["stderr"], "compile_result": result, "loop_analysis": analysis}


def transform(state: VectorizerState, role: RoleAgent) -> dict[str, Any]:
    prompt = TRANSFORMATION_PROMPT.format(
        compiler_feedback=state.get("compiler_feedback", ""), loop_analysis=state.get("loop_analysis", ""),
        verification=json.dumps(state.get("verification", {}), ensure_ascii=False),
        benchmark=json.dumps(state.get("benchmark", {}), ensure_ascii=False), source_code=state["source_code"],
        best_code=state["best_code"], feedback_report=state.get("feedback_report", ""), iterate_rules=ITERATION_RULES,
    )
    candidate = extract_source(role.invoke(prompt))
    if not candidate or candidate.strip() == state["best_code"].strip():
        return {"candidate_code": state["best_code"], "accepted": False, "reason": "no changed candidate"}
    return {"candidate_code": candidate, "accepted": True}


def verify(state: VectorizerState, role: RoleAgent) -> dict[str, Any]:
    work_dir = Path(state["work_dir"])
    baseline = work_dir / "baseline.c"
    candidate = work_dir / "candidate.c"
    baseline.write_text(state["source_code"], encoding="utf-8")
    candidate.write_text(state["candidate_code"], encoding="utf-8")
    env = os.environ.copy()
    differential = run(state["verify_command"], state["work_dir"], env)
    sanitizer = run(state["sanitize_command"], state["work_dir"], env)
    differential_json = last_json(differential["stdout"])
    sanitizer_json = last_json(sanitizer["stdout"])
    differential.update(differential_json)
    sanitizer.update(sanitizer_json)
    result = {
        "passed": differential.get("returncode") == 0 and differential_json.get("passed") is True
        and sanitizer.get("returncode") == 0 and sanitizer_json.get("passed") is True,
        "differential": differential,
        "sanitizer": sanitizer,
    }
    save_json(state["work_dir"], "verification.json", result)
    review = role.invoke(VERIFY_DRIVER_PROMPT + f"\n\nObserved result:\n{json.dumps(result, ensure_ascii=False)}")
    return {"verification": {**result, "review": review}}


def benchmark(state: VectorizerState, role: RoleAgent) -> dict[str, Any]:
    result = run(
        state["benchmark_command"], state["work_dir"],
        os.environ.copy(),
    )
    result.update(last_json(result["stdout"]))
    save_json(state["work_dir"], "benchmark.json", result)
    review = role.invoke(
        PERFORMANCE_PROMPT
        + f"\nConfigured minimum speedup: {state.get('min_speedup', 1.05)}"
        + f"\n\nMeasured result:\n{json.dumps(result, ensure_ascii=False)}"
    )
    return {"benchmark": {**result, "review": review}}


def feedback(state: VectorizerState, role: RoleAgent) -> dict[str, Any]:
    prompt = FEEDBACK_PROMPT.format(
        source_code=state.get("source_code", ""), candidate_code=state.get("candidate_code", ""),
        compiler_feedback=state.get("compiler_feedback", ""),
        verification=json.dumps(state.get("verification", {}), ensure_ascii=False),
        benchmark=json.dumps(state.get("benchmark", {}), ensure_ascii=False),
    )
    report = role.invoke(prompt)
    Path(state["work_dir"], "feedback.txt").write_text(report, encoding="utf-8")
    return {"feedback_report": report}


def decide(state: VectorizerState) -> dict[str, Any]:
    compile_passed = state.get("compile_result", {}).get("passed") is True
    accepted = compile_passed and state.get("accepted") is True and state.get("verification", {}).get("passed") is True \
        and state.get("benchmark", {}).get("passed") is True
    iteration = state["iteration"] + 1
    history = list(state.get("history", []))
    (Path(state["work_dir"]) / f"candidate_{iteration}.c").write_text(state["candidate_code"], encoding="utf-8")
    history.append({"iteration": iteration, "accepted": accepted, "speedup": state.get("benchmark", {}).get("speedup"),
                    "verification_passed": state.get("verification", {}).get("passed") is True,
                    "compiler_passed": compile_passed})
    run_dir = Path(state["work_dir"])
    if (accepted and state.get("stop_on_accept", True)) or iteration >= state["max_iterations"]:
        best_code = state["candidate_code"] if accepted else state["best_code"]
        best_path = run_dir / "optimized.c"
        best_path.write_text(best_code, encoding="utf-8")
        (run_dir / "history.jsonl").write_text("\n".join(json.dumps(item) for item in history) + "\n", encoding="utf-8")
        return {"best_code": best_code, "candidate_code": best_code, "accepted": accepted, "iteration": iteration,
                "history": history, "status": "finished", "reason": "candidate accepted by all gates" if accepted else "no candidate passed all gates",
                "best_source_path": str(best_path)}
    return {"candidate_code": state["best_code"], "iteration": iteration, "history": history, "status": "running",
            "reason": "candidate rejected, retrying"}


def route(state: VectorizerState) -> str:
    return "finish" if state.get("status") == "finished" else "continue"


def _json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response."""

    blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidates = blocks + [text]
    for candidate in candidates:
        candidate = candidate.strip()
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def _materialize_genome(
    state: EvolutionState,
    genome: Genome,
    role: RoleAgent,
) -> tuple[str, str]:
    """Ask the model to turn a genome into source, returning source and error."""

    if not genome.operations:
        return state["source_code"], ""
    prompt = EVOLUTION_MATERIALIZATION_PROMPT.format(
        genome=json.dumps(genome.to_dict(), ensure_ascii=False, indent=2),
        analysis=(state.get("compiler_feedback", "") + "\n" + state.get("loop_analysis", "")),
        source_code=state["source_code"],
    )
    try:
        response = role.invoke(prompt)
        append_jsonl(state["work_dir"], "llm_calls.jsonl", {
            "stage": "materialize",
            "genome": genome.to_dict(),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "response": response,
        })
        source = extract_source(response)
    except Exception as exc:  # model failure becomes a rejected individual
        append_jsonl(state["work_dir"], "llm_calls.jsonl", {
            "stage": "materialize", "genome": genome.to_dict(),
            "error": f"{type(exc).__name__}: {exc}",
        })
        return "", f"{type(exc).__name__}: {exc}"
    if not source:
        return "", "model returned an empty source"
    return source, ""


def _llm_genome_proposal(
    state: EvolutionState,
    role: RoleAgent,
    base_hash: str,
    context: str = "",
) -> Genome | None:
    """Ask the model for one source-aware genome proposal."""

    try:
        prompt = EVOLUTION_GENOME_PROMPT.format(
            analysis=(state.get("loop_analysis", "") + "\n" + context),
            source_code=state["source_code"],
        )
        response = role.invoke(prompt)
        append_jsonl(state["work_dir"], "llm_calls.jsonl", {
            "stage": "genome_proposal",
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "response": response,
        })
        proposal = _json_object(response)
        if proposal.get("operations"):
            return Genome.from_dict({"base_source_hash": base_hash, "operations": proposal["operations"]})
    except Exception as exc:
        append_jsonl(state["work_dir"], "llm_calls.jsonl", {
            "stage": "genome_proposal", "error": f"{type(exc).__name__}: {exc}",
        })
        return None
    return None


def evolution_prepare(state: EvolutionState) -> dict[str, Any]:
    work_dir = Path(state["work_dir"]).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    source = Path(state["source_path"]).resolve()
    code = source.read_text(encoding="utf-8")
    (work_dir / "source.c").write_text(code, encoding="utf-8")
    (work_dir / "baseline.c").write_text(code, encoding="utf-8")
    save_json(work_dir, "run.json", {
        "source": str(source),
        "search_mode": "evolutionary",
        "variation_mode": state.get("variation_mode", "full"),
        "stop_on_accept": state.get("stop_on_accept", True),
        "seed": state["seed"],
        "max_generations": state["max_generations"],
        "population_size": state["population_size"],
        "min_speedup": state.get("min_speedup", 1.05),
    })
    return {
        "source_path": str(source),
        "work_dir": str(work_dir),
        "source_code": code,
        "generation": 0,
        "population": [],
        "archive": [],
        "history": [],
        "best_code": code,
        "status": "running",
        "accepted": False,
        "ever_accepted": False,
    }


def evolution_compile_baseline(state: EvolutionState) -> dict[str, Any]:
    """Compile the baseline once before parallel analysis branches."""

    result = compile_code(state["source_code"], Path(state["work_dir"]) / "analysis.ll")
    save_json(state["work_dir"], "compiler_feedback.json", result)
    return {"compiler_feedback": result["stderr"]}


def dispatch_analysis(state: EvolutionState) -> list[Send]:
    """Fan out independent compiler, dependence, and performance analysis tasks."""

    source = f"```c\n{state['source_code']}\n```"
    context = f"\n\nClang feedback:\n{state.get('compiler_feedback', '')}"
    prompts = {
        "loop": LOOP_ANALYSIS_PROMPT + f"\n\nSource:\n{source}{context}",
        "alias": ALIAS_ANALYSIS_PROMPT + f"\n\nSource:\n{source}{context}",
        "performance": PERFORMANCE_ANALYSIS_PROMPT + f"\n\nSource:\n{source}{context}",
    }
    return [Send("analyze_role", {"kind": kind, "prompt": prompt}) for kind, prompt in prompts.items()]


def analyze_role_task(task: dict[str, Any], role: RoleAgent) -> dict[str, Any]:
    try:
        report = role.invoke(task["prompt"])
        return {"analysis_results": [{"kind": task["kind"], "report": report, "passed": True}]}
    except Exception as exc:
        return {"analysis_results": [{
            "kind": task["kind"], "report": "", "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }]}


def collect_analysis(state: EvolutionState) -> dict[str, Any]:
    reports = sorted(state.get("analysis_results", []), key=lambda item: item.get("kind", ""))
    analysis = "\n\n".join(
        f"## {item.get('kind', 'analysis')}\n{item.get('report', '')}"
        for item in reports
    )
    save_json(state["work_dir"], "loop_analysis.json", {"reports": reports, "report": analysis})
    return {
        "loop_analysis": analysis,
        "analysis_results": {"__replace__": []},
    }


def evolution_seed(state: EvolutionState, role: RoleAgent) -> dict[str, Any]:
    rng = random.Random(state["seed"])
    base_hash = source_digest(state["source_code"])
    genomes = seed_genomes(base_hash, state["population_size"], rng)
    # Give the model one opportunity to add a source-specific seed. The fixed
    # templates remain available when the response is malformed or unavailable.
    proposed = _llm_genome_proposal(state, role, base_hash)
    if proposed is not None and proposed.digest not in {item.digest for item in genomes}:
        genomes[-1] = proposed

    population: list[dict[str, Any]] = []
    for index, genome in enumerate(genomes[: state["population_size"]]):
        individual = Individual(
            identifier=f"g0-{index}", generation=0, genome=genome,
        )
        population.append(individual.to_dict())
    return {"population": population}


def dispatch_materialization(state: EvolutionState) -> list[Send]:
    """Fan out one LangGraph task for every genome in the current population."""

    return [
        Send("materialize_candidate", {
            "candidate": item,
            "source_code": state["source_code"],
            "work_dir": state["work_dir"],
            "compiler_feedback": state.get("compiler_feedback", ""),
            "loop_analysis": state.get("loop_analysis", ""),
        })
        for item in state.get("population", [])
    ]


def materialize_candidate(task: dict[str, Any], role: RoleAgent) -> dict[str, Any]:
    """Materialize one genome in a Send branch."""

    payload = dict(task["candidate"])
    if payload.get("source_code"):
        return {"materialized_results": [payload]}
    genome = Genome.from_dict(payload["genome"])
    minimal_state: EvolutionState = {
        "source_code": task["source_code"],
        "work_dir": task["work_dir"],
        "compiler_feedback": task.get("compiler_feedback", ""),
        "loop_analysis": task.get("loop_analysis", ""),
    }
    source_code, failure = _materialize_genome(minimal_state, genome, role)
    payload["source_code"] = source_code
    payload["failure"] = failure
    return {"materialized_results": [payload]}


def collect_materialized(state: EvolutionState) -> dict[str, Any]:
    """Join materialization branches and restore population order."""

    by_id = {item["identifier"]: item for item in state.get("materialized_results", [])}
    population = [by_id.get(item["identifier"], item) for item in state.get("population", [])]
    return {
        "population": population,
        "materialized_results": {"__replace__": []},
    }


def dispatch_evaluation(state: EvolutionState) -> list[Send]:
    """Fan out one cheap compile/verify/sanitize task per materialized candidate."""

    return [
        Send("evaluate_candidate", {
            "candidate": item,
            "source_code": state["source_code"],
            "work_dir": state["work_dir"],
            "seed": state["seed"],
            "min_speedup": state.get("min_speedup", 1.05),
        })
        for item in state.get("population", [])
    ]


def evaluate_candidate_task(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one candidate branch before the controlled benchmark phase."""

    candidate = _evaluate_individual({
        "source_code": task["source_code"],
        "work_dir": task["work_dir"],
        "seed": task["seed"],
        "min_speedup": task.get("min_speedup", 1.05),
    }, task["candidate"], run_benchmark_stage=False)
    return {"candidate_results": [candidate]}


def _evaluate_individual(
    state: EvolutionState,
    payload: dict[str, Any],
    run_benchmark_stage: bool = True,
) -> dict[str, Any]:
    individual = Individual(
        identifier=payload["identifier"],
        generation=int(payload["generation"]),
        genome=Genome.from_dict(payload["genome"]),
        source_code=payload.get("source_code", ""),
        parent_ids=tuple(payload.get("parent_ids", [])),
        failure=payload.get("failure", ""),
    )
    candidate_dir = Path(state["work_dir"]) / f"generation_{individual.generation}" / individual.identifier
    candidate_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = candidate_dir / "candidate.c"
    candidate_path.write_text(individual.source_code, encoding="utf-8")
    baseline_path = Path(state["work_dir"]) / "baseline.c"
    if individual.failure or not individual.source_code:
        evaluation = {
            "compile_passed": False,
            "verification_passed": False,
            "sanitizer_passed": False,
            "benchmark_passed": False,
            "failure_stage": "materialization",
            "error": individual.failure or "empty candidate source",
            "passed": False,
        }
    else:
        try:
            evaluation = evaluate_candidate(
                baseline_path,
                candidate_path,
                candidate_dir,
                int(state["seed"]) + individual.generation,
                float(state.get("min_speedup", 1.05)),
                run_benchmark_stage=run_benchmark_stage,
            )
        except Exception as exc:
            evaluation = {
                "compile_passed": False,
                "verification_passed": False,
                "sanitizer_passed": False,
                "benchmark_passed": False,
                "failure_stage": "evaluation_exception",
                "error": f"{type(exc).__name__}: {exc}",
                "passed": False,
            }
    individual.evaluation = evaluation
    individual.evaluation["source_changed"] = bool(
        individual.source_code.strip() != state["source_code"].strip()
    )
    return individual.to_dict()


def benchmark_population(state: EvolutionState) -> dict[str, Any]:
    """Run the expensive benchmark stage after fan-in, one candidate at a time."""

    order = {
        item["identifier"]: index
        for index, item in enumerate(state.get("population", []))
    }
    evaluated = sorted(
        state.get("candidate_results", []),
        key=lambda item: order.get(item.get("identifier", ""), len(order)),
    )
    for item in evaluated:
        evaluation = item["evaluation"]
        candidate_dir = Path(state["work_dir"]) / f"generation_{item['generation']}" / item["identifier"]
        if evaluation.get("benchmark_skipped"):
            try:
                benchmark = run_benchmark(
                    Path(state["work_dir"]) / "baseline.c",
                    candidate_dir / "candidate.c",
                    candidate_dir,
                    int(state["seed"]) + int(item["generation"]),
                    ["-O3"],
                    float(state.get("min_speedup", 1.05)),
                )
            except Exception as exc:
                benchmark = {
                    "passed": False,
                    "stage": "exception",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            evaluation["benchmark"] = benchmark
            evaluation["benchmark_passed"] = bool(benchmark.get("passed"))
            for key in ("min_speedup", "p95_limit", "baseline_ms", "candidate_ms", "baseline_p95_ms", "candidate_p95_ms", "speedup", "samples"):
                if key in benchmark:
                    evaluation[key] = benchmark[key]
            evaluation["failure_stage"] = "" if evaluation["benchmark_passed"] else "benchmark"
            evaluation["passed"] = evaluation["benchmark_passed"]
            evaluation.pop("benchmark_skipped", None)
        evaluation["fitness"] = fitness_value(evaluation)
        save_json(candidate_dir, "evaluation.json", evaluation)
    save_json(state["work_dir"], f"population_{state['generation']}.json", evaluated)
    return {
        "population": evaluated,
        "candidate_results": {"__replace__": []},
    }


def evolution_update_archive(state: EvolutionState) -> dict[str, Any]:
    individuals = [
        Individual(
            identifier=item["identifier"], generation=int(item["generation"]),
            genome=Genome.from_dict(item["genome"]), source_code=item.get("source_code", ""),
            parent_ids=tuple(item.get("parent_ids", [])), evaluation=dict(item.get("evaluation", {})),
            failure=item.get("failure", ""),
        )
        for item in state.get("population", [])
    ]
    individuals = deduplicate_individuals(individuals)
    elites = select_elites(individuals, 1)
    archive = list(state.get("archive", []))
    if elites:
        best = elites[0]
        archive.append(best.to_dict())
        best_evaluation = best.evaluation
    else:
        best_evaluation = {}
    config = EvolutionConfig(
        min_speedup=float(state.get("min_speedup", 1.05)),
        p95_limit=float(state.get("p95_limit", 1.05)),
    )
    accepted = any(evolution_accepted(item.evaluation, config) for item in individuals)
    ever_accepted = bool(state.get("ever_accepted", False) or accepted)
    accepted_items = [item for item in individuals if evolution_accepted(item.evaluation, config)]
    best_code = state["best_code"]
    best_evaluation = dict(state.get("best_evaluation", {}))
    if accepted_items:
        accepted_best = select_elites(accepted_items, 1)[0]
        if not best_evaluation or ranking_key(accepted_best.evaluation) > ranking_key(best_evaluation):
            best_code = accepted_best.source_code
            best_evaluation = accepted_best.evaluation
    history = list(state.get("history", []))
    history.append({
        "generation": state["generation"],
        "population_size": len(individuals),
        "valid_count": sum(1 for item in individuals if item.evaluation.get("verification_passed") and item.evaluation.get("sanitizer_passed")),
        "accepted": accepted,
        "ever_accepted": ever_accepted,
        "best_speedup": best_evaluation.get("speedup"),
        "best_fitness": fitness_value(best_evaluation) if best_evaluation else None,
    })
    save_json(state["work_dir"], "archive.json", archive)
    return {
        "population": [item.to_dict() for item in individuals],
        "archive": archive,
        "history": history,
        "best_code": best_code,
        "best_evaluation": best_evaluation,
        "accepted": accepted,
        "ever_accepted": ever_accepted,
    }


def evolution_route(state: EvolutionState) -> str:
    if int(state.get("generation", 0)) + 1 >= int(state["max_generations"]):
        return "finish"
    if state.get("stop_on_accept", True) and state.get("accepted"):
        return "finish"
    return "continue"


def evolution_reproduce(state: EvolutionState, role: RoleAgent) -> dict[str, Any]:
    rng = random.Random(int(state["seed"]) + int(state["generation"]) + 1)
    current = [
        Individual(
            identifier=item["identifier"], generation=int(item["generation"]),
            genome=Genome.from_dict(item["genome"]), source_code=item.get("source_code", ""),
            parent_ids=tuple(item.get("parent_ids", [])), evaluation=dict(item.get("evaluation", {})),
            failure=item.get("failure", ""),
        )
        for item in state.get("population", [])
    ]
    elite_count = min(int(state.get("elite_count", 2)), len(current))
    generation = int(state["generation"]) + 1
    variation_mode = state.get("variation_mode", "full")
    if variation_mode == "none":
        next_generation = [Individual(
            identifier=f"g{generation}-replay-{index}", generation=generation,
            genome=item.genome, source_code=item.source_code,
            parent_ids=(item.identifier,),
        ) for index, item in enumerate(current[: int(state["population_size"])])]
        return {"population": [item.to_dict() for item in next_generation], "generation": generation, "accepted": False}

    elites = select_elites(current, elite_count)
    next_generation: list[Individual] = []
    for index, elite in enumerate(elites):
        next_generation.append(Individual(
            identifier=f"g{generation}-elite-{index}", generation=generation,
            genome=elite.genome, source_code=elite.source_code,
            parent_ids=(elite.identifier,),
        ))

    seen = {item.genome_hash for item in next_generation}
    crossover_rate = float(state.get("crossover_rate", 0.3))
    mutation_rate = float(state.get("mutation_rate", 0.6))
    immigrant_rate = float(state.get("immigrant_rate", 0.1))
    attempts = 0
    while len(next_generation) < int(state["population_size"]) and attempts < int(state["population_size"]) * 10:
        attempts += 1
        parent_a = tournament(current, rng)
        if rng.random() < crossover_rate:
            parent_b = tournament(current, rng)
            genome = crossover_genomes(parent_a.genome, parent_b.genome, rng)
            parents = (parent_a.identifier, parent_b.identifier)
        else:
            genome = parent_a.genome
            parents = (parent_a.identifier,)
        if rng.random() < mutation_rate:
            genome = mutate_genome(genome, rng)
        if rng.random() < immigrant_rate:
            genome = seed_genomes(genome.base_source_hash, 2, rng)[-1]
        if genome.digest in seen:
            continue
        seen.add(genome.digest)
        next_generation.append(Individual(
            identifier=f"g{generation}-c{len(next_generation)}", generation=generation,
            genome=genome, parent_ids=parents,
        ))
    return {"population": [item.to_dict() for item in next_generation], "generation": generation, "accepted": False}


def evolution_finalize(state: EvolutionState) -> dict[str, Any]:
    work_dir = Path(state["work_dir"])
    best_code = state.get("best_code") or state["source_code"]
    best_path = work_dir / "optimized.c"
    best_path.write_text(best_code, encoding="utf-8")
    (work_dir / "evolution_history.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in state.get("history", [])) + "\n",
        encoding="utf-8",
    )
    result = {
        "best_code": best_code,
        "best_source_path": str(best_path),
        "accepted": bool(state.get("ever_accepted", state.get("accepted"))),
        "evaluation": state.get("best_evaluation", {}),
        "status": "finished",
        "reason": "candidate accepted by all gates" if state.get("ever_accepted", state.get("accepted")) else "no candidate passed all gates",
    }
    save_json(work_dir, "result.json", result)
    return result


def build_evolution_graph(model: Any, work_dir: str | Path | None = None):
    analysis_role = RoleAgent(model, "")
    materialize_role = RoleAgent(model, "")
    graph = StateGraph(EvolutionState)
    graph.add_node("prepare", evolution_prepare)
    graph.add_node("compile_baseline", evolution_compile_baseline)
    graph.add_node("analyze_role", lambda task: analyze_role_task(task, analysis_role))
    graph.add_node("collect_analysis", collect_analysis)
    graph.add_node("seed_population", lambda state: evolution_seed(state, materialize_role))
    graph.add_node("collect_materialized", collect_materialized)
    graph.add_node("materialize_candidate", lambda task: materialize_candidate(task, materialize_role))
    graph.add_node("evaluate_candidate", evaluate_candidate_task)
    graph.add_node("benchmark_population", benchmark_population)
    graph.add_node("update_archive", evolution_update_archive)
    graph.add_node("reproduce_population", lambda state: evolution_reproduce(state, materialize_role))
    graph.add_node("finalize", evolution_finalize)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "compile_baseline")
    graph.add_conditional_edges("compile_baseline", dispatch_analysis, ["analyze_role"])
    graph.add_edge("analyze_role", "collect_analysis")
    graph.add_edge("collect_analysis", "seed_population")
    graph.add_conditional_edges("seed_population", dispatch_materialization, ["materialize_candidate"])
    graph.add_edge("materialize_candidate", "collect_materialized")
    graph.add_conditional_edges("collect_materialized", dispatch_evaluation, ["evaluate_candidate"])
    graph.add_edge("evaluate_candidate", "benchmark_population")
    graph.add_edge("benchmark_population", "update_archive")
    graph.add_conditional_edges(
        "update_archive", evolution_route,
        {"continue": "reproduce_population", "finish": "finalize"},
    )
    graph.add_conditional_edges("reproduce_population", dispatch_materialization, ["materialize_candidate"])
    graph.add_edge("finalize", END)
    return graph.compile(
        checkpointer=create_checkpointer(work_dir),
        name="autovec-evolution",
    )


def build_graph(model: Any, work_dir: str | Path | None = None):
    analysis_role = RoleAgent(model, LOOP_ANALYSIS_PROMPT)
    transform_role = RoleAgent(model, "")
    verification_role = RoleAgent(model, "")
    performance_role = RoleAgent(model, "")
    feedback_role = RoleAgent(model, "")
    graph = StateGraph(VectorizerState)
    graph.add_node("prepare", prepare)
    graph.add_node("analyze", lambda state: analyze(state, analysis_role))
    graph.add_node("transform", lambda state: transform(state, transform_role))
    graph.add_node("compile", lambda state: {"compile_result": compile_code(state["candidate_code"], Path(state["work_dir"]) / "candidate.ll")})
    graph.add_node("verify", lambda state: verify(state, verification_role))
    graph.add_node("benchmark", lambda state: benchmark(state, performance_role))
    graph.add_node("feedback", lambda state: feedback(state, feedback_role))
    graph.add_node("decide", decide)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "analyze")
    graph.add_edge("analyze", "transform")
    graph.add_edge("transform", "compile")
    graph.add_conditional_edges("compile", lambda state: "verify" if state.get("compile_result", {}).get("passed") else "feedback",
                                {"verify": "verify", "feedback": "feedback"})
    graph.add_edge("verify", "benchmark")
    graph.add_edge("benchmark", "feedback")
    graph.add_edge("feedback", "decide")
    graph.add_conditional_edges("decide", route, {"continue": "analyze", "finish": END})
    return graph.compile(
        checkpointer=create_checkpointer(work_dir),
        name="autovec-single",
    )


def make_auto_vectorize(model: Any):
    @tool
    def auto_vectorize(
        source_path: str,
        work_dir: str,
        seed: int = 2026,
        max_iterations: int = 10,
        min_speedup: float = 1.05,
        search_mode: str = "single",
        population_size: int = 8,
        max_generations: int = 5,
        elite_count: int = 2,
        mutation_rate: float = 0.6,
        crossover_rate: float = 0.3,
        variation_mode: str = "full",
        continue_after_accept: bool = False,
    ) -> dict[str, Any]:
        """Optimize one C source file with validation gates and optional evolutionary search."""
        source = resolve_workspace_path(source_path)
        work = resolve_workspace_path(work_dir)
        if search_mode not in {"single", "evolutionary"}:
            raise ValueError("search_mode must be 'single' or 'evolutionary'")
        if search_mode == "evolutionary":
            if variation_mode not in {"full", "none"}:
                raise ValueError("invalid variation_mode")
            if population_size < 2:
                raise ValueError("population_size must be at least 2")
            if max_generations < 1:
                raise ValueError("max_generations must be at least 1")
            if elite_count < 0 or elite_count >= population_size:
                raise ValueError("elite_count must be non-negative and smaller than population_size")
            if not 0 <= mutation_rate <= 1 or not 0 <= crossover_rate <= 1:
                raise ValueError("mutation_rate and crossover_rate must be between 0 and 1")
            graph = build_evolution_graph(model, work)
            return graph.invoke({
                "source_path": str(source), "work_dir": str(work), "seed": seed,
                "max_generations": max_generations, "population_size": population_size,
                "elite_count": elite_count, "mutation_rate": mutation_rate,
                "crossover_rate": crossover_rate, "immigrant_rate": 0.1,
                "variation_mode": variation_mode,
                "stop_on_accept": not continue_after_accept,
                "min_speedup": min_speedup, "p95_limit": 1.05,
            }, config={"configurable": {"thread_id": f"evolution-{source.stem}-{seed}"}})
        prefix = f"{shlex.quote(sys.executable)} {shlex.quote(str(HARNESS))}"
        graph = build_graph(model, work)
        return graph.invoke({
            "source_path": str(source), "work_dir": str(work), "seed": seed, "max_iterations": max_iterations,
            "min_speedup": min_speedup,
            "stop_on_accept": not continue_after_accept,
            "verify_command": f"{prefix} verify --baseline {work}/baseline.c --candidate {work}/candidate.c --work-dir {work} --seed {seed}",
            "sanitize_command": f"{prefix} sanitize --baseline {work}/baseline.c --candidate {work}/candidate.c --work-dir {work} --seed {seed}",
            "benchmark_command": f"{prefix} benchmark --baseline {work}/baseline.c --candidate {work}/candidate.c --work-dir {work} --seed {seed} --min-speedup {min_speedup}",
        }, config={"configurable": {"thread_id": f"single-{source.stem}-{seed}"}})
    return auto_vectorize


def create_agent():
    api_key = os.environ.get("VOLCENGINE_AGENTPLAN_API_KEY")
    if not api_key:
        raise RuntimeError("VOLCENGINE_AGENTPLAN_API_KEY is missing from .env")
    model = ChatOpenAI(model=os.environ.get("VOLCENGINE_AGENTPLAN_MODEL", AGENT_PLAN_MODEL),
                       api_key=api_key, base_url=AGENT_PLAN_BASE_URL,
                       temperature=0.0, timeout=60, max_retries=2, reasoning_effort="minimal")
    subagents = [
        {"name": "loop-analyzer", "description": "Analyze loop dependencies and Clang vectorization blockers.",
         "model": model, "tools": [], "system_prompt": LOOP_ANALYSIS_PROMPT},
        {"name": "code-transformer", "description": "Apply legal source transformations for auto-vectorization.",
         "model": model, "tools": [], "system_prompt": TRANSFORMATION_PROMPT},
        {"name": "differential-verifier", "description": "Review baseline/candidate semantic and sanitizer evidence.",
         "model": model, "tools": [], "system_prompt": VERIFY_DRIVER_PROMPT},
        {"name": "performance-evaluator", "description": "Review benchmark statistics and performance gates.",
         "model": model, "tools": [], "system_prompt": PERFORMANCE_PROMPT},
    ]
    return create_deep_agent(model=model, tools=[make_auto_vectorize(model)], subagents=subagents,
                             backend=FilesystemBackend(root_dir=str(PROJECT_ROOT)),
                             system_prompt=COORDINATOR_PROMPT, name="autovec-coordinator")


def choose_cases(source: str | None, run_all: bool, seed: int) -> list[Path]:
    if source:
        return [resolve_workspace_path(source)]
    cases = sorted(TEST_CASE_DIR.glob("*.c"))
    if run_all:
        return cases
    return [random.Random(seed).choice(cases)]


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoVecAgent automatic C auto-vectorization agent")
    parser.add_argument("source", nargs="?", help="a C source file, defaults to a random test_case")
    parser.add_argument("--all", action="store_true", dest="run_all")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--work-dir", default=".autovec-runs")
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--min-speedup", type=float, default=1.05)
    parser.add_argument("--search-mode", choices=["single", "evolutionary"], default="single")
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--max-generations", type=int, default=5)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.6)
    parser.add_argument("--crossover-rate", type=float, default=0.3)
    parser.add_argument("--variation-mode", choices=["full", "none"], default="full")
    parser.add_argument("--continue-after-accept", action="store_true",
                        help="use the full budget even after a candidate passes the gates")
    args = parser.parse_args()
    if args.search_mode == "evolutionary" and args.population_size < 2:
        parser.error("--population-size must be at least 2")
    if args.search_mode == "evolutionary" and args.max_generations < 1:
        parser.error("--max-generations must be at least 1")
    if args.search_mode == "evolutionary" and (args.elite_count < 0 or args.elite_count >= args.population_size):
        parser.error("--elite-count must be non-negative and smaller than population size")
    if args.search_mode == "evolutionary" and (not 0 <= args.mutation_rate <= 1 or not 0 <= args.crossover_rate <= 1):
        parser.error("mutation and crossover rates must be between 0 and 1")
    agent = create_agent()
    cases = choose_cases(args.source, args.run_all, args.seed)
    for index, case in enumerate(cases):
        run_seed = args.seed + index
        work_dir = (PROJECT_ROOT / args.work_dir / f"{case.stem}-{run_seed}").resolve()
        prompt = (f"Optimize {case.resolve()} with seed={run_seed}. Use work_dir={work_dir}. "
                  f"Call auto_vectorize with source_path={case.resolve()}, work_dir={work_dir}, "
                  f"seed={run_seed}, max_iterations={args.max_iterations}, min_speedup={args.min_speedup}, "
                  f"search_mode={args.search_mode}, population_size={args.population_size}, "
                  f"max_generations={args.max_generations}, elite_count={args.elite_count}, "
                  f"mutation_rate={args.mutation_rate}, crossover_rate={args.crossover_rate}, "
                  f"continue_after_accept={args.continue_after_accept}.")
        prompt = prompt[:-1] + f", variation_mode={args.variation_mode}."
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
            print(result["messages"][-1].content)
        except Exception as exc:
            work_dir.mkdir(parents=True, exist_ok=True)
            error = {"status": "failed", "source": str(case), "seed": run_seed, "error": f"{type(exc).__name__}: {exc}"}
            save_json(str(work_dir), "error.json", error)
            print(json.dumps(error, ensure_ascii=False))


if __name__ == "__main__":
    main()
