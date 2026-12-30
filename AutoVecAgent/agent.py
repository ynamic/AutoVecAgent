"""AutoVecAgent coordinator and LangGraph optimization loop."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "deepagents"))

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

from prompts import (
    COORDINATOR_PROMPT,
    FEEDBACK_PROMPT,
    LOOP_ANALYSIS_PROMPT,
    PERFORMANCE_PROMPT,
    TRANSFORMATION_PROMPT,
    VERIFY_DRIVER_PROMPT,
    ITERATION_RULES,
)

AGENT_PLAN_BASE_URL = "https://ark.cn-beijing.volces.com/api/plan/v3"
AGENT_PLAN_MODEL = "ark-code-latest"
TEST_CASE_DIR = PROJECT_ROOT / "test_case"
HARNESS = PROJECT_ROOT / "harness.py"
load_dotenv(PROJECT_ROOT / ".env")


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
    if accepted or iteration >= state["max_iterations"]:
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


def build_graph(model: Any):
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
    return graph.compile()


def make_auto_vectorize(model: Any):
    @tool
    def auto_vectorize(
        source_path: str,
        work_dir: str,
        seed: int = 2026,
        max_iterations: int = 10,
        min_speedup: float = 1.05,
    ) -> dict[str, Any]:
        """Optimize one C source file with compile, differential, sanitizer, and benchmark gates."""
        source = resolve_workspace_path(source_path)
        work = resolve_workspace_path(work_dir)
        prefix = f"{shlex.quote(sys.executable)} {shlex.quote(str(HARNESS))}"
        return build_graph(model).invoke({
            "source_path": str(source), "work_dir": str(work), "seed": seed, "max_iterations": max_iterations,
            "min_speedup": min_speedup,
            "verify_command": f"{prefix} verify --baseline {work}/baseline.c --candidate {work}/candidate.c --work-dir {work} --seed {seed}",
            "sanitize_command": f"{prefix} sanitize --baseline {work}/baseline.c --candidate {work}/candidate.c --work-dir {work} --seed {seed}",
            "benchmark_command": f"{prefix} benchmark --baseline {work}/baseline.c --candidate {work}/candidate.c --work-dir {work} --seed {seed} --min-speedup {min_speedup}",
        })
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
    args = parser.parse_args()
    agent = create_agent()
    cases = choose_cases(args.source, args.run_all, args.seed)
    for index, case in enumerate(cases):
        run_seed = args.seed + index
        work_dir = (PROJECT_ROOT / args.work_dir / f"{case.stem}-{run_seed}").resolve()
        prompt = (f"Optimize {case.resolve()} with seed={run_seed}. Use work_dir={work_dir}. "
                  f"Call auto_vectorize with source_path={case.resolve()}, work_dir={work_dir}, "
                  f"seed={run_seed}, max_iterations={args.max_iterations}, min_speedup={args.min_speedup}.")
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
