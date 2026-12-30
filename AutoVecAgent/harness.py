"""Generic differential, sanitizer, and benchmark harness for C test cases.

The harness discovers one function signature, builds baseline and candidate as
separate shared libraries, and calls both through ctypes with identical inputs.
It accepts any compatible C function source.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


BUFFER_LEN = 65536
FLOAT_TOLERANCE = 1e-4

try:
    if hasattr(os, "sched_setaffinity") and os.environ.get("VECTORIZER_PIN_CPU", "1") == "1":
        os.sched_setaffinity(0, {int(os.environ.get("VECTORIZER_CPU", "0"))})
except (OSError, ValueError):
    pass


def last_json(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


@dataclass(frozen=True)
class Parameter:
    type_name: str
    name: str
    dimensions: tuple[int, ...]
    pointer: bool

    @property
    def base_type(self) -> str:
        return self.type_name.replace("const", "").replace("volatile", "").strip()


@dataclass(frozen=True)
class FunctionSpec:
    return_type: str
    name: str
    parameters: tuple[Parameter, ...]


def split_parameters(text: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if "".join(current).strip():
        parts.append("".join(current).strip())
    return parts


def parse_function(source: str) -> FunctionSpec:
    pattern = re.compile(
        r"^\s*(?P<return>[A-Za-z_]\w*(?:\s+[A-Za-z_]\w*|\s*\*)*)\s+"
        r"(?P<name>[A-Za-z_]\w*)\s*\((?P<params>.*?)\)\s*\{",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(source)
    if not match:
        raise ValueError("unable to find a C function definition")
    parameters: list[Parameter] = []
    for raw in split_parameters(match.group("params")):
        raw = raw.strip()
        if not raw or raw == "void":
            continue
        dimensions = tuple(int(item) for item in re.findall(r"\[(\d+)\]", raw))
        is_array = "[" in raw
        cleaned = re.sub(r"\[[^]]*\]", "", raw).strip()
        name_match = re.search(r"([A-Za-z_]\w*)$", cleaned)
        if not name_match:
            raise ValueError(f"unable to parse parameter: {raw}")
        name = name_match.group(1)
        declaration = cleaned[: name_match.start()].strip()
        pointer = "*" in declaration or bool(dimensions) or is_array
        base_type = declaration.replace("*", " ").strip()
        parameters.append(Parameter(base_type, name, dimensions, pointer))
    return FunctionSpec(match.group("return").replace("*", " ").strip(), match.group("name"), tuple(parameters))


def scalar_value(parameter: Parameter, source: str) -> Any:
    name = parameter.name.lower()
    base = parameter.base_type
    if base in {"bool", "_bool"}:
        return True
    if base in {"float", "double"}:
        if name in {"s1", "s2", "scale"}:
            return 1.25
        return 0.75
    if base in {"size_t", "unsigned", "unsigned int", "long", "unsigned long"}:
        if "iteration" in name:
            return 256 if "/256" in source else 4
        if "len" in name or name in {"n", "count"}:
            return 64
        if "divcount" in name:
            return 32
        if name == "inc":
            return 1
        return 7
    if "iteration" in name:
        return 256 if "/256" in source else 4
    if "len" in name:
        return 60 if "i += 5" in source else 64
    if name in {"n", "count"}:
        return 32
    if name == "divcount":
        return 32
    if name == "inc":
        return 1
    if name == "t":
        return 0
    if name in {"srcfixed", "srcscalable"}:
        return 3
    if name == "srcstart":
        return 0
    if name == "srcend":
        return 32
    return 2


def base_ctype(type_name: str) -> Any:
    normalized = type_name.replace("const", "").replace("volatile", "").strip()
    mapping = {
        "void": None,
        "bool": ctypes.c_bool,
        "_Bool": ctypes.c_bool,
        "char": ctypes.c_char,
        "int": ctypes.c_int,
        "unsigned": ctypes.c_uint,
        "unsigned int": ctypes.c_uint,
        "long": ctypes.c_long,
        "unsigned long": ctypes.c_ulong,
        "size_t": ctypes.c_size_t,
        "float": ctypes.c_float,
        "double": ctypes.c_double,
    }
    if normalized not in mapping:
        raise ValueError(f"unsupported C type: {type_name}")
    return mapping[normalized]


def parameter_ctype(parameter: Parameter) -> Any:
    base = base_ctype(parameter.base_type)
    if parameter.dimensions:
        row = base
        for size in reversed(parameter.dimensions[1:]):
            row = row * size
        return ctypes.POINTER(row)
    if parameter.pointer:
        return ctypes.POINTER(base)
    return base


def initialize_array(parameter: Parameter, seed: int) -> Any:
    base = base_ctype(parameter.base_type)
    length = math.prod(parameter.dimensions) if parameter.dimensions else BUFFER_LEN
    array_type = base * length
    rng = random.Random(seed + sum(ord(char) for char in parameter.name))
    values: list[Any] = []
    for index in range(length):
        if base in {ctypes.c_int, ctypes.c_uint, ctypes.c_long, ctypes.c_ulong}:
            values.append((index * 13 + rng.randint(-5, 5)) % 37 - 12)
        elif base is ctypes.c_bool:
            values.append(bool(index % 2))
        else:
            values.append(((index % 23) - 11) * 0.125 + rng.random() * 0.01)
    return array_type(*values)


def argument_values(spec: FunctionSpec, source: str, seed: int) -> tuple[list[Any], list[Any], list[tuple[Parameter, Any, Any]]]:
    baseline: list[Any] = []
    candidate: list[Any] = []
    buffers: list[tuple[Parameter, Any, Any]] = []
    for parameter in spec.parameters:
        if parameter.pointer:
            left = initialize_array(parameter, seed)
            right = type(left)(*left)
            baseline.append(left)
            candidate.append(right)
            buffers.append((parameter, left, right))
        else:
            value = scalar_value(parameter, source)
            baseline.append(value)
            candidate.append(value)
    return baseline, candidate, buffers


def compile_library(source: Path, spec: FunctionSpec, output: Path, flags: list[str]) -> tuple[bool, str]:
    wrapper = output.with_suffix(".wrapper.c")
    wrapper.write_text(
        "#include <stdbool.h>\n#include <math.h>\n#include <stddef.h>\n" + source.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    command = ["clang", "-std=c11", "-shared", "-fPIC", *flags, str(wrapper), "-lm", "-o", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.returncode == 0, result.stderr or result.stdout


def load_function(library: Path, spec: FunctionSpec) -> Any:
    function = ctypes.CDLL(str(library))[spec.name]
    function.argtypes = [parameter_ctype(parameter) for parameter in spec.parameters]
    function.restype = base_ctype(spec.return_type)
    return function


def call_function(function: Any, arguments: list[Any], spec: FunctionSpec) -> Any:
    converted: list[Any] = []
    for parameter, value in zip(spec.parameters, arguments):
        if parameter.dimensions:
            row = base_ctype(parameter.base_type) * parameter.dimensions[-1]
            converted.append(ctypes.cast(value, ctypes.POINTER(row)))
        else:
            converted.append(value)
    return function(*converted)


def values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, float) or isinstance(right, float):
        left = float(left)
        right = float(right)
        if math.isnan(left) and math.isnan(right):
            return True
        return math.isclose(left, right, rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE)
    return left == right


def buffer_equal(left: Any, right: Any) -> bool:
    return all(values_equal(a, b) for a, b in zip(left, right))


def run_differential(baseline: Path, candidate: Path, work_dir: Path, seeds: list[int], flags: list[str]) -> dict[str, Any]:
    source = baseline.read_text(encoding="utf-8")
    spec = parse_function(source)
    digest = hashlib.sha256((baseline.read_bytes() + candidate.read_bytes() + str(flags).encode()).replace(b"\x00", b"")).hexdigest()[:12]
    baseline_lib = work_dir / f"baseline_{digest}.so"
    candidate_lib = work_dir / f"candidate_{digest}.so"
    baseline_ok, baseline_error = compile_library(baseline, spec, baseline_lib, flags)
    candidate_ok, candidate_error = compile_library(candidate, spec, candidate_lib, flags)
    if not baseline_ok or not candidate_ok:
        return {"passed": False, "stage": "compile", "baseline_error": baseline_error, "candidate_error": candidate_error}
    base_fn = load_function(baseline_lib, spec)
    candidate_fn = load_function(candidate_lib, spec)
    for seed in seeds:
        base_args, candidate_args, buffers = argument_values(spec, source, seed)
        base_return = call_function(base_fn, base_args, spec)
        candidate_return = call_function(candidate_fn, candidate_args, spec)
        if not values_equal(base_return, candidate_return):
            return {"passed": False, "stage": "return", "seed": seed, "baseline": base_return, "candidate": candidate_return}
        for parameter, left, right in buffers:
            if not buffer_equal(left, right):
                return {"passed": False, "stage": "buffer", "parameter": parameter.name, "seed": seed}
    return {"passed": True, "function": spec.name, "seeds": seeds, "cases": len(seeds)}


def run_benchmark(
    baseline: Path,
    candidate: Path,
    work_dir: Path,
    seed: int,
    flags: list[str],
    min_speedup: float = 1.05,
) -> dict[str, Any]:
    source = baseline.read_text(encoding="utf-8")
    spec = parse_function(source)
    baseline_lib = work_dir / "benchmark_baseline.so"
    candidate_lib = work_dir / "benchmark_candidate.so"
    baseline_ok, baseline_error = compile_library(baseline, spec, baseline_lib, flags)
    candidate_ok, candidate_error = compile_library(candidate, spec, candidate_lib, flags)
    if not baseline_ok or not candidate_ok:
        return {"passed": False, "stage": "compile", "baseline_error": baseline_error, "candidate_error": candidate_error}
    base_fn = load_function(baseline_lib, spec)
    candidate_fn = load_function(candidate_lib, spec)
    samples: dict[str, list[float]] = {"baseline": [], "candidate": []}
    repeats = 9
    calls_per_sample = 10
    for label, function in (("baseline", base_fn), ("candidate", candidate_fn)):
        for _ in range(2):
            warmup_args = [argument_values(spec, source, seed)[0] for _ in range(calls_per_sample)]
            for args in warmup_args:
                call_function(function, args, spec)
        for _ in range(repeats):
            sample_args = [argument_values(spec, source, seed)[0] for _ in range(calls_per_sample)]
            started = time.perf_counter()
            for args in sample_args:
                call_function(function, args, spec)
            samples[label].append((time.perf_counter() - started) * 1000.0 / calls_per_sample)
    baseline_ms = sorted(samples["baseline"])[len(samples["baseline"]) // 2]
    candidate_ms = sorted(samples["candidate"])[len(samples["candidate"]) // 2]
    baseline_p95 = sorted(samples["baseline"])[-1]
    candidate_p95 = sorted(samples["candidate"])[-1]
    speedup = baseline_ms / candidate_ms if candidate_ms else 0.0
    p95_limit = 1.05
    return {
        "passed": speedup >= min_speedup and candidate_p95 <= baseline_p95 * p95_limit,
        "min_speedup": min_speedup,
        "p95_limit": p95_limit,
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "baseline_p95_ms": baseline_p95,
        "candidate_p95_ms": candidate_p95,
        "speedup": speedup,
        "samples": samples,
    }


def c_scalar_literal(parameter: Parameter, source: str) -> str:
    value = scalar_value(parameter, source)
    base = parameter.base_type
    if base in {"bool", "_Bool"}:
        return "1" if value else "0"
    if base in {"float", "double"}:
        return f"{float(value):.8f}{'f' if base == 'float' else ''}"
    return str(int(value))


def sanitizer_driver(baseline: Path, candidate: Path, spec: FunctionSpec, source: str, seed: int) -> str:
    declarations: list[str] = []
    initializers: list[str] = []
    base_args: list[str] = []
    candidate_args: list[str] = []
    for parameter in spec.parameters:
        if parameter.pointer:
            dimensions = "".join(f"[{size}]" for size in parameter.dimensions) or f"[{BUFFER_LEN}]"
            declarations.extend([
                f"static {parameter.base_type} base_{parameter.name}{dimensions};",
                f"static {parameter.base_type} cand_{parameter.name}{dimensions};",
                f"static {parameter.base_type} *base_{parameter.name}_flat = (" + f"{parameter.base_type} *)base_{parameter.name};",
                f"static {parameter.base_type} *cand_{parameter.name}_flat = (" + f"{parameter.base_type} *)cand_{parameter.name};",
            ])
            length = math.prod(parameter.dimensions) if parameter.dimensions else BUFFER_LEN
            initializers.append(
                f"for (size_t i = 0; i < {length}; ++i) {{ base_{parameter.name}_flat[i] = ({parameter.base_type})(((int)i + {seed}) % 29 - 13); "
                f"cand_{parameter.name}_flat[i] = base_{parameter.name}_flat[i]; }}"
            )
            base_args.append(f"base_{parameter.name}")
            candidate_args.append(f"cand_{parameter.name}")
        else:
            literal = c_scalar_literal(parameter, source)
            base_args.append(literal)
            candidate_args.append(literal)
    return "\n".join([
        "#include <stdbool.h>", "#include <math.h>", "#include <stddef.h>", "#include <stdio.h>",
        f"#define {spec.name} autovec_baseline_{spec.name}", f'#include "{baseline}"', f"#undef {spec.name}",
        f"#define {spec.name} autovec_candidate_{spec.name}", f'#include "{candidate}"', f"#undef {spec.name}",
        *declarations,
        "int main(void) {",
        *initializers,
        f"autovec_baseline_{spec.name}({', '.join(base_args)});",
        f"autovec_candidate_{spec.name}({', '.join(candidate_args)});",
        'puts("{\\"passed\\":true}");',
        "return 0;", "}",
    ])


def run_sanitizer(baseline: Path, candidate: Path, work_dir: Path, seed: int) -> dict[str, Any]:
    baseline = baseline.resolve()
    candidate = candidate.resolve()
    work_dir = work_dir.resolve()
    source = baseline.read_text(encoding="utf-8")
    spec = parse_function(source)
    runner = work_dir / "sanitizer_runner.c"
    binary = work_dir / "sanitizer_runner"
    runner.write_text(sanitizer_driver(baseline, candidate, spec, source, seed), encoding="utf-8")
    command = ["clang", "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
               str(runner), "-lm", "-o", str(binary)]
    compiled = subprocess.run(command, capture_output=True, text=True, check=False)
    if compiled.returncode != 0:
        return {"passed": False, "stage": "compile", "stderr": compiled.stderr}
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0"
    executed = subprocess.run([str(binary)], capture_output=True, text=True, check=False, env=env, timeout=180)
    result = {"passed": executed.returncode == 0, "returncode": executed.returncode,
              "stdout": executed.stdout, "stderr": executed.stderr}
    result.update(last_json(executed.stdout))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["verify", "sanitize", "benchmark"])
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-speedup", type=float, default=1.05)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "verify":
        result = run_differential(args.baseline, args.candidate, args.work_dir, [args.seed, args.seed + 1, args.seed + 2], ["-O3"])
    elif args.stage == "sanitize":
        result = run_sanitizer(args.baseline, args.candidate, args.work_dir, args.seed)
    else:
        result = run_benchmark(
            args.baseline,
            args.candidate,
            args.work_dir,
            args.seed,
            ["-O3"],
            args.min_speedup,
        )
    print(json.dumps(result, default=str))
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
