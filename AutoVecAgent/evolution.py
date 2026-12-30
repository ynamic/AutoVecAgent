"""Evolutionary search primitives for LLM-guided C optimization.

The module deliberately contains no LangChain or compiler dependencies.  It
models an individual as a sequence of legal transformation *plans*.  The
agent turns a plan into C source code, while the harness supplies the ground
truth evaluation.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from math import inf
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


OPERATION_KINDS = (
    "loop_distribution",
    "iteration_range_split",
    "hoist_invariant",
    "introduce_temporary",
    "statement_reorder",
    "branch_removal",
)

# These operations can conflict when they target the same loop.  The
# materializer may still decide that a combination is legal, but keeping the
# genome small and explicit prevents the search from producing mostly invalid
# candidates.
EXCLUSIVE_PER_LOOP = frozenset({"loop_distribution", "iteration_range_split"})
MAX_OPERATIONS = 4


@dataclass(frozen=True)
class Operation:
    """One structured transformation request."""

    kind: str
    target_loop: str = "L1"
    parameters: Dict[str, Any] = field(default_factory=dict)

    def canonical(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "target_loop": self.target_loop,
            "parameters": self.parameters,
        }


@dataclass(frozen=True)
class Genome:
    """A complete transformation plan applied to an immutable base source."""

    base_source_hash: str
    operations: Tuple[Operation, ...] = ()
    schema_version: int = 1

    def canonical(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "base_source_hash": self.base_source_hash,
            "operations": [operation.canonical() for operation in self.operations],
        }

    @property
    def digest(self) -> str:
        encoded = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return self.canonical()

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Genome":
        operations = [
            Operation(
                kind=str(item.get("kind", "")),
                target_loop=str(item.get("target_loop", "L1")),
                parameters=dict(item.get("parameters") or {}),
            )
            for item in payload.get("operations", [])
            if isinstance(item, dict)
        ]
        return normalize_genome(
            str(payload.get("base_source_hash", "")),
            operations,
            max_operations=MAX_OPERATIONS,
        )


@dataclass
class Individual:
    """A genome, its materialized source, and the latest evaluation."""

    identifier: str
    generation: int
    genome: Genome
    source_code: str = ""
    parent_ids: Tuple[str, ...] = ()
    evaluation: Dict[str, Any] = field(default_factory=dict)
    failure: str = ""

    @property
    def genome_hash(self) -> str:
        return self.genome.digest

    @property
    def source_hash(self) -> str:
        return hashlib.sha256(self.source_code.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "identifier": self.identifier,
            "generation": self.generation,
            "genome": self.genome.to_dict(),
            "source_code": self.source_code,
            "parent_ids": list(self.parent_ids),
            "evaluation": self.evaluation,
            "failure": self.failure,
            "genome_hash": self.genome_hash,
            "source_hash": self.source_hash,
        }


@dataclass(frozen=True)
class EvolutionConfig:
    """Search parameters used by the LangGraph workflow."""

    population_size: int = 8
    max_generations: int = 5
    elite_count: int = 2
    mutation_rate: float = 0.6
    crossover_rate: float = 0.3
    immigrant_rate: float = 0.1
    min_speedup: float = 1.05
    p95_limit: float = 1.05


def source_digest(source: str) -> str:
    """Return a stable identity for the immutable base source."""

    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def normalize_operation(raw: Any) -> Optional[Operation]:
    """Validate and normalize an operation proposed by a model or operator."""

    if isinstance(raw, Operation):
        operation = raw
    elif isinstance(raw, dict):
        operation = Operation(
            kind=str(raw.get("kind", "")),
            target_loop=str(raw.get("target_loop", "L1")),
            parameters=dict(raw.get("parameters") or {}),
        )
    else:
        return None
    if operation.kind not in OPERATION_KINDS:
        return None
    if not operation.target_loop:
        return None
    return operation


def normalize_genome(
    base_source_hash: str,
    operations: Iterable[Any],
    max_operations: int = MAX_OPERATIONS,
) -> Genome:
    """Remove malformed, duplicate, and directly conflicting operations."""

    normalized: List[Operation] = []
    seen = set()
    exclusive_targets = set()
    for raw in operations:
        operation = normalize_operation(raw)
        if operation is None:
            continue
        key = json.dumps(operation.canonical(), sort_keys=True, separators=(",", ":"))
        if key in seen:
            continue
        if operation.kind in EXCLUSIVE_PER_LOOP:
            exclusive_key = operation.target_loop
            if exclusive_key in exclusive_targets:
                continue
            exclusive_targets.add(exclusive_key)
        seen.add(key)
        normalized.append(operation)
        if len(normalized) >= max(1, max_operations):
            break
    return Genome(base_source_hash=base_source_hash, operations=tuple(normalized))


def _default_parameters(kind: str, rng: random.Random) -> Dict[str, Any]:
    if kind == "iteration_range_split":
        return {"fraction": rng.choice([0.25, 0.5, 0.75])}
    if kind == "hoist_invariant":
        return {"expression": "loop_invariant_expression"}
    if kind == "introduce_temporary":
        return {"name": "tmp_value"}
    if kind == "branch_removal":
        return {"method": rng.choice(["range_split", "equivalent_mask"])}
    if kind == "statement_reorder":
        return {"preserve_dependencies": True}
    return {"independent_writes": True}


def seed_genomes(
    base_source_hash: str,
    population_size: int,
    rng: random.Random,
    max_operations: int = MAX_OPERATIONS,
) -> List[Genome]:
    """Create a deterministic seed population with increasing complexity."""

    seeds: List[Genome] = [normalize_genome(base_source_hash, [])]
    for kind in OPERATION_KINDS:
        seeds.append(
            normalize_genome(
                base_source_hash,
                [Operation(kind=kind, target_loop="L1", parameters=_default_parameters(kind, rng))],
                max_operations=max_operations,
            )
        )
    while len(seeds) < max(1, population_size):
        count = rng.randint(1, max_operations)
        kinds = [rng.choice(OPERATION_KINDS) for _ in range(count)]
        operations = [
            Operation(
                kind=kind,
                target_loop=rng.choice(["L1", "L2", "L3"]),
                parameters=_default_parameters(kind, rng),
            )
            for kind in kinds
        ]
        seeds.append(normalize_genome(base_source_hash, operations, max_operations=max_operations))
    unique: List[Genome] = []
    seen = set()
    for genome in seeds:
        if genome.digest not in seen:
            seen.add(genome.digest)
            unique.append(genome)
        if len(unique) >= population_size:
            break
    return unique


def crossover_genomes(
    left: Genome,
    right: Genome,
    rng: random.Random,
    max_operations: int = MAX_OPERATIONS,
) -> Genome:
    """Combine operation segments from two parents."""

    if left.base_source_hash != right.base_source_hash:
        raise ValueError("cannot cross genomes from different source files")
    left_cut = rng.randint(0, len(left.operations))
    right_cut = rng.randint(0, len(right.operations))
    operations = list(left.operations[:left_cut]) + list(right.operations[right_cut:])
    return normalize_genome(left.base_source_hash, operations, max_operations=max_operations)


def mutate_genome(
    genome: Genome,
    rng: random.Random,
    max_operations: int = MAX_OPERATIONS,
) -> Genome:
    """Apply one small local mutation to a genome."""

    operations = list(genome.operations)
    action = rng.choice(["add", "remove", "replace", "reorder"])
    if action == "remove" and operations:
        operations.pop(rng.randrange(len(operations)))
    elif action == "replace" and operations:
        index = rng.randrange(len(operations))
        kind = rng.choice(OPERATION_KINDS)
        operations[index] = Operation(
            kind=kind,
            target_loop=rng.choice(["L1", "L2", "L3"]),
            parameters=_default_parameters(kind, rng),
        )
    elif action == "reorder" and len(operations) > 1:
        rng.shuffle(operations)
    elif len(operations) < max_operations:
        kind = rng.choice(OPERATION_KINDS)
        operations.append(
            Operation(
                kind=kind,
                target_loop=rng.choice(["L1", "L2", "L3"]),
                parameters=_default_parameters(kind, rng),
            )
        )
    return normalize_genome(genome.base_source_hash, operations, max_operations=max_operations)


def ranking_key(evaluation: Dict[str, Any]) -> Tuple[int, int, float, float, int]:
    """Return a deterministic lexicographic ranking key for an evaluation."""

    semantic_valid = bool(
        evaluation.get("compile_passed")
        and evaluation.get("verification_passed")
        and evaluation.get("sanitizer_passed")
    )
    speedup = float(evaluation.get("speedup") or 0.0)
    baseline_p95 = float(evaluation.get("baseline_p95_ms") or 0.0)
    candidate_p95 = float(evaluation.get("candidate_p95_ms") or 0.0)
    if baseline_p95 > 0 and candidate_p95 > 0:
        p95_ratio = candidate_p95 / baseline_p95
    else:
        p95_ratio = inf
    vectorized = int(evaluation.get("vectorized_loops") or 0)
    source_changed = bool(evaluation.get("source_changed", True))
    return (int(semantic_valid), int(source_changed), speedup, -p95_ratio, vectorized)


def fitness_value(evaluation: Dict[str, Any]) -> float:
    """Expose a scalar fitness for logs while selection uses ranking_key."""

    if not bool(
        evaluation.get("compile_passed")
        and evaluation.get("verification_passed")
        and evaluation.get("sanitizer_passed")
        and evaluation.get("source_changed", True)
    ):
        return -inf
    return float(evaluation.get("speedup") or 0.0)


def accepted(evaluation: Dict[str, Any], config: EvolutionConfig) -> bool:
    """Apply the final production acceptance gate."""

    if not bool(
        evaluation.get("compile_passed")
        and evaluation.get("verification_passed")
        and evaluation.get("sanitizer_passed")
        and evaluation.get("source_changed", True)
    ):
        return False
    speedup = float(evaluation.get("speedup") or 0.0)
    baseline_p95 = float(evaluation.get("baseline_p95_ms") or 0.0)
    candidate_p95 = float(evaluation.get("candidate_p95_ms") or 0.0)
    p95_ok = baseline_p95 <= 0 or candidate_p95 <= baseline_p95 * config.p95_limit
    return speedup >= config.min_speedup and p95_ok


def select_elites(individuals: Sequence[Individual], count: int) -> List[Individual]:
    """Return copies of the highest-ranked individuals."""

    ordered = sorted(individuals, key=lambda item: ranking_key(item.evaluation), reverse=True)
    return ordered[: max(0, count)]


def tournament(
    individuals: Sequence[Individual],
    rng: random.Random,
    tournament_size: int = 3,
) -> Individual:
    if not individuals:
        raise ValueError("cannot select from an empty population")
    sample = [rng.choice(list(individuals)) for _ in range(max(1, tournament_size))]
    return max(sample, key=lambda item: ranking_key(item.evaluation))


def deduplicate_individuals(individuals: Sequence[Individual]) -> List[Individual]:
    """Keep one individual per genome and materialized source hash."""

    result: List[Individual] = []
    seen = set()
    for individual in individuals:
        key = (individual.genome_hash, individual.source_hash if individual.source_code else "")
        if key in seen:
            continue
        seen.add(key)
        result.append(individual)
    return result


def serializable_population(individuals: Sequence[Individual]) -> List[Dict[str, Any]]:
    return [individual.to_dict() for individual in individuals]

