"""Unit tests for the dependency-free evolutionary search primitives."""

from __future__ import annotations

import random
import unittest

from evolution import (
    EvolutionConfig,
    Genome,
    Individual,
    Operation,
    accepted,
    crossover_genomes,
    deduplicate_individuals,
    mutate_genome,
    normalize_genome,
    ranking_key,
    seed_genomes,
    select_elites,
    source_digest,
)


class EvolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_hash = source_digest("void f(void) {}")

    def test_normalize_removes_duplicates_and_conflicts(self) -> None:
        genome = normalize_genome(
            self.base_hash,
            [
                Operation("loop_distribution", "L1"),
                Operation("loop_distribution", "L1"),
                Operation("iteration_range_split", "L1"),
                {"kind": "unknown"},
            ],
        )
        self.assertEqual([item.kind for item in genome.operations], ["loop_distribution"])

    def test_seed_population_is_deterministic_and_unique(self) -> None:
        first = seed_genomes(self.base_hash, 8, random.Random(11))
        second = seed_genomes(self.base_hash, 8, random.Random(11))
        self.assertEqual([item.digest for item in first], [item.digest for item in second])
        self.assertEqual(len(first), len({item.digest for item in first}))

    def test_crossover_preserves_source_identity(self) -> None:
        left = Genome(self.base_hash, (Operation("loop_distribution"),))
        right = Genome(self.base_hash, (Operation("hoist_invariant"),))
        child = crossover_genomes(left, right, random.Random(2))
        self.assertEqual(child.base_source_hash, self.base_hash)
        self.assertLessEqual(len(child.operations), 4)

    def test_mutation_produces_valid_operations(self) -> None:
        genome = Genome(self.base_hash, (Operation("loop_distribution"),))
        mutated = mutate_genome(genome, random.Random(3))
        self.assertTrue(all(item.kind for item in mutated.operations))
        self.assertLessEqual(len(mutated.operations), 4)

    def test_selection_prefers_valid_speedup(self) -> None:
        invalid = Individual("invalid", 0, Genome(self.base_hash), evaluation={"speedup": 10})
        valid = Individual(
            "valid", 0, Genome(self.base_hash, (Operation("hoist_invariant"),)),
            evaluation={
                "compile_passed": True,
                "verification_passed": True,
                "sanitizer_passed": True,
                "speedup": 1.1,
                "baseline_p95_ms": 10,
                "candidate_p95_ms": 10,
            },
        )
        self.assertEqual(select_elites([invalid, valid], 1)[0].identifier, "valid")
        self.assertGreater(ranking_key(valid.evaluation), ranking_key(invalid.evaluation))

    def test_acceptance_gate_includes_p95(self) -> None:
        base = {"compile_passed": True, "verification_passed": True, "sanitizer_passed": True, "speedup": 1.1}
        self.assertTrue(accepted({**base, "baseline_p95_ms": 10, "candidate_p95_ms": 10.4}, EvolutionConfig()))
        self.assertFalse(accepted({**base, "baseline_p95_ms": 10, "candidate_p95_ms": 10.6}, EvolutionConfig()))

    def test_deduplicate_uses_genome_identity(self) -> None:
        genome = Genome(self.base_hash, (Operation("hoist_invariant"),))
        items = [Individual("a", 0, genome), Individual("b", 0, genome)]
        self.assertEqual(len(deduplicate_individuals(items)), 1)


if __name__ == "__main__":
    unittest.main()

