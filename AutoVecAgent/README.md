# AutoVecAgent

AutoVecAgent uses Deep Agents as the coordinator and LangGraph as the mandatory
compile-test-transform loop. The only model interface is Volcengine Agent Plan.

## Environment

```bash
cd AutoVecAgent
conda env create -f environment.yml
source activate.sh
```

Set the Agent Plan key in `.env`:

```text
VOLCENGINE_AGENTPLAN_API_KEY=your_key
VOLCENGINE_AGENTPLAN_MODEL=glm-5.3-flash
```

## Run one case

With no source argument, one case is selected from the `test_case/` corpus.
The seed is recorded and makes the input reproducible.

```bash
python agent.py --seed 2026 --max-iterations 10
```

Run a named case:

```bash
python agent.py test_case/s1113.c --seed 2026
```

Run the full corpus:

```bash
python agent.py --all --seed 2026 --max-iterations 10
```

Run the evolutionary search mode:

```bash
python agent.py test_case/s1113.c --search-mode evolutionary \
  --population-size 8 --max-generations 5 --seed 2026
```

Evolutionary mode treats a sequence of legal loop transformations as an
individual. The model materializes each genome as C source. The search keeps
elite candidates, applies crossover and mutation to genomes, and evaluates each
generation with the compiler, differential tests, sanitizers, and benchmark
gates. The original source remains the immutable base for every individual.

Each run writes its artifacts under `.autovec-runs/<case>-<seed>/`, including
`optimized.c`, history records, compiler remarks, verification results, and
`llm_calls.jsonl` for prompt/response provenance.
Single-candidate runs use `history.jsonl`. Evolutionary runs use
`evolution_history.jsonl` and also keep each generation under its own directory.

## Experiments

`experiment.py` runs a named case or the complete corpus. Each case gets 10
optimization attempts by default. The performance gate requires speedup at least
`1.05x` and candidate p95 no more than `1.05x` of baseline p95.

```bash
python experiment.py --case s1113
python experiment.py --case test_case/s231.c --budget 10
python experiment.py --all --budget 10 --seed 2026
```

Compare evolutionary search with single-candidate iteration across the corpus:

```bash
python experiment.py --all --search-mode compare \
  --budget 3 --population-size 8 --elite-count 2 --seed 2026
```

`compare` runs `evolutionary` with crossover and mutation against `single` with
one candidate per iteration, using the same seed and total candidate budget.
It writes paired speedup deltas and winner flags to `summary.json`, then
re-benchmarks both final candidates against one shared baseline sample set.
The benchmark harness repeats timing samples within each run.

Results and per-case logs are written under `.autovec-experiments/`, with the
aggregate at `.autovec-experiments/summary.json`. Use `--min-speedup` to change
the speedup gate for an experiment.

## Agent loop

```text
Deep Agents coordinator
  ├─ loop-analyzer subagent
  ├─ code-transformer subagent
  ├─ differential-verifier subagent
  └─ performance-evaluator subagent
        ↓
LangGraph
  prepare → analyze → transform → compile → verify → benchmark → feedback → decide
                                      ↑                                      │
                                      └──────── rejected candidate ───────────┘
```

The evolutionary workflow is a LangGraph state machine around a population of
candidates:

```text
prepare → compile baseline → parallel analysis fan-out → seed population
  → parallel materialization fan-out → parallel compile/verify/sanitize fan-out
  → benchmark gate → archive/select → route
       └── reproduce with crossover/mutation ────────────────┘
                                      ↓
                                  finalize
```

Each candidate is stored under its generation directory with its genome, source
file, compiler remarks, verification result, benchmark result, and fitness.

The implementation uses LangGraph `Send` fan-out for the three independent
analysis roles, candidate materialization, and compile/verification/sanitizer
tasks. Reducers join each branch before the next stage. Benchmarking stays as a
controlled fan-in stage because all samples share a pinned CPU and running
benchmarks concurrently would make the measurements noisy. Each run creates
`graph.sqlite` through the LangGraph SQLite checkpointer. The latest state can
be inspected with `graph.get_state({"configurable": {"thread_id": ...}})` or
resumed by invoking the same graph with the same thread ID.

The transformation prompt follows dependency-analysis rules for loop
splitting, loop distribution, loop reordering, temporaries, and branch removal.
The source function signature and observable behavior must remain unchanged.

## Validation gates

The generic `harness.py` works with the C function signature in the selected
source file. It performs:

- Clang compilation and `-Rpass` vectorization remarks
- Three-seed baseline/candidate differential execution
- AddressSanitizer and UndefinedBehaviorSanitizer execution
- Repeated benchmark measurements

The default generated workload uses `LEN`/`n` values of 4096 and 64 outer
iterations so timing is less dominated by Python `ctypes` call overhead. Set
`VECTORIZER_LEN` or `VECTORIZER_ITERATIONS` to override these values for a
controlled experiment.

A candidate is accepted only when all gates pass, speedup is at least `1.05`, and
candidate p95 is no more than `1.05 * baseline p95`. No Alive2 or `alive-tv` call
is used by AutoVecAgent.

The project keeps only the C inputs under `test_case/`. No external runtime
scripts are used.

## Selected experiment results

The following examples are selected from runs that passed compilation,
differential verification, sanitizers, and the configured performance gate. They
highlight representative successful optimizations.

| Case | Search mode | Speedup | Baseline p95 (ms) | Candidate p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| `s1113.c` | evolutionary | **3.23x** | 0.1264 | 0.0376 |
| `s1113.c` | single | **3.11x** | 0.1346 | 0.0367 |
| `s1213.c` | single | **2.90x** | 0.2013 | 0.0671 |
| `s1213.c` | evolutionary | **2.45x** | 0.2266 | 0.1111 |
| `s1161.c` | single | **1.70x** | 0.2517 | 0.1118 |
| `AllPointsEq.c` | evolutionary | **1.42x** | 0.0177 | 0.0172 |

These are selected successful cases rather than an aggregate benchmark summary.
The complete per-run artifacts remain under `results/` when available.
