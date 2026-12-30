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

Each run writes its artifacts under `.autovec-runs/<case>-<seed>/`, including
`optimized.c`, `history.jsonl`, compiler remarks, and verification results.

## Experiments

`experiment.py` runs a named case or the complete corpus. Each case gets 10
optimization attempts by default. The performance gate requires speedup at least
`1.05x` and candidate p95 no more than `1.05x` of baseline p95.

```bash
python experiment.py --case s1113
python experiment.py --case test_case/s231.c --budget 10
python experiment.py --all --budget 10 --seed 2026
```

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

A candidate is accepted only when all gates pass, speedup is at least `1.05`, and
candidate p95 is no more than `1.05 * baseline p95`. No Alive2 or `alive-tv` call
is used by AutoVecAgent.

The project keeps only the C inputs under `test_case/`. No external runtime
scripts are used.
