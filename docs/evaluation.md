# Evaluation Methodology: F2P / P2P, Statistics, Golden Set Protocol

SWE-Qwen does execution-based evaluation: it applies the model's generated patch inside the official SWE-bench container for that instance and runs the real test suites. No unit-test proxies, no LLM-as-judge. Code of truth: `evaluation/` (`harness.py`, `test_runner.py`, `patch_applier.py`, `stats.py`, `schema.py`).

```mermaid
flowchart TB
    G["Golden set<br/>2,313 recorded records, seed 42"] --> S["Sample 100 golden<br/>(released run)"]
    S --> R["Resolve and materialise<br/>repo@base_sha, official image"]
    R --> P["Generate patch<br/>LoRA variant per model"]
    P --> A["Apply patch<br/>git apply, gnu fuzz, unidiff"]
    A --> T["Run tests<br/>FAIL_TO_PASS plus PASS_TO_PASS<br/>flaky retry up to 2"]
    T --> M["Score<br/>F2P, P2P, flaky"]
    M --> C["Statistics<br/>Wilson CI, McNemar, paired bootstrap"]
    C --> D{"Decision"}
    D -- pass --> W["Promote to Registry<br/>eval-champion"]
    D -- fail --> X["Champion stays"]
    classDef e fill:#f59e0b,color:#1f2937,stroke:#b45309
    classDef o fill:#10b981,color:#fff,stroke:#065f46
    class G,S,R,P,A,T,M,C,D e
    class W,X o
```

---

## 1. Core Metrics

For each evaluated instance (`EvalResult` in `evaluation/schema.py`) the harness records: model, variant, prompt template, the generated patch, patch-application metadata, tests before and after, `f2p` and `p2p` (floats from 0.0 to 1.0, partial credit per test, not binary), latency, and any error. The binary per-instance resolve statistic is a derived predicate (`error is None` and `f2p == 1.0`). It is what the Wilson CIs and McNemar in section 3 operate on.

| Metric | Definition | Meaning |
| ------ | ---------- | ------- |
| F2P (Fail-to-Pass) | The model's patch caused at least one `FAIL_TO_PASS` item to flip from failing to passing | The fix actually fixed the bug. This is the headline score |
| P2P (Pass-to-Pass) | Proportion of `PASS_TO_PASS` tests still passing after the patch | Regression safety: did the fix break unrelated behaviour? 1.00 means nothing regressed |
| Flaky rate | Tests flapping across retries (up to 2 retries, `flaky_threshold` 0.5) | Noise floor for trusting P2P |

Per-model aggregation is `F2PMetrics`: counts and rates for F2P and P2P, `avg_latency`, `flaky_test_rate`, and a per-repo breakdown, so a model that wins only on easy repos is visible.

### Reference result (released run, 100-instance golden sample, four variants)

| Model | Variant | F2P (Wilson 95% CI) | P2P | Avg latency | Flaky | Note |
| ----- | ------- | --- | --- | ------- | --- | --- |
| Qwen3-14B | base (`baseline`) | 2.46% (0.8 to 7.7%) | 28.54% | 10.04 s | 0.06% | rejected: p2p under 90%, f2p under 15% |
| Qwen3-14B | `baseline_14b` | 12.30% (7.2 to 20.2%) | 85.90% | 9.47 s | 0.03% | rejected: p2p under 90% |
| Qwen3-14B | `higher_rank_14b` | **17.20% (11.1 to 25.8%)** | **90.10%** | **8.92 s** | **0.01%** | champion |
| Qwen3-14B | `higher_lr_14b` | 14.80% (9.1 to 23.1%) | 87.60% | 9.12 s | 0.02% | rejected: p2p under 90% |

Reading the numbers: the released run is a 100-instance sample of the recorded 2,313 record golden set, seed 42. `higher_rank_14b` clears the two absolute floors (F2P 17.20% at least 15%, P2P 90.10% at least 90%) and is marked champion; the other three variants fail the P2P floor. McNemar p is about 6e-05 and the paired-bootstrap 95% CI lower bound is greater than zero, confirming the F2P gain over the base model (2.46% to 17.20%, a factor of seven) on the paired instances. P2P improves by 61.6 points (28.54% to 90.10%).

Two cautions belong on this table. First, the sample is small: the champion's Wilson interval runs from 11.1% to 25.8%, so the point estimate carries real uncertainty. Second, the golden pool it sampled from overlaps the training splits by `issue_id` (train 671, val 1,418, test 224 of the 2,313). The comparison is internally paired and fair across variants, but the pool is not a held-out set for the recorded run. See section 4.

---

## 2. Pipeline Detail

### 2.1 Sampling (`eval run --split`)

| Variable | Value |
| -------- | ----- |
| Source | `swebench_verified` (default for a bare `run`, sampled at 50) or `golden`. Golden sampling is via `--split golden` or the tiered `--mode full` |
| Seeding | `tier_seed = 42`, deterministic subsetting |
| Tier sizes | `smoke` 20, `dev` 100, `final` 500 (sampled from `swebench_verified`), `full` 5000 (samples the golden split) |
| `--sample N` override | Truncates the sampled split. The released run used an explicit 100-instance golden sample |

### 2.2 Execution

1. Materialise `repo@base_sha` with the official per-instance SWE-bench Docker image (cached on Modal, `eval-repo-cache` and `eval-test-cache` volumes; the eval model cache sits on `eval-model-cache`).
2. Generate the patch: `--models qwen3-14b:baseline_14b,...`, each model string copied to its own GPU task. Concurrency is capped at 16 remote calls, a proven ceiling: 64-way concurrent `.remote()` broke modal 1.5.3's aiohttp client (`'Connection' object has no attribute '_transport'`). It is a config value (`EvalConfig`, `EVAL_*` env), not a CLI flag. There is no `--max-parallel`.
3. Apply (`patch_applier.py`): `_repair_hunk_headers` runs before the first apply attempt (recomputes miscounted hunk counts, injects missing `---` and `+++` headers), then a layered strategy, `git apply`, then GNU `patch --batch --fuzz=5 -p1`, then `unidiff` fallback, with each strategy post-checked by `_validate_applied` and recorded (`method_used` is `git_apply`, `gnu_patch_fuzz`, `unidiff_fallback` or `failed`). A patch that failed to apply is therefore diagnosably different from a patch that applied but was wrong.
4. Test: run `FAIL_TO_PASS` then `PASS_TO_PASS` inside the container; 30 seconds per test, 300 seconds per repo, up to two retries for flakes.
5. Resume: `--resume run_id` continues an interrupted run instead of re-burning GPU.

Failure modes: instances without a published SWE-bench image fall back to clone and install, which is slower and can drift from the official environment; a patch that only applies with fuzz still counts as applied, with the method recorded so the rate is auditable in `apply_rate`; and infra flakes that survive two retries land in the flaky rate rather than flipping a score silently.

### 2.3 Cost controls

- Modal containers cold-start once; repo and image caching makes subsequent runs cheap.
- `--sample 50` keeps a CI inference run near $1; a full golden run is bounded by `--sample`.
- Cost is recorded per `EvalRun`: `cost_usd` is measured inference latency at $0.0417 per minute for the A100-80GB plus estimated test hours at two vCPU times $0.008 per hour. The $30 estimate in `assets/results.txt` is the recorded estimate from the original two-run, four-model comparison on 100 golden instances. It is a receipt, not a reproducible quote.

---

## 3. Statistical Grounding (`stats.py`)

Raw rate differences on finite samples are noise. Every comparison uses:

| Method | Used for |
| ------ | -------- |
| Wilson score interval | 95% confidence interval around the binary per-instance resolve rate (`resolve_count / total`), reported per model |
| McNemar's test | Exact two-sided binomial on the discordant pairs of two models' per-instance outcomes: is the F2P gain real on the same instances? |
| Paired bootstrap | CI for the difference (gain) under resampling of instance-level outcomes. Code default `paired_bootstrap_ci(seed=42, n_boot=10_000)`. The recorded receipt in `assets/results.txt` used 1,000 resamples, so its interval is the receipt's, not the code default's |

Two different gates use these numbers, and they must not be conflated.

The `eval compare` path applies the two absolute floors only (F2P at least 15%, P2P at least 90%, in `evaluation/comparison.py`), revalidates the best run against them, and then attempts a best-effort W&B champion alias (`promote_champion_to_registry`). It returns `None` and skips silently when W&B, the artifact, or the alias step is unavailable. It does not run the margin or regression gates, and an alias is not a promotion decision.

The promotion gate proper lives in `promotion/rules.py` (`decide()`), driven by `promote.yml`. It requires all four conditions on the paired sample:

1. Absolute floors: candidate F2P at least 15% and P2P at least 90% (`MIN_F2P_FLOOR`, `MIN_P2P_FLOOR`, hardcoded, not env-overridable).
2. Real margin: candidate F2P beats champion F2P by at least `PROMOTE_MIN_F2P_GAIN` (default 5 points, env-overridable).
3. No regression: candidate P2P drops by at most `PROMOTE_MAX_P2P_REGRESSION` (default 2 points, env-overridable).
4. Significance: the paired-bootstrap CI lower bound of the F2P gain is strictly greater than zero. This is a bootstrap bound, not a Wilson interval on the gain: Wilson bounds a single rate, the bootstrap bounds the paired difference.

Silent promotions within noise are rejected by design. A win that cannot clear its own confidence interval is treated as a fluke, not a win.

### 3.1 CI and smoke gating (`eval.yml`)

- `--mode smoke` runs the 20-instance tier as a merge gate on PRs touching eval, training, inference or config.
- Baseline: `{output_dir}/smoke_baseline.json` stores `{"dataset_run_id", "rates": {model:variant:prompt: f2p_rate}}`. PRs read it; pushes to `main` update it (`--update-baseline`). Self-certification is impossible.
- Tolerance: `_SMOKE_TOLERANCE = 0.05` absolute F2P drop against the baseline, plus the absolute 15% floor.
- Gating variables: with `RUN_MODAL_EVAL=false` the workflow validates Modal credentials only, runs no GPU eval, and produces no baseline. Dependabot runs are skipped entirely (`github.actor != 'dependabot[bot]'`).

### 3.2 Evaluation fairness

Variant comparisons are only fair if every confounder except the model is pinned. `evaluation/inference.py` and `evaluation/comparison.py` enforce:

- Unified prompt wrapping. One wrapping function applies to all variants in a batch: `prompt_wrap="raw"` (default) feeds base and LoRA the raw `### Response` continuation, matching how the adapters were trained; `prompt_wrap="chat"` is the both-wrapped ablation. The old fork (base chat-wrapped, LoRA raw) changed the token prefix between variants on identical instances, an eval artefact rather than a model difference. A SHA-256 hash of each final wrapped prompt is logged per instance, so the prompt side of any comparison is auditable.
- Split rates, not one conflated F2P. `F2PMetrics` reports `apply_rate` (patch applied over total) separately from `resolve_rate` (instance resolve, strict `F2P == 1.0`, over total) and `conditional_resolve_rate` (resolved given applied). A patch that failed to apply is no longer indistinguishable from a patch that applied but was wrong in the headline number.
- Wilson CI on the binary statistic. The reported 95% CI bounds instance resolve (`resolve_count / total`). A binomial CI on the mean partial-credit `f2p_rate` would be invalid, because partial scores such as 0.5 are not Bernoulli trials.
- Cross-variant paired significance. `paired_significance` pairs the same model under two different variants on identical instances (McNemar plus paired bootstrap over strict instance-resolve outcomes), in addition to same-variant repeat-run pairing.
- Eager against compiled variance. Probe and smoke batches (under 32 prompts) run on an `enforce_eager` vLLM engine; larger batches run compiled (torch.compile plus CUDA graphs). The two engines can decode the same prompt to slightly different tokens (different sampler kernels), a known small confounder. Compare variants at equal batch size (hence equal engine mode) with identical sampling parameters.

---

## 4. Golden Set Protocol

The golden set is the eval pool. Its properties matter more than its size, so they are stated exactly.

1. Two artifacts, one name. The recorded `golden.jsonl` (2,313 records, 16 repos) was sourced by SWE-bench provenance from verified, test and dev records. By `issue_id` it overlaps the recorded pipeline splits: 671 records in train, 1,418 in val and 224 in test. It was not held out from training, and any claim that it was (or that leakage was prevented for that artifact) is false. The released 100-instance comparison sampled from this artifact, so its numbers carry that caveat. Current code builds something different: `DataPipelineConfig.golden_source_split` defaults to `"test"` (`data_engineering/config.py:72`), extraction runs over the 889 record test split with the F2P keyword proxy, and `_check_golden_isolation` raises on any golden repo outside the test repos or overlapping train. Current code cannot reproduce the recorded artifact. A clean re-measurement needs a fresh golden set from current code plus a re-run of every variant on it. Full detail is in [`docs/dataset.md`](dataset.md) section 2.6.
2. Run-scoped. Golden binds to a dataset `run_id` (`EVAL_DATASET_RUN_ID`). Evaluation never silently picks up a different oracle that makes results harder to compare.
3. Fixed prompts. Prompt templates live in `training/prompts/` and are shared with inference (`prompt_builder.py`), so an eval result is attributable to the model, not an ad-hoc prompt.
4. Full audit, with one honest limit. Every run is an `EvalRun` in W&B (`swe-qwen` project) with per-example logging (patch and status), aggregate metrics and `cost_usd`. A `compare` writes a markdown table, applies the two floors, and attempts the W&B champion alias best-effort. Langfuse logs one trace per completed eval example, never sampled, addressable by `run_id` plus `instance_id`. The trace's `prompt=` field carries `example.issue_body`, the problem statement, not the rendered prompt the model actually saw (`evaluation/harness.py`). The surrounding code says the same thing in a comment: the rendered prompt is not in the harness scope at trace time. Treat Langfuse eval traces as issue-to-patch records, not prompt receipts. There is no `--promote-to-registry` flag; the CI promotion path is `promote.yml` with the four-condition gate.

---

## 5. Reproduce

```bash
export EVAL_DATASET_RUN_ID=expanded-repos

python -m evaluation.cli run --split golden --sample 100 --models qwen3-14b:baseline --resume run_baseline
python -m evaluation.cli run --split golden --sample 100 \
  --models qwen3-14b:baseline_14b,qwen3-14b:higher_rank_14b,qwen3-14b:higher_lr_14b --resume run_golden

# Statistical comparison. Applies the 15 and 90 floors and attempts the
# W&B champion alias best-effort. It is not the promotion gate.
python -m evaluation.cli compare --run_ids run_baseline,run_golden

# CI gate only (no alias)
python -m evaluation.cli run --mode smoke --ci-mode --models qwen3-14b:baseline_14b
```

---

## 6. Known Limitations

- Execution on sampled splits keeps costs sane; small samples have wide Wilson intervals, which is why the promotion gate demands a bootstrap lower bound above zero rather than a point-estimate win.
- P2P on 100-instance samples is a moderate regression signal; larger golden runs tighten it.
- Image caching keeps repos warm; brand-new instances pay a one-time cold start.
- Flaky retries guard against infra flapping but cannot catch deterministic environment drift (tracked via `flaky_rate`).
- Engine mode (eager for batches under 32 prompts, compiled otherwise) can shift individual decodings slightly (section 3.2). Pair variants at equal batch size.
- The recorded golden pool overlaps the training splits (section 4). Absolute rates from the released run are therefore optimistic in a way the paired comparison across variants is not; re-measure on a current-code golden set before quoting absolute F2P externally.
