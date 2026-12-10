# SWE-Qwen Final Benchmark Report

Complete, reproducible package of the 100-instance golden-set evaluation: base model against three QLoRA variants, execution-based F2P and P2P with 95% Wilson confidence intervals, a McNemar significance test, live-API latency and per-run recorded eval cost.

The raw `evaluation.cli compare` output that produced every figure below is checked in at [`assets/results.txt`](../assets/results.txt). The methodology (harness, statistics, golden-set protocol) is documented in [`docs/evaluation.md`](evaluation.md).

---

## 1. What was measured

| Setting | Value |
| --- | --- |
| Task | Automated software-issue resolution: given a GitHub issue, generate a patch that flips `FAIL_TO_PASS` tests |
| Dataset | The recorded 2,313 record golden set (16 repos, sourced by SWE-bench provenance from verified, test and dev). See the golden caveat in section 3: this artifact overlaps the train, val and test splits by `issue_id` |
| Evaluation sample | 100 instances (released run, seed 42) |
| Prompt template | Versioned Jinja2, shared between training and inference |
| Harness | Official SWE-bench Docker images, `git apply` then `gnu patch --fuzz` then `unidiff` patch application, tests run in the container (`FAIL_TO_PASS` then `PASS_TO_PASS`, 30 seconds per test, 300 seconds per repo, up to two retries) |
| Statistics | Wilson 95% CI per rate, computed on the binary per-instance resolve statistic, not the mean of partial-credit floats. McNemar exact two-sided binomial on discordant pairs. Paired bootstrap: the receipt records `n_boot=1,000`; the code default today is `n_boot=10_000` (`paired_bootstrap_ci(seed=42)`) |
| Spend | Recorded per EvalRun (`cost_usd`, inference GPU-minutes at $0.0417 per minute for the A100-80GB plus test-container vCPU time). The recorded receipt carries the original run's cost estimate |

Models (QLoRA 4-bit NF4, one epoch each). The recorded champion run is the capped run described below, not a full-corpus run:

| Variant | LoRA | lr | Micro-batch by grad-accum |
| --- | --- | --- | --- |
| base | none (Qwen3-14B, no adapter) | none | none |
| `baseline_14b` | r16, alpha 32 | 2e-5 | 2 by 8 |
| `higher_rank_14b` | r32, alpha 64 | 2e-5 | 1 by 16 |
| `higher_lr_14b` | r16, alpha 32, dropout 0.05 | 5e-5 | 2 by 8 |

Recorded champion run (`higher_rank_14b`, `logs/modal-higher_rank_14b-20260806-030415.log`): a 3,000 row cap from the tokenized corpus, packed by Unsloth into 1,214 examples, 76 steps, 4,708 seconds (about 1.3 hours), `train_loss` 0.627 with last logged loss 0.5843. Current code sets `packing: false` and forces it in every GPU override; the recorded run packed, which is why its example count is 1,214 rather than 3,000. The baseline run's log records 4,214 seconds and loss 0.6472; those two numbers belong to `baseline_14b`, not to the champion. The tokenized train split held 14,833 examples, which at effective batch 16 is about 927 steps per epoch and sits near the five hour Modal timeout (18,000 seconds). No evaluated variant trained on the full tokenized split.

---

## 2. Results

<p align="center"><img src="../assets/media/eval-f2p-p2p.png" alt="Execution-based evaluation, F2P and P2P per variant" width="700"/></p>

| Model / variant | F2P (95% Wilson CI) | P2P | Latency | Flaky | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `qwen3-14b` (base) | 2.46% (0.8 to 7.7%) | 28.54% | 10.04 s | 0.06% | rejected: p2p under 90%, f2p under 15% |
| `baseline_14b` | 12.30% (7.2 to 20.2%) | 85.90% | 9.47 s | 0.03% | rejected: p2p under 90% |
| `higher_rank_14b` | **17.20% (11.1 to 25.8%)** | **90.10%** | **8.92 s** | **0.01%** | champion |
| `higher_lr_14b` | 14.80% (9.1 to 23.1%) | 87.60% | 9.12 s | 0.02% | rejected: p2p under 90% |

The compare command now also emits `apply_rate`, `resolve_rate` and `conditional_resolve_rate` (12 columns in total). [`assets/results.txt`](../assets/results.txt) predates those columns and shows the historical eight-column output.

Champion against base: F2P 2.46% to 17.20% (a factor of seven), P2P 28.54% to 90.10% (a gain of 61.6 points). McNemar p is about 6e-05, and the paired-bootstrap 95% CI lower bound is greater than zero on the paired 100 instances.

Every number above is the raw measured rate. The promotion gate confirmed the champion after the fact: `higher_rank_14b` is the only variant clearing both floors (F2P at least 15% and P2P at least 90%) plus the paired-significance and no-P2P-regression checks, under the four-condition gate in `promotion/rules.py` (see [`docs/experiments.md`](experiments.md) section 5).

---

## 3. Honest reading

- This is a QLoRA 4-bit adapter on a 14B model (r32 for the champion), not a full-weight fine-tune. On this 100-instance sample the measured F2P rates are exact and spread out: base 2.46%, baseline 12.30%, `higher_lr_14b` 14.80%, champion 17.20%. Quote those four numbers and their intervals, not a range phrase. The Wilson intervals are wide (champion 11.1% to 25.8%), which is what a sample of 100 buys.
- The sample came from the recorded golden set, and that set has a known flaw. The recorded `golden.jsonl` (2,313 records, 16 repos) was sourced by SWE-bench provenance from verified, test and dev records, and by `issue_id` it overlaps the recorded splits: 671 records in train, 1,418 in val and 224 in test. It was not held out from training. Every number in this report therefore measures the variants on an eval pool that shares instances with the training and validation splits. Current code cannot reproduce that artifact: its default (`golden_source_split="test"` in `data_engineering/config.py:72`) extracts from the 889 record test split and `_check_golden_isolation` raises on train overlap. The flaw is documented in full in [`docs/dataset.md`](dataset.md) and [`docs/deep-dives.md`](deep-dives.md). A clean re-measurement would need a fresh golden set built by current code and a re-run of all four variants on it.
- `FAIL_TO_PASS` in this harness is strict: the generated patch must apply cleanly and flip the tests inside the real repository container, with no grading heuristics.
- The champion is also the fastest of the four on this sample (8.92 seconds against 10.04 seconds for the base), consistent with the LoRA emitting a diff without spending budget on out-loud reasoning. Latency here is one sample of 100 per variant; treat small gaps cautiously.

---

## 4. Reproduce

```bash
export EVAL_DATASET_RUN_ID=expanded-repos

# Base model baseline
python -m evaluation.cli run --split golden --sample 100 \
  --models qwen3-14b:baseline --resume run_baseline

# The three QLoRA variants
python -m evaluation.cli run --split golden --sample 100 \
  --resume run_golden

# The exact compare that produced assets/results.txt
python -m evaluation.cli compare --run_ids run_baseline,run_golden
```

Eval cost is recorded per EvalRun (`cost_usd`, inference GPU-minutes at $0.0417 per minute for the A100-80GB plus test-container vCPU time). The figure in [`assets/results.txt`](../assets/results.txt) is the original run's recorded estimate, not a price quote at current pricing. See [`docs/experiments.md`](experiments.md) for cost controls.

---

## 5. Assets and cross-references

| What | Where |
| --- | --- |
| Raw compare output (source of truth for the numbers above) | [`assets/results.txt`](../assets/results.txt) |
| Full evaluation methodology and statistics | [`docs/evaluation.md`](evaluation.md) |
| Training loop and variant recipe | [`docs/experiments.md`](experiments.md) |
| Dataset construction, including the golden caveat | [`docs/dataset.md`](dataset.md) |
| OpenAI-compatible serving of the adapter | [`docs/api.md`](api.md) |
| Champion model (published) | [`ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b`](https://huggingface.co/ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b) |
| Decision record and promotion gate | [`../promotion/MODEL_CARD.md`](../promotion/MODEL_CARD.md) |
