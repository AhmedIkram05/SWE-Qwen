# Experiments Guide: Train, Evaluate, Promote

The experiment loop is one command per phase: build the dataset, train QLoRA variants on serverless A100s, evaluate them execution-style against the golden set, then promote a statistically proven champion. This guide is the how-to. [`docs/evaluation.md`](evaluation.md) is the methodology and [`docs/deep-dives.md`](deep-dives.md) holds the component detail, including the golden-set caveat that applies to every eval number in this guide.

```text
data-pipeline run -- run_3config_comparison -- eval run -- eval compare -- promote.yml
   about 20K records        3 capped QLoRA runs          F2P/P2P            four-condition gate
```

Five QLoRA variants are configured in `config/qlora_variants.yaml`; three have been trained and evaluated (`baseline_14b`, `higher_rank_14b`, `higher_lr_14b`). `efficient_14b` is a quick-debugging config and `strong_14b` is staged and unevaluated.

---

## 1. Prerequisites and Environment

```bash
uv sync --extra dev --extra training --extra eval --extra inference

gcloud auth application-default login
modal setup
wandb login

export MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=...
export WANDB_API_KEY=...
```

Local Python authenticates to GCP through Application Default Credentials (`gcloud auth application-default login`). `HF_TOKEN`, `GCP_PROJECT_ID` and `GCP_REGION` are not read by local Python: they are workflow, Terraform and Modal-secret inputs (see `.env.example`). The code reads `DATA_PIPELINE_*` variables for the data pipeline and `SERVING_*` variables for serving.

W&B layout (used by every phase):

| Object | Name |
| ------ | ---- |
| Entity | `2571642-university-of-dundee` |
| Data project | `swe-qwen-data` (dataset artifacts: `dataset-raw:v8`, `validated:v8`, `cleaned:v8`, `train:v23`, `val:v18`, `test:v14`, `golden:v23`, `validation_errors:v2`) |
| Run project | `swe-qwen` (training runs, eval runs, model artifacts `model-qwen3-14b-{variant}`) |
| Registry | `eval-champion` (promoted variants) |

Library versions differ by surface. Quote the one you are running:

| Surface | Pins |
| ------- | ---- |
| `pyproject.toml` (local install) | torch 2.13.0, `transformers>=5.5,<5.27`, `peft>=0.19,<0.23`, `trl>=1.9,<1.20`, and on Linux `vllm>=0.26,<0.35` |
| Modal train image (`training/modal_train.py`) | torch 2.11 (cu126), `transformers>=5.5,<5.6`, `unsloth[colab-new]` from git, flash-attn 2.8.3 cu126 for torch 2.11 |
| Modal eval and serve images (`evaluation/inference.py`, `inference/modal_serve.py`) | `vllm>=0.26,<0.29` |

---

## 2. Build the Dataset

All stages are one Typer CLI, `python -m data_engineering.cli` (console script `data-pipeline`), with three subcommands: `run`, `tokenize` and `config`. Data docs: [`docs/dataset.md`](dataset.md).

```bash
python -m data_engineering.cli run \
  --run-id expanded-repos \
  --tokenize-model qwen3-14b \
  --tokenize-max-length 8192

python -m data_engineering.cli run --run-id expanded-repos --resume-from cleaned --stages split,golden,tokenize

python -m data_engineering.cli config
```

| Flag | Default | Purpose |
| ---- | ------- | ------- |
| `--swe-bench-dir` | `data/swe_bench` | Raw SWE-bench JSONL source |
| `--output` / `-o` | `data/` | Output directory for pipeline artifacts |
| `--max-patch-lines` | `500` | Reject degenerate patches |
| `--min-golden` | `100` (from config) | Minimum golden examples target |
| `--resume-from` | none | `validated` or `cleaned`: skip completed stages |
| `--stages` | all | Comma list, for example `split,golden` |
| `--run-id` / `--run-name` | auto | Run id override, descriptive W&B run name |
| `--train-ratio` / `--val-ratio` / `--test-ratio` | 0.8 / 0.1 / 0.1 | Split proportions by repo |
| `--bigquery` / `--no-bigquery` | off | BigQuery repo-stat enrichment |
| `--augment-codecontests` / `--augment-codealpaca` | off | Optional external augmentation (train split only) |
| `--max-train-examples` | `30000` | Cap total training size after augmentation |
| `--tokenize-model` | registry default | Tokenizer model for the tokenize stage. Also settable as `DATA_PIPELINE_TOKENIZE_MODEL` |
| `--tokenize-max-length` | trainer window capped by registry context (4,096 for `qwen3-14b`) | The recorded run passed 8192 |

The run prints a JSON summary `{run_id, manifest_hash, stats, gcs_paths, wandb_artifacts, tokenized_paths}` and writes `manifest.json` plus `dataset_card.md` alongside the stage files. Remember the `run_id`: it feeds eval and training.

Recorded run shape (see `docs/dataset.md` for the full table): 20,477 raw records (source split train 17,657, test 2,127, verified 468, dev 225; ingest pins dataset version `2025-04-29` and filters train to 80 Python repos), 20,470 validated, 17,456 cleaned, split 15,011 / 1,556 / 889, tokenized 14,833 / 1,550 / 885 / 2,304. The recorded golden artifact (2,313 records) overlaps those splits by `issue_id` and cannot be reproduced by current defaults; current code builds golden from the test split and raises on train overlap. Read the golden section of `docs/dataset.md` before building an eval pool for a new experiment.

---

## 3. Train QLoRA Variants

### 3.1 Config is YAML, not code

`config/qlora_variants.yaml` is the single source of truth. Add a variant there and both training and the comparison script pick it up:

```yaml
baseline_14b:
  lora: {r: 16, alpha: 32, dropout: 0.0}
  training:
    lr: 2.0e-5
    per_device_train_batch_size: 2
    gradient_accumulation_steps: 8
    max_grad_norm: 1.0
    bf16: true
    gradient_checkpointing: true
    max_seq_length: 4096
    packing: false
```

Variants override only what they specify. `training/qlora_config.py::_get_variant_config` deep-merges a deepcopy of `baseline_14b` under every requested variant. There is no `inherits:` key in the YAML, and merging only merges keys that exist: `efficient_14b`'s YAML comment lists `load_best_model_at_end`, `metric_for_best_model` and `greater_is_better` as inherited, but those keys are commented out in `baseline_14b`, so they are absent from `efficient_14b`'s resolved config too. The comment is wrong; the deep merge is the truth. Docs state the merge reality.

Packing: current code sets `packing: false` in the YAML and forces it in `qlora_config.py` for the base config and every GPU override, because packing concatenates examples across the `-100` prompt boundaries of pre-tokenized shards and corrupts the loss mask. The recorded champion run packed anyway via Unsloth (its log shows 3,000 capped examples packed into 1,214). That predates the force-off. When you train today, packing is off; when you read the recorded log, packing was on. Do not mix the two in one claim.

Configured variants, five in the YAML, three trained and evaluated:

| Variant | LoRA | LR | Epochs | Status |
| ------- | ---- | -- | ------ | ------ |
| `baseline_14b` | r16, alpha 32 | 2e-5 | 1 | evaluated |
| `higher_rank_14b` | r32, alpha 64 | 2e-5 | 1 | evaluated, champion |
| `higher_lr_14b` | r16, alpha 32, dropout 0.05 | 5e-5 | 1 | evaluated |
| `efficient_14b` | r8, alpha 16 | 5e-5 | 2 | quick-debugging tier |
| `strong_14b` | r64, alpha 128 | 1e-4 | 3 | staged, unevaluated |

### 3.2 Direct training on Modal

```bash
modal run training/modal_train.py::train_qlora \
  --model-name qwen3-14b --variant baseline_14b \
  --run-id expanded-repos --max-train-samples 5000
```

Under the hood: Modal builds the image as code, `modal.Image.debian_slim(python_version="3.11")`, with torch 2.11 (cu126), `transformers>=5.5,<5.6`, peft, trl and bitsandbytes, `unsloth[colab-new]` from git, the flash-attn 2.8.3 cu126 wheel for torch 2.11, and `xformers>=0.0.29`. The job runs with the `wandb-secret` and `hf-secret` Modal secrets, mounts the shared `swe-qwen-models` volume, downloads the `tokenized/{run_id}` split from the public GCS bucket, trains, saves a checkpoint every 10 steps keeping the last three (`save_steps: 10`, `save_total_limit: 3`), and logs to W&B. It returns `{status, wandb_run_id, artifact_name}`. `UNSLOTH_ENABLED=0` forces the TRL plus PEFT fallback path.

Step counts depend entirely on the cap, so quote them with one. The recorded champion run used a 3,000 row cap: Unsloth packed those into 1,214 examples, giving 76 steps at effective batch 16, a runtime of 4,708 seconds, `train_loss` 0.627 and last logged loss 0.5843 (all from `logs/modal-higher_rank_14b-20260806-030415.log`). The baseline log records 4,214 seconds and loss 0.6472; those numbers are the baseline's, not the champion's. A full epoch over the tokenized 14,833 train examples at effective batch 16 is about 927 steps, which at the recorded pace (about 59 seconds per step in the capped run) sits near the five hour timeout (18,000 seconds). Any claim of the form "a 1-epoch 14B run totals 16 to 76 steps" describes capped smoke and comparison runs only. Budget a full-corpus epoch as a near-timeout run, and prefer `--max-train-samples` for iteration.

GPU reality: on Modal A100-80GB the GPU override adapts the YAML's base shape to the hardware, `max_seq_length` 8,192 and batch 8 by 2 (effective 16, the same product as the YAML's 2 by 8). Tokenize and train alignment is intentional: the pipeline tokenizes at the trainer window by default (4,096 for qwen3-14b via the matching variant) while the A100-80GB trainer window is 8,192, so tokenized data is never longer than the training window (pinned by `tests/test_contract_config.py`; the recorded run tokenized at 8,192).

Why public GCS instead of a Modal volume mount? The GCP org blocks service-account HMAC keys (`iam.disableServiceAccountKeyCreation`), so Modal cannot use `CloudBucketMount`. The bucket's objects are public-read in dev; training fetches via stdlib urllib from the GCS JSON API. Anything placed in that bucket is world-readable.

### 3.3 Train and compare all three variants

```bash
export EVAL_DATASET_RUN_ID=expanded-repos
python scripts/run_3config_comparison.py --run-id expanded-repos --max-train-samples 3000
python scripts/run_3config_comparison.py --run-id expanded-repos --force-retrain --max-train-samples 3000
```

`run_3config_comparison.py` is resumable: state persists in `scripts/.pipeline-state.json`, it reconciles with W&B before reusing cached runs, supports `--dry-run`, and tags the winner `challenger` to `champion` via W&B before dispatching `promote.yml`.

`scripts/f2p_proxy.py` is dry-run only. The module hard-codes `DRY_RUN_ONLY = True` and every score dict carries `"dry_run": True`. Its proxy ranking can invert relative to true F2P and must never drive promotion.

### 3.4 Resume and thin checkpoints

```bash
python -m training.qlora_train --model-name qwen3-14b --variant baseline_14b \
  --resume data/expanded-repos_tokenized/ --wandb-project swe-qwen
```

Checkpoint hygiene: `save_strategy` keeps the last three; use `training/resume.py` to locate the newest adapter for serving. Failure mode seen in an early log: a W&B upload failure at the end of training can lose the artifact even though the adapter itself trained. Intermediate per-run checkpoint uploads are the mitigation; check the artifact exists before dispatching eval.

---

## 4. Evaluate

Evaluation is execution-based. See [`docs/evaluation.md`](evaluation.md) for methodology. All commands come from the `evaluation/` CLI (`python -m evaluation.cli`).

```bash
export EVAL_DATASET_RUN_ID=expanded-repos

python -m evaluation.cli run --split golden --sample 100 \
  --models qwen3-14b:baseline --resume run_baseline

python -m evaluation.cli run --split golden --sample 100 \
  --models qwen3-14b:baseline_14b,qwen3-14b:higher_rank_14b,qwen3-14b:higher_lr_14b \
  --resume run_golden

python -m evaluation.cli compare --run_ids run_baseline,run_golden
```

Eval tiers (all seed 42):

| `--mode` | Sample | Split |
| -------- | ------ | ----- |
| `smoke` | 20 | `swebench_verified` |
| `dev` | 100 | `swebench_verified` |
| `final` | 500 | `swebench_verified` |
| `full` | 5,000 | `golden` (or `--sample` for a sub-sample) |

Tier subsets are deterministic (`tier_seed 42`). `--sample` overrides the tier size. `--ci-mode` only sets the sample size; the actual CI F2P gate runs with `--mode smoke` (20-instance tier, 5% absolute F2P-drop tolerance against the stored baseline, plus the 15% floor). `--update-baseline` writes the CD-owned `smoke_baseline.json` (main only). `--backend modal` (default) or `--backend local` with `--ollama-model qwen2.5-coder:7b` for offline debugging. Tuning knobs such as `max_parallel` and `max_new_tokens` are `EvalConfig` fields set via `EVAL_*` env vars; there are no CLI flags for them.

Cost controls: cost is recorded per `EvalRun` (`cost_usd`, inference GPU-minutes at $0.0417 per minute plus test vCPU at two times $0.008 per hour), so smaller samples scale down accordingly. Cold starts dominate the first run; the eval config caches repos (`eval-repo-cache`) and test images (`eval-test-cache`) on Modal volumes. The recorded receipt in `assets/results.txt` covers the two-run, four-model comparison on 100 instances; treat its total as run-specific, not a flat rate.

Langfuse limit, stated plainly: eval traces carry `prompt=` set to the issue body, not the rendered prompt (`evaluation/harness.py`). Use them as issue-to-patch records.

---

## 5. Promote a Champion

Two different things happen after a compare, and the distinction matters.

### 5.1 What `eval compare` does (and does not do)

`python -m evaluation.cli compare --run_ids run_baseline,run_golden` aggregates the paired runs, reports rates with Wilson CIs and paired significance, revalidates the best run against the two absolute floors (F2P at least 15%, P2P at least 90%, in `evaluation/comparison.py`), and then attempts a best-effort W&B champion alias (`promote_champion_to_registry`). The alias step is best-effort: it warns and returns `None` when W&B, the artifact, or the alias call is unavailable. There is no `--promote-to-registry` flag, and `compare` does not run the margin, P2P-regression or significance gates. An alias from `compare` is a bookkeeping convenience, not a promotion decision.

### 5.2 CI promotion (the four-condition gate)

```bash
gh workflow run promote.yml -f candidate_variant=higher_rank_14b
```

`promote.yml` is dispatch-only and gated by `RUN_MODAL_EVAL` (with `RUN_MODAL_EVAL=false` it runs the decision path without Modal spend). It runs a paired challenger-against-champion eval on the dev tier (100 instances, seed 42), then the gate in `promotion/rules.py::decide()`, fed by `promotion/gate.py::evaluate_pair`:

1. Floors: candidate F2P at least 15% and P2P at least 90% (`MIN_F2P_FLOOR`, `MIN_P2P_FLOOR`, hardcoded literals, not env-overridable).
2. Margin: candidate F2P at least champion F2P plus `PROMOTE_MIN_F2P_GAIN` (default 0.05, five points; env-overridable and recorded in the decision record).
3. P2P ceiling: candidate P2P at least champion P2P minus `PROMOTE_MAX_P2P_REGRESSION` (default 0.02, two points; env-overridable and recorded).
4. Significance: the paired-bootstrap 95% CI lower bound of the F2P gain is strictly greater than zero. Equality fails. This is the bootstrap bound on the paired difference, not a Wilson interval: Wilson bounds a single rate, the bootstrap bounds candidate-minus-champion.

All four must pass; there is no alternate path. Rejection reasons: `fatal-flaw` (floors or margin), `regression` (P2P ceiling), `micro-gain` (bootstrap lower bound at or under zero). A rejection is a successful workflow outcome: no deploy outputs are emitted, deploy is skipped, and the run exits zero with the decision recorded. On a pass, the decision is recorded in W&B and `promotion/audit.py`, the champion record updates, and deployment proceeds behind the `production` GitHub Environment. Only a successful deploy step publishes `gs://swe-qwen-datasets/ci/champion.json`; a rolled-back deploy does not. The promotion probe needs `MODAL_WEB_URL` and `MODAL_WEB_TOKEN` alongside the Model secrets.

Failure mode: `evaluate_pair` raises when the two runs do not share a dataset run id and tier seed, or when either run lacks results. That is deliberate: comparing a challenger against a champion evaluated on different instances would produce a meaningless gain.

---

## 6. Serve the Champion

```bash
modal deploy inference.modal_serve
curl -s https://<workspace>.modal.run/v1/chat/completions \
  -H "Authorization: Bearer $MODAL_SERVE_TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"qwen3-14b:baseline_14b","messages":[{"role":"user","content":"Write a prime sieve."}]}'
```

Full wire format: [`docs/api.md`](api.md). Two serving facts worth repeating here: an unresolvable adapter returns `404 model_not_found` and is never silently replaced by the base model, and GPU selection at Modal import prefers `SERVING_GPU`, then the registry tier (A100-80GB for `qwen3-14b`), while CD substitutes `vars.SERVING_GPU` defaulting to `A10G:1`.

---

## 7. Recipe: Onboarding a New Base Model

1. Add the model to `config/models.yaml` (hf_id, quantization, serving_hf_id, gpu, context_window, target_modules), or use `model add` to write the gitignored user overlay.
2. Re-tokenize: `python -m data_engineering.cli tokenize --run-id <id> --model-name my-model --max-seq-length 8192`.
3. Train variants per section 3 (mind the cap and the step arithmetic), evaluate per section 4, promote per section 5.
4. Serve: deployment is registry-driven (`serving_hf_id` plus `serving_quantization` per model in `config/models.yaml`; AWQ int4 `Qwen/Qwen3-14B-AWQ` for `qwen3-14b`). No code edits are needed to swap models.

No code changes elsewhere. The platform is the product.

---

## 8. Troubleshooting

| Symptom | Cause and fix |
| ------- | ------------- |
| Modal eval 500s or aiohttp errors | `max_parallel` in EvalConfig: 64 broke Modal 1.5.3. Keep at most 16 |
| Patched outputs truncated mid-diff | Context budget: 2,048 tokens was too small once reasoning is removed. `max_new_tokens` 8,192 is the default |
| Training eval OOM on A10G | By design: `eval_strategy='no'`. Evaluate separately |
| Full-tokenized training run hits the five hour timeout | Expected at about 927 steps for 14,833 examples at effective batch 16. Cap with `--max-train-samples` or split the epoch budget |
| Terraform auth failure | `iam.disableServiceAccountKeyCreation` blocks keys. Use Workload Identity Federation, never a service-account key |
| Stub rather than real model on `uvicorn` | `SERVING_STUB=0` for vLLM; the default is the deterministic stub |
| `404 model_not_found` for a known variant | The adapter resolved nowhere (local checkpoint dir and W&B artifact both missing). The server does not fall back to the base model. Publish or pull the adapter, then retry |
| `promotion` compared runs refuse to pair | The runs differ in `dataset_run_id` or `tier_seed`. Set `EVAL_DATASET_RUN_ID` so both runs share one eval window |
