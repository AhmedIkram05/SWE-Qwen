# Deep Dives

Every subsystem below is independently runnable and CI gated. Model identity resolves through the registry (`registry/`, `config/models.yaml`, and the gitignored `config/models.user.yaml`). The `qwen3-14b` values quoted throughout are the current default model's receipts, not hardcodes. Screenshots are dated receipts: they record what a run printed on its day, and the text beside them carries the current numbers.

## Component Deep Dives

### 0. Model Registry (`registry/`)

Any open-weight causal language model on Hugging Face plugs into every stage with one command. No tracked config is edited, no GPU is used, and no weights are downloaded:

```bash
model add meta-llama/Llama-3.1-8B-Instruct --name llama-31-8b --context 8192 --target-modules auto
model list
```

How `add` validates (four HTTP probes via `httpx`, 15 second timeout, redirects followed):

1. `HEAD /api/models/{hf_id}`: the repo must exist, otherwise exit 1.
2. `GET .../resolve/main/config.json`: with `--context 0`, `max_position_embeddings` resolves the context window. Absent, non-integer or non-positive values exit 1.
3. `GET .../resolve/main/tokenizer_config.json`: a chat template must be present unless `--allow-no-template` is passed. The same file derives `prompt_behavior.no_think` from thinking markers (`enable_thinking`, `chat_template_continue_generation`).
4. `--target-modules auto`: an offline stand-in for `peft.find_all_linear_names`. Eleven known architecture prefixes (`_ATTN_MLP_ARCHES` in `registry/cli.py`: llama, mistral, mixtral, qwen, gemma, phi, starcoder2, olmo, exaone, granite, nemotron) get the standard seven module set. Anything else falls back to peft's mapping, then to the seven module default with a warning.

`add` writes only to `config/models.user.yaml`. `load_models()` deep merges that overlay under the tracked `config/models.yaml` per model key, cached on both files' mtimes so a rewrite invalidates automatically. Every stage reads through `registry/` with precedence env over registry over literal last resort, so a new key is usable everywhere at once.

| Per-model field | Drives |
| --------------- | ------ |
| `hf_id`, `context_window`, `target_modules` | tokenize tokenizer and length; QLoRA target modules |
| `quantization`, `fallback_quantization` | Unsloth path; TRL plus PEFT plus bitsandbytes fallback precision |
| `serving_hf_id`, `serving_quantization` | serving base: pre-quantised AWQ or FP8 when set, plain bf16 or fp16 with the `quantization` kwarg omitted when null |
| `prompt_behavior.no_think` | gates both the `/no_think` insert and the `enable_thinking=False` template kwarg |
| `gpu_mapping` (primary/fallback) | Modal training GPU, serving GPU, device memory budgets |
| `default: true` | the one key all `--model` defaults resolve through (`registry.default_model_key()`) |

Registry today: four entries. `qwen3-14b` is the default (NF4 4-bit, bf16 compute, AWQ serving base `Qwen/Qwen3-14B-AWQ`, `no_think`, a100-80gb primary, context 32,768, seven LoRA target modules). The others are `smollm2-135m`, `mistral-7b-v03`, and `qwen3-30b-a3b`, retained for future phases. Unknown keys and missing files raise. There is no silent fallback model in the serving or eval path.

Failure mode: a registry entry that passes `add` can still fail later if the served quantisation does not match the base it was trained on. The registry stores the two separately (`quantization` for training, `serving_quantization` for serving) and `ServeConfig` refuses a quantisation backend with no pre-quantised base, so that mismatch fails at config load rather than at first request.

<p align="center">
  <img src="../assets/media/registry-list.png" width="700" alt="model list, merged registry view" />
  <br/><em><code>model list</code> dated receipt: the merged view over <code>config/models.yaml</code> plus the user overlay, one row per registered model.</em>
</p>

### 1. Data Engineering (`data_engineering/`)

Responsibility: turn raw GitHub issue and PR dumps into a tokenized, pydantic typed training corpus, reproducibly, with every stage versioned. The central type is `IssueRecord` (`data_engineering/schema.py`): fifteen typed fields covering identity (`issue_id`, `repo`, `pr_number`), the issue body, the gold patch (`patch_diff` plus parsed hunks), test results, PR context (title, description, commit messages), changed files, test files changed, labels, repo domain, and a `metadata` dict carrying SWE-bench provenance (`base_sha`, `head_sha`, `test_patch`, `source_split`, `is_verified`, `instance_id`). Records are validated on ingestion so downstream stages never see malformed rows.

Every stage runs from one command (`python -m data_engineering.cli run`):

| Stage | What actually happens | Recorded count |
| ----- | --------------------- | -------------- |
| `ingest` | Loads SWE-bench from the local Hugging Face cache (`data/swe_bench/`): Verified test, test, dev, and train filtered to 80 Python repos (`SWE_BENCH_PYTHON_REPOS`), dataset version pinned `2025-04-29`, repo to domain map (data-ml, web-api, utils, testing) | 20,477 raw |
| `validate` | Builds `IssueRecord`: `patch_diff` must parse as `unidiff.PatchSet` or match `---`, `+++`, `@@` headers; field errors go to `validation_errors.jsonl` | 20,470 valid, 7 errors |
| `clean` | Six counted gates (no test files, patch over 500 lines, binary diffs, non-Python under 0.5 py-ratio, empty body, no F2P signal), then exact `(repo, issue_id, pr_number)` dedup and SHA-256 content dedup | 17,456 cleaned |
| `split` | By-repo assignment to train, val and test; seed 42 pinned (run-id derived only under `run_id_override`) | 15,011 / 1,556 / 889 |
| `golden` | Builds the golden eval set. See the golden caveat below: the recorded artifact and the current default do different things | 2,313 recorded |
| `version` | Logs eight `dataset-{stage}` W&B artifacts with per-stage metadata (project `swe-qwen-data`) | 8 artifacts |
| `archive` | Mirrors every JSONL plus `manifest.json` and `dataset_card.md` to `gs://swe-qwen-datasets/datasets/{run_id}/` | 8 objects |
| `card` | Generates `dataset_card.md` from the run's own stats | n/a |
| `tokenize` | Registry tokenizer, `max_length` is the trainer window capped by registry context; arrow `DatasetDict` with train, val, test and golden splits | 14,833 / 1,550 / 885 / 2,304 |

#### The golden caveat, in full

The recorded `golden.jsonl` and the code that exists today are not the same thing, and the docs used to conflate them.

The recorded run (`assets/data-eng.txt`, and the pipeline log it preserves) produced 2,313 golden records from 16 repos, sourced by SWE-bench provenance from the verified, test and dev source splits. Raw ingest was 20,477 records across 46 repos with `source_split` train 17,657, test 2,127, verified 468 and dev 225. By `issue_id`, the recorded golden set overlaps the recorded splits: 671 records also appear in train, 1,418 in val and 224 in test. So the recorded golden set was not held out from training, and no leakage claim holds for that artifact.

Current code defaults differently. `DataPipelineConfig.golden_source_split` is `"test"` (`data_engineering/config.py:72`). Extraction then runs over the 889 record repo-stratified test split only, with the F2P keyword proxy (test files changed present, fix or close or resolve keywords), and `_check_golden_isolation` in `data_engineering/split.py` raises `RuntimeError` if any golden repo falls outside the test repos or overlaps train repos (`source_split="all"` is the explicit opt-in that downgrades this to a logged error). Current code therefore cannot reproduce the recorded 2,313 record artifact: run today with defaults, it builds a smaller test-split golden set and refuses the recorded one's shape. Anyone quoting eval numbers measured on the recorded golden set (the 100 instance comparison in `assets/results.txt`) is quoting that artifact, overlaps included. That is stated plainly in `docs/dataset.md` and `docs/evaluation.md` as well.

#### Clean gates, precisely

`no_test_files` (empty `test_files_changed`), `patch_too_large` (over `--max-patch-lines`, default 500), `binary` (line anchored `Binary file`), `non_python` (Python line ratio under 0.5), `empty_body`, and `no_f2p_signal` (fix, close or resolve keyword regex over commit messages plus PR description, or `metadata.has_test_patch`). Conditional demotion: records without SWE-bench verified provenance keep `no_test_files` and `no_f2p_signal` as warnings and are retained; only the other four gates stay hard for them. Recorded removals: non-Python 1,212, patch too large 1,149, binary 12, exact dedup 468 plus content dedup 258 (726 duplicates). Per-gate counts overlap, so they do not sum to the 3,014 removed (20,470 to 17,456).

Tokenize, precisely: labels are `[-100] * prompt_len + input_ids[prompt_len:]`, so loss falls only on the completion. Over-length examples are dropped, never truncated (recorded drops: 178 train, 6 val, 4 test, 9 golden). Prompt construction goes through `inference.prompt_builder.render_system_and_user` so train and eval see byte-identical prompts (context files capped at 20, test files at 10, snippets five files by 150 lines). Output is a Hugging Face `DatasetDict` (`save_to_disk`) under `data/{run_id}_tokenized/`, mirrored to GCS at `tokenized/{run_id}/`.

Every run writes `manifest.json` (run id, source, git SHA, generated at, per-stage records, bytes and sha256 for all eight JSONL artifacts, effective config) and `dataset_card.md`. `python -m data_engineering.cli config` dumps the effective `DataPipelineConfig`.

Two optional augmenters slot in where the data allows: `--bigquery` (repo stats from `bigquery-public-data.github_repos.sample_repos`, cached to `bigquery_repo_stats.json`) after ingest, and `--augment-codecontests` plus `--augment-codealpaca` (synthetic `IssueRecord`s from DeepMind code_contests Python solutions and CodeAlpaca-20k, capped by `--max-train-examples`) applied to the train split only after splitting.

Trade-off: dropping over-length records rather than truncating keeps the prompt and completion boundary exact, at the cost of silently losing the longest (often hardest) examples. The drop counts are logged per split so the loss is visible. Failure mode: a tokenize length that exceeds the trainer window wastes GPU memory and can OOM; the contract test pins tokenize length at or under the trainer window.

<p align="center">
  <img src="../assets/media/cli-data-pipeline.png" width="700" alt="python -m data_engineering.cli --help" />
  <br/><em>Dated receipt: <code>python -m data_engineering.cli --help</code>, one command for the nine stage pipeline, defaults resolved from the registry.</em>
</p>

<p align="center">
  <img src="../assets/media/gcs-artifacts.png" width="700" alt="gs://swe-qwen-datasets expanded-repos artifact tree" />
  <br/><em>Dated receipt: live GCS tree <code>datasets/expanded-repos/swebench/*.jsonl</code>, eight stage files from the recorded run.</em>
</p>

```mermaid
flowchart LR
    A["raw.jsonl"] --> B["validate.py<br/>IssueRecord pydantic schema<br/>errors to validation_errors"]
    B --> C["clean.py<br/>6 quality gates plus dedup"]
    C --> D["split.py<br/>by-repo train/val/test, seed 42"]
    C --> E["golden.py<br/>see golden caveat above"]
    D --> E
    C --> F["tokenize.py<br/>registry tokenizer, drop not truncate"]
    D --> F
    F --> G["version, archive, card<br/>W&B, GCS, dataset_card.md"]
    style A fill:#2a2a52,color:#fff
    style B fill:#3b82f6,color:#fff
    style C fill:#3b82f6,color:#fff
    style D fill:#3b82f6,color:#fff
    style E fill:#f59e0b,color:#1f2937
    style F fill:#8b5cf6,color:#fff
    style G fill:#10b981,color:#fff
```

| Parameter | Setting | Rationale |
| --------- | ------- | --------- |
| Max patch lines | 500 (`--max-patch-lines`) | reject model-unanswerable mega-diffs |
| Language gate | Python only (py-ratio at least 0.5) | consistent, testable corpus |
| Binary and empty records | dropped | no junk tokens in training |
| Duplicates | exact key plus SHA-256 content (726 removed) | no data inflation |
| Split | per-repo train/val/test, seed 42 pinned | a repo sits in one split, so val and test measure cross-repo generalisation |
| Golden set | recorded artifact overlaps train/val/test by issue_id; current default builds from the test split and raises on train overlap | see the golden caveat; the recorded run cannot be reproduced by current defaults |
| Tokenization | registry tokenizer, length capped by trainer window; drop not truncate | fits the LoRA training window; exact loss mask |

Recorded run numbers (run id `expanded-repos`): ingest 20,477 (source_split train 17,657, test 2,127, verified 468, dev 225, 46 repos) to validate 20,470 (7 schema errors) to clean 17,456 (1,212 non-Python, 1,149 oversized patches, 12 binary, 726 duplicates; per-gate counts overlap) to split 15,011 / 1,556 / 889 to golden 2,313 recorded (overlaps above) to tokenized 14,833 / 1,550 / 885 / 2,304.

Reproducibility: any stage re-runs independently (`--stages ingest,validate,clean`, `--resume-from validated|cleaned`), every run is hash pinned in `manifest.json` and `dataset_card.md`, and artifacts are versioned in W&B and mirrored to GCS. Ingest, prompt building and patch application all parse diffs through the shared `data_engineering/diff_utils.py` (stdlib only). See [docs/dataset.md](dataset.md).

### 2. QLoRA Training (`training/`)

Responsibility: fine-tune a registry base model with QLoRA on Modal serverless GPUs, log to W&B, and land the adapter as a W&B artifact and on the `swe-qwen-models` Modal volume.

```mermaid
flowchart LR
    A["data/{run_id}_tokenized/"] --> B["modal_train.py<br/>Modal app swe-qwen-training-v2"]
    B --> C["qlora_trainer.py<br/>Unsloth plus FlashAttention 2.8"]
    C --> D["W&B artifact<br/>model-{key}-{variant}"]
    D --> E["Modal volume /models<br/>qlora-output/{variant}-{run}/"]
    style A fill:#2a2a52,color:#fff
    style B fill:#8b5cf6,color:#fff
    style C fill:#8b5cf6,color:#fff
    style D fill:#7c3aed,color:#fff
    style E fill:#10b981,color:#fff
```

Five variants are configured in `config/qlora_variants.yaml`; three have been trained and evaluated:

| Variant | LoRA rank | lr | batch by grad-accum | epochs | status |
| ------- | --------- | -- | ------------------- | ------ | ------ |
| `baseline_14b` | r16, alpha 32, dropout 0.0 | 2e-5 | 2 by 8 | 1 | evaluated |
| `higher_rank_14b` | r32, alpha 64 | 2e-5 | 1 by 16 | 1 | evaluated, champion |
| `higher_lr_14b` | r16, alpha 32, dropout 0.05 | 5e-5 | 2 by 8 | 1 | evaluated |
| `efficient_14b` | r8, alpha 16 | 5e-5 | 2 by 8 | 2 | quick-debugging config |
| `strong_14b` | r64, alpha 128 | 1e-4 | 2 by 8 | 3 | staged, unevaluated |

Dropout 0.0 matters: Unsloth's fast-patching path requires it (the YAML records `2x speed` for that path). Inheritance lives in `training/qlora_config.py`: `_get_variant_config` deep merges a deepcopy of `baseline_14b` under every requested variant, so the YAML declares deltas only. One correction to a comment in that YAML: `efficient_14b` does not inherit the commented-out `load_best_model_at_end`, `metric_for_best_model` and `greater_is_better` keys listed in its inherit comment. Those keys are commented out in `baseline_14b`, so they are absent from the merged config. Deep merge merges what exists; comments do not merge.

Shared settings: `max_seq_length=4096` in the base shape, bf16, `paged_adamw_8bit`, cosine schedule, warmup ratio 0.03, weight decay 0.01, `max_grad_norm=1.0`, gradient checkpointing, `save_steps=10` keeping the last three checkpoints, `eval_strategy="no"` (in-training eval OOMs on A10G; evaluation is a separate execution-based step by design), `report_to="wandb"`. GPU comes from the registry `gpu_mapping` primary (A100-80GB for `qwen3-14b`), Modal timeout 18,000 seconds (five hours), one retry.

Packing needs a dated distinction. Current code sets `packing: false`: the YAML declares it, `qlora_config.py` forces it in the base config and in every GPU override, because packing concatenates examples across `-100` prompt boundaries and corrupts the loss mask on pre-tokenized input. The recorded champion run packed anyway: its log (`logs/modal-higher_rank_14b-20260806-030415.log`) shows Unsloth packing 3,000 capped examples into 1,214 packed examples over 76 steps. That recorded run predates the current force-off. State the current setting (`packing: false`) as the live behaviour and the packed log as a dated receipt; do not quote either as the other.

Recorded champion run, correctly attributed: `higher_rank_14b` on a 3,000 row cap (`--max-train-samples 3000` in the comparison script), 1,214 packed examples, 76 steps, 4,708 seconds, `train_loss` 0.627 with last logged loss 0.5843. The often quoted 4,214 seconds and loss 0.6472 belong to the baseline run's log (`logs/modal-baseline_14b-20260806-013838.log`), not to the champion. A full epoch over the tokenized 14,833 train examples at effective batch 16 is about 927 steps, which at the recorded pace sits near the five hour timeout; the 76 step figure describes the capped recorded run only. Queuing a full-tokenized run without a cap is therefore a timeout risk, not a routine run.

GPU overrides adapt the shape to the hardware (`GPU_MEMORY_OVERRIDES`): on A100-80GB the effective window is 8,192 with batch 8 by 2 (same effective batch 16, longer context). Tokenization defaults to the trainer window capped by registry context, so tokenized data is never longer than the training window by default; a contract test (`tests/test_contract_config.py`) pins that alignment, the packing off invariant, and `save_steps` below total steps for the runs it models. Failure mode: the contract pins alignment for the default variant and GPU; a hand-set `--tokenize-max-length` above the trainer window reintroduces the mismatch by hand.

How a training run happens:

1. `modal run training/modal_train.py::train_qlora` boots an image-as-code Modal app (`swe-qwen-training-v2`): `debian_slim` (Python 3.11), torch 2.11 (cu126), `transformers>=5.5,<5.6`, `unsloth[colab-new]` from git, the flash-attn 2.8.3 cu126 wheel for torch 2.11, and `xformers`, with `wandb-secret` and `hf-secret` secrets and the `swe-qwen-models` volume attached. Library versions differ by surface in this repo: `pyproject.toml` pins torch 2.13.0, `transformers>=5.5,<5.27`, `peft>=0.19,<0.23`, `trl>=1.9,<1.20` and, on Linux, `vllm>=0.26,<0.35`; the Modal train image pins torch 2.11 and `transformers>=5.5,<5.6`; the eval and serve images pin `vllm>=0.26,<0.29`. Quote the surface you mean.
2. The tokenized corpus is pulled from the public GCS bucket (`tokenized/{run_id}/`) using the stdlib `urllib` JSON API, deliberately not `CloudBucketMount`, because the GCP org policy forbids HMAC service-account keys (`iam.disableServiceAccountKeyCreation`).
3. `unsloth_factory` loads the registry base through Unsloth `FastLanguageModel.from_pretrained` (this run: Qwen3-14B 4-bit NF4) and applies the PEFT adapter with `FastLanguageModel.get_peft_model`; `qlora_trainer.py` runs the variant block with gradient checkpointing and `paged_adamw_8bit`. Non-Unsloth families fall back to TRL plus PEFT plus bitsandbytes with the registry `fallback_quantization`; device memory budgets derive from the registry GPU tier (`DEVICE_MEMORY_BUDGETS`). `UNSLOTH_ENABLED=0` forces that fallback.
4. Every ten steps it logs loss, grad-norm, learning rate and GPU utilisation; checkpoints save every ten steps, last three kept. `eval_strategy="no"` because evaluation is the separate execution-based step in the next section.
5. On completion the adapter uploads to W&B (`model-{key}-{variant}`, type `model_checkpoint`) and lands on the Modal volume at `/models/qlora-output/{variant}-{run}/`. Intermediate checkpoints upload as `checkpoint-{run}-step-{step}` artifacts with run-scoped selection (`_select_checkpoint` picks the current run's `global_step`, never the global max, guarded by a W&B run-id check) and per-run output directories with stale-checkpoint cleanup.

Only `train/loss` is emitted to W&B from the trainer (final `train_loss` and `train_runtime` stay in the run summary); a cost callback folds the Modal GPU rate into `train/cost_usd` and `cost/*`, and `train/gpu_util` comes from the logging callback.

Why these variants: a deliberate one-GPU ablation. `r16/alpha32 at lr 2e-5` (baseline), `r32/alpha64` (more trainable parameters), `r16/alpha32 at lr 5e-5` plus dropout (faster adaptation). `scripts/run_3config_comparison.py` trains them sequentially on the same corpus with `--max-train-samples` for smoke loops, resumable via a state file with W&B reconciliation and `--dry-run` support, so the subsequent eval compares configurations, not data. Resume mid-run: `training/resume.py` resolves a checkpoint three ways (local path, W&B artifact ref, newest `model_checkpoint`); `--resume` continues from the last checkpoint.

Trade-off: capping at 3,000 rows made the three variant comparison affordable (76 steps at the recorded pace) and is why its numbers cannot be quoted as full-corpus numbers. Failure modes: a full 14,833 example epoch nearing the five hour timeout; a W&B upload failure at the end (seen in an earlier log) losing the artifact even though training completed, which is why intermediate checkpoints upload per run as they land.

Prompts are versioned components (`training/prompts/`: `system.j2`, `user.j2`, `chat.j2`) shared with inference (`inference/prompt_builder.py`), so a prompt change between experiments is attributable and auditable rather than a silent confounder. Prompt-parity contract tests pin the system text, snippet caps, few-shot policy and no-think policy across train, eval and serving. The `/no_think` soft switch is inference-only by contract (`NO_THINK_POLICY = "inference_wrapper_only"`); training and eval never inject it. `evaluation.cli run-prompt-ab` runs A/B prompt-template comparisons (`--sample 200`) with the same paired significance machinery.

<p align="center">
  <img src="../assets/media/training-loss-curve.png" width="700" alt="Training loss curve from the recorded champion log" />
  <br/><em>Dated receipt extracted from <code>logs/modal-higher_rank_14b-20260806-030415.log</code>: the capped champion run, 3,000 rows packed to 1,214 examples, 76 steps, 4,708 s, <code>train_loss</code> 0.627, last logged loss 0.5843. Current code sets <code>packing: false</code>; the recorded run packed.</em>
</p>

<p align="center">
  <img src="../assets/media/training.gif" width="700" alt="Modal volumes and trained adapters" />
  <br/><em>Dated receipt: Modal volumes (five in live use: <code>serve-model-cache</code>, <code>eval-repo-cache</code>, <code>eval-test-cache</code>, <code>eval-model-cache</code>, <code>swe-qwen-models</code>) plus GCS bucket, and trained adapters with <code>adapter_model.safetensors</code>, chat template, tokenizer and <code>training_args.bin</code>. The local adapter file is about 490 MB.</em>
</p>

One-command trio:

```bash
model add meta-llama/Llama-3.1-8B-Instruct --name llama-31-8b --context 8192
python -m data_engineering.cli run --run-id expanded-repos
modal run training/modal_train.py::train_qlora --model-name qwen3-14b --variant baseline_14b --run-id expanded-repos
python scripts/run_3config_comparison.py --run-id expanded-repos
```

<p align="center">
  <img src="../assets/media/cli-train.png" width="700" alt="python -m training.qlora_train --help" />
  <br/><em>Dated receipt: the local training CLI help, model, variant, resume and the tiny-model smoke path.</em>
</p>

See [docs/experiments.md](experiments.md) for the full training and experiment loop.

### 3. Evaluation Harness (`evaluation/`)

Responsibility: score a model by running real code. The harness materialises `repo@base_sha` with the per-instance official SWE-bench Docker image, generates a patch with the model, applies it (repair plus three-strategy fallback, method recorded), then executes `FAIL_TO_PASS` and `PASS_TO_PASS` inside the container. Every cell is an `EvalResult` (`evaluation/schema.py`): instance identity, generated patch and how it was applied, per-test outcomes, per-instance F2P and P2P scores (floats from 0.0 to 1.0, partial credit per test), latency and error.

```mermaid
flowchart TB
    A["tier sample, seed 42"] --> B["tiers:<br/>smoke 20, dev 100, final 500, full 5000"]
    B --> C["Materialise repo@base_sha<br/>official image, cached volume"]
    C --> D["Generate patch<br/>per-variant GPU task"]
    D --> E["Repair headers, then apply:<br/>git apply, gnu patch fuzz, unidiff"]
    E --> F["Test: F2P then P2P<br/>30 s per test, 300 s per repo, up to 2 retries"]
    F --> G["Score: apply, resolve, conditional<br/>per-instance partial credit"]
    G --> H["Stats: Wilson CI, McNemar, paired bootstrap"]
    H --> I{"compare floors<br/>15 and 90"}
    I -- pass --> J["W&B champion alias<br/>best effort"]
    I -- fail --> K["stay"]
    style A fill:#f59e0b,color:#1f2937
    style B fill:#f59e0b,color:#1f2937
    style C fill:#f59e0b,color:#1f2937
    style D fill:#f59e0b,color:#1f2937
    style E fill:#f59e0b,color:#1f2937
    style F fill:#f59e0b,color:#1f2937
    style G fill:#f59e0b,color:#1f2937
    style H fill:#f59e0b,color:#1f2937
    style I fill:#ef4444,color:#fff
    style J fill:#10b981,color:#fff
    style K fill:#64748b,color:#fff
```

| Setting | Value | Why |
| ------- | ----- | --- |
| Tier sizes | smoke 20, dev 100, final 500, full 5000 | cost-proportional confidence; seed 42 throughout |
| Deterministic subset | `tier_seed = 42` | comparable runs |
| Concurrency cap | 16 remote calls | 64-way concurrent `.remote()` broke modal 1.5.3's aiohttp; config level, not a CLI flag |
| `max_new_tokens` | 8,192 (all tiers) | 2,048 truncated patches mid-diff |
| Patch application | `_repair_hunk_headers` first, then three strategies, `method_used` recorded | a failed apply is not the same as a wrong patch |
| Timeouts and retries | 30 s per test, 300 s per repo, up to 2 retries (three attempts) | infra flapping never silently flips a score |
| Verify mode | `once_per_repo` | first instance per repo verifies ground truth, the rest skip |
| Resume | `--resume run_id` | do not re-burn GPU mid-run |

Under the hood:

- `evaluation.cli run` fans each `model:variant` out to its own Modal GPU task. Six subcommands: `run`, `run-golden`, `run-swebench`, `run-prompt-ab`, `run-baseline`, `compare`.
- Each instance materialises `repo@base_sha` in the `eval-repo-cache` volume with its official SWE-bench Docker image (per-instance `swebench_image(instance_id)`; instances without a published image fall back to clone and install). The harness applies the test patch to establish the fail state, then the model's patch: `_repair_hunk_headers` fixes miscounted hunks and missing headers up front, then the three-strategy applier (`git apply`, then `gnu patch --batch --fuzz=5 -p1`, then `unidiff`) runs, each attempt post-checked by `_validate_applied`, recording `method_used` (`git_apply`, `gnu_patch_fuzz`, `unidiff_fallback`, `failed`) on every cell.
- `test_runner` executes `FAIL_TO_PASS` then `PASS_TO_PASS` inside the container, 30 seconds per test, 300 seconds per repo, up to two retries. Every cell is an `EvalResult` with partial-credit F2P and P2P.
- Runs resume (`--resume run_id`), persist under `data/eval_results/` with `cost_usd` billing, and stream per-example and aggregate rows to the W&B `swe-qwen` project (`eval-results-{run_id}`, `eval-aggregate-{run_id}`, `eval-per-repo-{run_id}` artifacts; `eval/f2p_rate`, `eval/p2p_rate`, `eval/total_cost_usd`, `eval/cost_per_fix`, per-model latency p50 and p95 scalars; lineage via `use_artifact model-{key}-{variant}:latest`). Langfuse logs one trace per completed eval example, never sampled. Two limits on that trace, stated plainly: its `prompt=` field carries `example.issue_body`, the problem statement, not the rendered prompt the model saw (`evaluation/harness.py`); and serving traces sample successes only (see section 5).
- A `prompt_wrap` parameter (`raw` or `chat`, default `raw`) gives base and LoRA variants identical token prefixes on identical instances, never mixed within a batch. Per-instance prompt SHA-256 fingerprints are logged so the prompt side of any comparison is auditable.

Statistics (`evaluation/stats.py`, stdlib only): Wilson 95% confidence intervals on the binary per-instance resolve statistic (`resolve_count/total`), McNemar's exact two-sided test on discordant pairs, and a paired bootstrap (`seed=42`, code default `n_boot=10_000`, percentile 95% CI; the recorded receipt in `assets/results.txt` says 1,000, which is the receipt's number, not the code default). `compare` re-aggregates on paired instances and reports `F2PMetrics`: rates with 95% Wilson CIs, `apply_rate`, `resolve_rate`, `conditional_resolve_rate`, latency and a per-repo breakdown, plus paired significance in two modes, same-variant (repeat-run variance) and cross-variant (same model, different variants).

`compare` applies the two absolute floors (F2P at least 15%, P2P at least 90%) when revalidating and aliasing a champion in W&B, best effort. The four-condition promotion gate is separate. That gate lives in `promotion/rules.py` `decide()` and runs through `promote.yml` (see section 4). Failure mode: treating a compare alias as a promotion decision overstates what ran; the alias step can also silently skip when W&B or the artifact is unavailable, by design.

Cost is recorded per `EvalRun.cost_usd`: measured inference time at $0.0417 per minute (A100-80GB, about $2.50 per hour) plus estimated test hours at two vCPU times $0.008 per hour. The released 400-result compare is the receipt in `assets/results.txt`.

The released reference run (100 instances per model, seed 42) is reproduced from `assets/results.txt` in [docs/evaluation.md](evaluation.md) and [docs/benchmarks.md](benchmarks.md): base F2P 2.46% and P2P 28.54%; baseline 12.30% and 85.90%; `higher_rank_14b` 17.20% (Wilson 11.1 to 25.8) and **90.10%**; `higher_lr_14b` 14.80% and 87.60%. McNemar p is about 6e-05 for champion against base. The 100 instance sample came from the recorded 2,313 record golden set, with the overlaps documented in section 1.

<p align="center">
  <img src="../assets/media/cli-eval.png" width="700" alt="python -m evaluation.cli --help" />
  <br/><em>Dated receipt: the eval CLI help, six subcommands from <code>run</code> to <code>compare</code>.</em>
</p>

<p align="center">
  <img src="../assets/media/eval-f2p-p2p.png" width="700" alt="Execution-based eval, F2P and P2P with 95% Wilson CIs" />
  <br/><em>Dated receipt from <code>assets/results.txt</code>: <code>evaluation.cli compare --run_ids run_baseline,run_golden</code>, 100 instances per variant, seed 42.</em>
</p>

### 4. Promotion and Registry (`promotion/`)

Responsibility: decide, with a paper trail, whether a challenger replaces the champion. `promotion/` splits the concern: `run.py` orchestrates (candidate resolution, paired evals, deploy handoff), `rules.py` holds the pure criteria in `decide()`, `gate.py` builds the paired snapshot (`PairEval`, `evaluate_pair`), `registry.py` writes the W&B `eval-champion` record, `audit.py` renders the human-readable decision record, and `deploy.py` handles deploy, health check, alias sync and rollback.

```mermaid
flowchart LR
    A["challenger eval<br/>plus champion eval"] --> B["paired compare<br/>McNemar plus bootstrap"]
    B --> C{"four-condition gate<br/>floors 15 and 90, margin, P2P ceiling, CI lower bound"}
    C -- pass --> D["registry record<br/>W&B decision record"]
    C -- fail --> E["rejected, audit trail"]
    style A fill:#f59e0b,color:#1f2937
    style B fill:#ef4444,color:#fff
    style C fill:#ef4444,color:#fff
    style D fill:#10b981,color:#fff
    style E fill:#64748b,color:#fff
```

The four conditions, checked on the same paired sample:

| # | Gate | Exact condition | Threshold source |
| - | ---- | --------------- | ---------------- |
| 1 | Absolute floors | candidate F2P at least 15% and P2P at least 90% | `MIN_F2P_FLOOR` and `MIN_P2P_FLOOR` in `promotion/rules.py`, hardcoded literals, deliberately not env-overridable (ADR-014) |
| 2 | Real margin | candidate F2P at least champion F2P plus 5 points | `PROMOTE_MIN_F2P_GAIN` (env `PROMOTE_MIN_F2P_GAIN`, default 0.05) |
| 3 | No P2P regression | candidate P2P at least champion P2P minus 2 points | `PROMOTE_MAX_P2P_REGRESSION` (env `PROMOTE_MAX_P2P_REGRESSION`, default 0.02) |
| 4 | Significance | paired-bootstrap 95% CI lower bound strictly greater than 0, equality fails | `evaluate_pair` in `promotion/gate.py` |

Equality semantics in `decide()` are exact: margin and ceiling pass at exact equality (strict less-than fails), significance fails at a zero lower bound. Rejection reasons map to the gates: `fatal-flaw` (gate 1 or 2), `regression` (gate 3), `micro-gain` (gate 4). A challenger that clears the margin but not its own confidence interval keeps the incumbent, with the rejection written to the audit trail. Missing aggregate metrics force a `fatal-flaw` reject. The same 15% and 90% literals also govern a different path: `EvalConfig.min_f2p_threshold` and `min_p2p_threshold` drive `comparison.revalidate_champion` and the CI smoke gate, which is what `eval compare` uses. That path is floors only, plus a best-effort W&B alias; it is not this gate.

The champion of record is stored at `gs://swe-qwen-datasets/ci/champion.json` (nine required fields: variant, model_ref, f2p_rate, p2p_rate, dataset_run_id, tier, seed, promoted_at, previous). Readers are `promote.yml` (both jobs, required), `eval.yml` (warn-and-continue; it derives the smoke gate's `--models` from `model_ref`), and `promotion/run.py`. The only writer to GCS is `promote.yml`'s upload step, gated on the deploy step succeeding, not `always()`: a rolled-back deploy must not publish its champion. `registry.py` appends the full decision record to the W&B `eval-champion` collection. Deployment is gated to the `production` environment. The promotion probe also needs `MODAL_WEB_URL` and `MODAL_WEB_TOKEN` (see `.env.example`).

```bash
python -m evaluation.cli compare --run_ids run_baseline,run_golden
gh workflow run promote.yml -f candidate_variant=higher_rank_14b
```

`promote.yml` is dispatch-only and gated by the same `RUN_MODAL_EVAL` variable as eval: with `RUN_MODAL_EVAL=false` it runs the decision path without Modal spend. Its jobs run init-wandb, then decide, then deploy. A rejection emits no deploy outputs, skips deploy, and exits 0: rejection is a successful outcome, not a failure. The champion adapter ships on the Hugging Face Hub with its own model card: `promotion/MODEL_CARD.md` to [`ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b`](https://huggingface.co/ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b).

Failure modes: a challenger evaluated on a different dataset run or tier seed cannot pair with the champion (`evaluate_pair` raises, so the run fails loudly rather than comparing different instance sets); a `RUN_MODAL_EVAL=false` dispatch produces a decision-shaped run with no GPU eval behind it, which the workflow notes in its output.

### 5. Inference Serving (`inference/`)

Responsibility: serve registry models and their LoRA adapters through an OpenAI-compatible API on Modal, swapping adapters per request. Exactly two endpoints:

| Endpoint | Auth | Behaviour |
| -------- | ---- | --------- |
| `POST /v1/chat/completions` | Bearer (`MODAL_SERVE_TOKEN`, `hmac.compare_digest`, read lazily per request, fail-closed) | chat completion, SSE streaming ending in `data: [DONE]` |
| `GET /health` | open | `{status, model, engine}` |

Models resolve as `{key}:{variant}`, `model-{key}-{variant}`, bare `{variant}`, or bare `{key}`. Bare `{key}` resolves to the registry `default_variant`: the champion LoRA, not the bare base, and the base with no adapter only when no default variant is configured. Unknown variant returns 404. An unresolvable adapter for a known variant also returns 404 with `ModelNotFoundError` (`inference/openai_compat.py:172`): the server never silently serves the base model under the requested variant's label. That earlier fallback behaviour is gone from the code and from these docs.

Wire format is OpenAI-compatible (`model_config = {"extra": "ignore"}`); full schemas are in [docs/api.md](api.md):

```json
// POST /v1/chat/completions, Authorization: Bearer $MODAL_SERVE_TOKEN
{ "model": "qwen3-14b:higher_rank_14b", "messages": [{ "role": "user", "content": "Explain QLoRA in one sentence" }],
  "temperature": 0.1, "top_p": 0.95, "max_tokens": 512, "stream": false }
```

Streaming returns SSE `data: {json}` frames with blank lines between them: role chunk, content chunks, final chunk with `finish_reason: "stop"`, then `data: [DONE]`. Chunks are whitespace-delimited segments. `max_tokens` is clamped to a server cap. Errors: `401 {"detail":"invalid or missing bearer token"}` (FastAPI style, not recorded in telemetry), then OpenAI envelopes for 422 `invalid_request_error`, 404 `model_not_found`, and 500 `server_error`.

Under the hood:

1. Auth first. Every completion checks the Bearer token against `MODAL_SERVE_TOKEN` with `hmac.compare_digest`, fail-closed. `/health` stays open. Per-request order: auth, pydantic validation (422), model resolution (404), engine call.
2. Model resolution (`openai_compat.resolve_engine_model`): bare `{key}` to `default_variant`; `{key}:{variant}`, `model-{key}-{variant}` and bare `{variant}` (when registered) to that variant; anything else, and any known variant whose adapter cannot be resolved, to `ModelNotFoundError`.
3. `VLLMEngine` (`SERVING_STUB=0`) holds a process-singleton engine cache keyed by engine model id: one process on the resolved base (for `qwen3-14b`, AWQ int4 `Qwen/Qwen3-14B-AWQ`) with `enable_lora=True`, `max_lora_rank=64`, gpu utilisation 0.85, 16 max sequences, `max_model_len` from the registry context (32,768), and a per-request `LoRARequest` with a fixed int id of 1. The first request for a variant resolves the adapter (local `models/checkpoints/{variant}` first, then the W&B artifact `model-{key}-{variant}:latest`) and caches it on the `serve-model-cache` volume. The local adapter file is about 490 MB. Unknown base model fails loud with `KeyError`. The serve image pins `vllm>=0.26,<0.29` (`inference/modal_serve.py`), which is narrower than the `pyproject.toml` Linux pin (`vllm>=0.26,<0.35`); quote the surface you mean.
4. Prompt assembly differs by model type. LoRA models are conditioned on the raw `### Response` continuation with the `no_think` soft switch when the registry flags it (first occurrence only); the base model gets the full chat template, with `enable_thinking=False` only for flagged models. `/no_think` is never inserted by training or eval (contract `NO_THINK_POLICY = "inference_wrapper_only"`).
5. GPU selection at Modal import: `SERVING_GPU` in the environment wins verbatim, otherwise the serving model's registry `gpu_mapping` tier maps to a spec (A100-80GB for `qwen3-14b`). CD substitutes `vars.SERVING_GPU`, defaulting to `A10G:1`, so the deployed spec can differ from the registry default. Resolution never raises at import; a missing tier falls back to `A10G:1`.
6. The `/health` `model` field reports `config.serving_hf_id`. For a plain-base model with no pre-quantised serving base that field is the empty string, so clients must not treat an empty health model as an error and must not expect the registry `hf_id` there.
7. Telemetry: a `RequestRecord` (timestamp, model, stream flag, time to first byte, latency, output tokens, error, error type, status) goes to the observability layer on every recorded request; 401s are not recorded. Langfuse tracing is sampled successes only: `_record_and_trace` in `inference/serve.py` returns immediately when `rec.error` is set, so errors are recorded as metrics but are not traced. Successful requests are traced at `telemetry_trace_sample_rate` (default 0.1) through a bounded queue (`maxlen=500`) drained by the flush loop. Docs that claimed every error was traced were wrong; the code samples successes and traces no errors.
8. `StubEngine` (default, deterministic local dev; flip with `SERVING_STUB=0`) echoes `stub[{lora_name or "base"}]: ...` so the full API path (auth, resolution, streaming, telemetry) is testable without a GPU.

<p align="center">
  <img src="../assets/media/modal-qwen-server.png" alt="Modal serving console, August 2026" width="700"/>
  <br/><em>Recorded August 2026 Modal console receipt for <code>swe-qwen-serving</code>. The class was then named <code>QwenServer</code>; the code now uses <code>ModelServer</code> (see above).</em>
</p>

<p align="center">
  <img src="../assets/media/serve-demo.png" width="700" alt="Live uvicorn serve, health, chat and error handling" />
  <br/><em>Dated receipt: <code>/health</code> on the stub engine, a real completion id, a 401 without a bearer token, and a <code>model_not_found</code> envelope. Screenshot receipts show the run that produced them, not current adapter sizes or timings.</em>
</p>

<p align="center">
  <img src="../assets/media/inference-demo.png" width="700" alt="SSE streaming demo" />
  <br/><em>Dated receipt: the streaming path, SSE <code>data:</code> events terminating in <code>[DONE]</code>.</em>
</p>

Measured serving performance (250-request benchmark, [docs/planning/SERVING-BENCHMARK-REPORT.md](planning/SERVING-BENCHMARK-REPORT.md)): warm p50 time to first byte about 4.9 seconds at concurrency 1, cold start about 140 to 150 seconds, throughput scaling to 8-way concurrency (about 227 tokens per second aggregate) and flattening at 16; aggregate time-to-first-byte p50 14.4 seconds across the ramp including cold starts. SLO targets sit above the measured warm path (`observability/slo.py`).

### 6. Observability (`observability/`)

Responsibility: every layer emits structured, registered metrics to W&B, per-call traces to Langfuse where that is wanted, and the dashboards that visualise both are versioned in this repo.

- W&B runs in two projects: `swe-qwen-data` (pipeline artifacts from raw to tokenized, per-stage `manifest.json`, `dataset_card.md`) and `swe-qwen` (training runs with loss curves, eval runs with per-example rows, aggregates and `cost_usd`, and the `eval-champion` registry collection).
- Langfuse: evaluation traces one trace per completed example (issue body as the prompt field, generated patch, latency, scores; see section 3 for the prompt-field limit). Serving traces sampled successes only, at `telemetry_trace_sample_rate` (default 0.1); errors are not traced (`inference/serve.py:276`). Training has no Langfuse path. Every SDK call is wrapped, so Langfuse cannot break eval or serving.
- Structured logs: `configure_logging()` emits JSON lines to stdout (Modal container logs). Every inference request is a `RequestRecord`, so latency regressions are queryable rather than anecdotal.
- Dashboards as code: `scripts/build_dashboards.py` and `scripts/seed_dashboards.py` (`wandb-workspaces`) keep the W&B layout in git: 26 panels across four workspaces (Training 5, Evaluation 6, Serving 8, Infrastructure and Cost 7), fed from a `METRIC_REGISTRY` of 49 keys in eight domains (serve 11, sweep 9, train 7, eval 7, cost 3, data 4, deploy 2, promote 6). A pure-AST contract test enforces that every emitted key is registered. `docs/observability/architecture.md` and `docs/observability/dashboards.md` document the layout. Eval hierarchical latency keys are accepted from three segments up (`_MIN_EVAL_SEGMENTS = 3` in `observability/metrics.py`), not four.
- Cost: `observability/cost.py` folds Modal and GCS spend into each `EvalRun.cost_usd` (GPU rate table in `config/observability.yaml`; `OBSERVABILITY_RATE_PER_HOUR` overrides).
- SLOs: `observability/slo.py` carries `SLO_TARGETS` (time to first byte p50 at most 25,000 ms, cold start at most 180 seconds, set with headroom above measurement), a 99% error budget, and burn-rate alerting (warn at 1x, page at 5x).

<p align="center">
  <img src="../assets/media/langfuse.png" alt="Langfuse trace" width="700"/>
  <br/><em>Dated receipt: one Langfuse request traced end to end. Serving traces sampled successes only; errors are recorded as metrics and are not traced.</em>
</p>

<p align="center">
  <img src="../assets/media/wandb-dashboards.webp" alt="W&B dashboards as code" width="700"/>
  <br/><em>Dated receipt: W&B workspaces built from <code>scripts/build_dashboards.py</code> and <code>scripts/seed_dashboards.py</code> (<code>wandb-workspaces</code>), so the layout lives in git rather than a browser tab.</em>
</p>

## Testing Strategy

Receipt dated 2026-12-09, from a full local run of the offline suite:

| Layer | Tooling | Receipt |
| ----- | ------- | ------- |
| Unit and integration | pytest, 72 test files | **1,886 passed**, 2 skipped, 1 deselected, 1,889 collected, 214.82 s |
| Lint and format | ruff | format clean across the 160 files in CI scope |
| Type checking | mypy | clean across 77 files in CI scope |
| Coverage | pytest-cov, branch coverage | gate at 90 (`--cov-fail-under=90` in `ci.yml:81`, `fail_under = 90` in `pyproject.toml`) |
| Model regression | `eval.yml` smoke gate | 20-instance F2P against the stored baseline, tolerance 0.05, PRs read and main writes |

Contract tests:

- `tests/test_contract_config.py`: tokenize length at or under the trainer window (capped by registry context), `packing=False` on the pre-tokenized path, `save_steps` below total steps.
- `tests/test_contract_determinism.py`: `stratified_split` reproducible; split seed pinned at 42 (run-id derived only under `run_id_override`).
- `tests/test_contract_prompt_parity.py` and `tests/test_prompt_parity.py`: the train builder matches the eval builder (system text, snippet caps of 20 context files, 10 test files and five files by 150 lines, few-shot policy, and the `NO_THINK_POLICY = "inference_wrapper_only"` contract).
- `tests/observability/test_telemetry_contract.py`: a pure-AST walk asserting every `wandb.log` and `log_metrics` dict literal uses a registered `METRIC_REGISTRY` key.

<p align="center">
  <img src="../assets/media/quality-gates.png" width="700" alt="quality gates receipt" />
  <br/><em>Current receipt dated 2026-12-09: <code>ruff check</code>, <code>ruff format --check</code> (160 files), <code>mypy</code> (77 files) and pytest (1,886 passed, 2 skipped, 1 deselected in 214.82 s), matching the table above.</em>
</p>

Run locally:

```bash
uv sync --extra dev
ruff check data_engineering/ training/ tests/ evaluation/ inference/ observability/ scripts/ promotion/ registry/
ruff format --check data_engineering/ training/ tests/ evaluation/ inference/ observability/ scripts/ promotion/ registry/
mypy data_engineering/ training/ evaluation/ inference/ observability/ scripts/ promotion/ registry/
pytest -m "not requires_credentials"
```

---

## Infrastructure (Terraform)

```text
infra/terraform/                  GCS remote state (swe-qwen-terraform-state)
  providers.tf, main.tf, variables.tf, outputs.tf, terraform.tfvars.example (tfvars gitignored)
  modules/storage/                buckets, lifecycle, IAM
  modules/iam/                    WIF pool and provider, service accounts, secrets, Artifact Registry
```

Terraform here is two modules (`storage` and `iam`), 45 resource blocks, and 13 GCP APIs auto-enabled through `google_project_service`. Bucket naming, lifecycle and IAM are parameterised (`dataset_bucket_name`, `model_bucket_name`, `enable_workload_identity=true`). Both buckets are versioned with tiered lifecycle rules (dataset to Nearline at 90 days, Coldline at 365 days, delete after 365 days and more than three newer versions; models on a 30, 180 and 730 day ladder).

Workload Identity Federation serves GitHub Actions (OIDC pool and provider with an `attribute_condition` pinning repository owner and name); no service-account keys are allowed by org policy. The `iam` module declares three service accounts (Modal runner, GitHub Actions, Cloud Build), three Secret Manager secrets, an Artifact Registry repository, and the project IAM grants. In the `dev` environment those secrets carry placeholder versions (`dev-modal-token-placeholder` and equivalents) so `terraform apply` succeeds; real values are set in Secret Manager, not in Terraform. Posture note: in `dev` the dataset bucket grants `roles/storage.objectViewer` to `allUsers` (public read), which is what lets Modal pull tokenized corpora and the eval harness pull golden data with zero credentials. The org policy forbids the alternative (HMAC keys).

Modal volumes in live use, five of them: `serve-model-cache` (serving adapters), `eval-repo-cache` and `eval-test-cache` (eval materialisation), `eval-model-cache` (eval model cache), and `swe-qwen-models` (training outputs). There is no sixth volume.

---

## CI and CD Pipeline

Five GitHub Actions workflows plus Dependabot:

| Workflow | Jobs | Gating and key config |
| -------- | ---- | --------------------- |
| `ci.yml` | lint, typecheck, tests, terraform validate | runs on push and PR to main and develop; `paths-ignore` covers `**.md` and `docs/**`, so doc-only changes skip CI. Ruff and mypy run over the CI directory list; pytest runs `-n auto` with `--cov-fail-under=90`; concurrency cancels in progress |
| `cd.yml` | terraform plan, apply, Modal deploy | plan runs on PRs but only with `vars.ENABLE_TF_PLAN == 'true'` (and never for dependabot). Apply and deploy run only when `vars.GCP_DEPLOY_ENABLED == 'true'` and the event is not a pull request. Environment `production`. `SERVING_GPU` is substituted from `vars.SERVING_GPU`, default `A10G:1`; deploy telemetry is best-effort and never fails a deploy |
| `eval.yml` | SWE-bench smoke gate | 20-instance F2P against the stored baseline, `--models` derived from `champion.json` `model_ref`, three-way failure (drop over 5%, below the 15% floor, or a missing baseline key); PRs read the baseline and main writes it. With `RUN_MODAL_EVAL=false` the workflow validates Modal credentials only and produces no baseline; dependabot runs are skipped entirely |
| `promote.yml` | champion and challenger promotion | dispatch-only (`workflow_dispatch`), gated by `RUN_MODAL_EVAL` the same way. Paired dev eval (100 instances), then the four-condition gate in `promotion/rules.py`. Only a successful deploy publishes `champion.json` |
| `codeql.yml` | security analysis | Python and GitHub Actions, SHA-pinned actions. The `security-extended` suite runs on the weekly Monday schedule; the default suite runs on PR and push |
| Dependabot | weekly, Mondays 09:00 Europe/London | pip (deliberately not uv) and github-actions, grouped minor and patch, with hard ignores for torch (the vllm pin lock) and transformers at least 5.15 (removed `warmup_ratio`) |

<p align="center">
  <img src="../assets/media/ci.png" alt="ci.yml run" width="700"/>
  <br/><em>The top of a <code>ci.yml</code> run page (August 2026).</em>
</p>
<p align="center">
  <img src="../assets/media/eval.png" alt="eval.yml run" width="700"/>
  <br/><em>An <code>eval.yml</code> run page whose annotations show the <code>RUN_MODAL_EVAL=false</code> credential-check path, not a GPU smoke run.</em>
</p>
<p align="center">
  <img src="../assets/media/cd-deploy.png" alt="cd.yml run" width="700"/>
  <br/><em>A historical successful <code>cd.yml</code> run (PR #9, August 2026).</em>
</p>
<p align="center">
  <img src="../assets/media/promote.png" alt="promote.yml run" width="700"/>
  <br/><em>The <code>promote.yml</code> run #1 page (August 2026); its annotations include Node deprecation warnings and a note that no promotion artifacts were uploaded.</em>
</p>

---

## Security Model

| Layer | Mechanism |
| ----- | --------- |
| Cloud auth | GCP Workload Identity Federation (OIDC, short-lived tokens, repository-pinned attribute condition); org policy blocks service-account keys |
| Machine access | Modal Secrets (`wandb-secret`, `hf-secret`, `serve-token`) |
| API auth | Bearer token, constant-time compare, fail-closed, 401 on missing or invalid; 401s are never recorded in telemetry |
| Inference isolation | private Modal net, per-request LoRA, no static credentials |
| Data | public-read dataset bucket in `dev` (credential-free pulls for Modal and eval), private by default elsewhere; VPC Service Controls ready |
| CI secrets | GitHub Secrets (WIF provider, GCP ids, Modal tokens, W&B key, HF token, serve token, Codecov token) |
| Supply chain | CodeQL (Python and Actions) with the `security-extended` suite weekly; Dependabot with curated ignore rules; SHA-pinned third-party actions |

Failure mode to keep in view: the public-read `dev` bucket is a deliberate, documented posture forced by the HMAC key ban. Anything placed in it is world-readable, so secrets must never go there; production access moves to signed URLs or WIF-authorised access.
