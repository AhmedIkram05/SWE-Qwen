# Dataset Engineering Guide

How SWE-Qwen turns raw SWE-bench JSONL into a clean, repo-stratified, tokenized training corpus, with the record schema, per-stage quality gates, and aggregate numbers from a real run. Code of truth: `data_engineering/` (one module per stage, orchestrated by `data_engineering/run_pipeline.py`; CLI `python -m data_engineering.cli`, console script `data-pipeline`, subcommands `run`, `tokenize` and `config`), schema in `data_engineering/schema.py`.

A real run, end to end (run id `expanded-repos`, as recorded in `assets/data-eng.txt` and the pipeline log it preserves):

| Stage | In | Out | Notes |
| ----- | -- | --- | ----- |
| Ingest | none | 20,477 | SWE-bench raw records, 46 repos. By `source_split`: train 17,657, test 2,127, verified 468, dev 225. Version pinned `2025-04-29`, train filtered to 80 Python repos |
| Validate | 20,477 | 20,470 (7 errors) | Schema and patch-shape checks |
| Clean | 20,470 | 17,456 | 1,212 non-Python, 1,149 oversize patches, 12 binary, 726 duplicates (468 exact plus 258 content). Per-gate counts overlap, so they do not sum to the 3,014 removed |
| Split | 17,456 | 15,011 / 1,556 / 889 | By repo to one split each, seed 42 |
| Golden | none | 2,313 recorded | Sourced by SWE-bench provenance (verified, test, dev). Overlaps the splits by `issue_id`: train 671, val 1,418, test 224. See the golden section |
| Tokenize | 15,011 / 1,556 / 889 / 2,313 | 14,833 / 1,550 / 885 / 2,304 | Qwen3-14B tokenizer. The recorded run tokenized at length 8,192 and dropped over-length records (178, 6, 4 and 9 per split) |

Artifacts: W&B `swe-qwen-data` (`dataset-raw:v8`, `validated:v8`, `cleaned:v8`, `train:v23`, `val:v18`, `test:v14`, `golden:v23`, `validation_errors:v2`) plus GCS `gs://swe-qwen-datasets/datasets/<run_id>/`.

---

## 1. Record Schema

Every stage operates on the canonical `IssueRecord` (Pydantic, `data_engineering/schema.py`):

| Field | Type | Description |
| ----- | ---- | ----------- |
| `issue_id` | `str` | Stable identifier (SWE-bench `instance_id`-style) |
| `repo` | `str` | Repository (for example `django/django`) |
| `pr_number` | `str` | Linked PR, when available |
| `issue_body` | `str` | Problem statement, validated non-empty |
| `patch_diff` | `str` | Gold unified diff, validated shape: must parse via `unidiff.PatchSet` or match `---`, `+++` and `@@` headers |
| `parsed_hunks` | `list[ParsedHunk]` | Parsed hunks: `{file, old_start, old_lines, new_start, new_lines, diff_lines}` |
| `test_results` | `TestResults` | Final-state test outcomes: `{passed[], failed[], errored[]}` |
| `pr_title`, `pr_description` | `str` | PR metadata (context) |
| `commit_messages` | `list[str]` | Commit narrative |
| `files_changed`, `test_files_changed` | `list[str]` | File lists for filtering |
| `issue_labels` | `list[str]` | Labels (topic signals) |
| `repo_domain` | `str` | Domain tag (for example `web`, `data`) |
| `metadata` | `dict` | Reserved: verified flag, base and head SHAs, SWE-bench origin including `source_split` |

Two `field_validator`s hard-gate every record at ingestion: `patch_diff` must look like a unified diff (unidiff parse first, regex fallback), and `issue_body` must be non-empty.

Validation errors are captured, not dropped silently. `ValidationError{record_id, field, error, raw_value}` records feed the `validation_errors` artifact for auditing. The recorded run produced seven.

---

## 2. Pipeline Stages

```mermaid
flowchart LR
    IN["ingest.py<br/>4 HF splits, 20,477 records"] --> V["validate.py<br/>schema plus shape"]
    V --> C["clean.py<br/>quality gates"]
    C --> S["split.py<br/>by-repo train/val/test"]
    S --> G["golden.py<br/>see golden section"]
    G --> A["version.py<br/>W&B artifacts"]
    A --> AR["archive.py<br/>GCS"]
    AR --> CD["card.py<br/>dataset_card.md"]
    CD --> T["tokenize.py<br/>HF tokenizer, last"]
    V -.-> VE["validation_errors<br/>audit artifact"]
    classDef p fill:#3b82f6,color:#fff,stroke:#1e40af
    classDef o fill:#10b981,color:#fff,stroke:#065f46
    class IN,V,C,S,G,A,AR,CD,T p
    class VE o
```

The pipeline runs nine stages in order: `ingest`, then optional BigQuery repo-stat enrichment, then `validate`, `clean`, `split`, then optional synthetic augmentation (train split only), then `golden`, `version` (W&B artifacts), `archive` (GCS), `card` (`dataset_card.md`), and `tokenize`. Tokenize is last. Every earlier stage emits JSONL; only `tokenize` produces model-ready tensors.

### 2.1 Ingest, `swebench_ingest.py`

Loads four Hugging Face datasets: `SWE-bench/SWE-bench_Verified` (test split), `SWE-bench/SWE-bench` (test), `SWE-bench/SWE-bench` (dev), and `SWE-bench/SWE-bench` (train, filtered to the 80 Python repos in `SWE_BENCH_PYTHON_REPOS`). The dataset version is pinned to `2025-04-29` and cached under `data/swe_bench/`. Every example is normalised into an `IssueRecord` and carries over SWE-bench provenance in `metadata` (base and head SHAs, `fail_to_pass`, `pass_to_pass`, `is_verified`, and `source_split`), so evaluation can later re-validate against ground truth. A `repo` to `repo_domain` map tags each record (`data-ml`, `web-api`, `utils`, `testing`). Loading is sequential, with no parallel workers.

Recorded ingest (`assets/data-eng.txt`): 20,477 records across 46 repos, with `source_split` train 17,657, test 2,127, verified 468 and dev 225. Examples with empty patches are skipped during ingest (469 in the recorded log) before the 20,477 count.

### 2.2 Validate, `validate.py`

Per record: Pydantic model validation (both field validators above) plus structural checks. The goal is triage, not judgement: malformed records are isolated with their errors so the rest of the corpus is not poisoned. Recorded outcome: 20,470 valid, 7 errors.

### 2.3 Clean, `clean.py`

The quality gate. Every record that survives is trainable. Six named gates, removals counted in `CleanStats`:

| Gate | Count (recorded run) | Rationale |
| ---- | -------------------- | --------- |
| `no_test_files` | 0 removed | `test_files_changed` empty, no test surface to verify a fix. A warning-only gate for non-verified records (see below) |
| `patch_too_large` | 1,149 | Patch exceeds `--max-patch-lines` (500). Degenerate mega-commits dominate the context window |
| `binary` | 12 | A diff line starts `Binary file`, untrainable |
| `non_python` | 1,212 | Python-file ratio in `files_changed` under 0.5. The repo domain is Python SWE |
| `empty_body` | 0 removed | No problem statement, no supervision |
| `no_f2p_signal` | 0 removed | No fix, close or resolve keyword in `commit_messages` plus `pr_description`, and no `metadata.has_test_patch`. A warning-only gate for non-verified records |
| Duplicates | 726 | Exact `(repo, issue_id, pr_number)` tuple (468) or identical SHA256 content hash of `patch_diff` (258) |
| Total removed | 3,014 | 20,470 to 17,456 |

Per-gate counts are recorded independently and can overlap: a record removed for two reasons counts under both gates, so they do not sum to the total.

Conditional demotion: records without SWE-bench verified provenance (`metadata.is_verified` false, for example the train split) keep `no_test_files` and `no_f2p_signal` as warnings instead of removal reasons. They are retained for training while verified eval data stays high-quality. The other four gates stay hard for every record.

Failure modes: a cleaner rule change can silently drop a whole class of records, which is why `--resume-from cleaned` exists to re-run downstream stages without re-cleaning; and the demotion rule means non-verified records with no test surface reach training, carrying weaker supervision than verified records.

### 2.4 Split, `split.py`

Splits by repository (not by record) into train, val and test at the configured ratios (default 80/10/10, strict `SplitRatios`):

- Each repo is assigned to exactly one split, so records of the same repo never land on both sides of any boundary. Val and test therefore measure cross-repo generalisation, not in-distribution recall. This isolation holds for the three pipeline splits themselves.
- Seed 42 is pinned (`DEFAULT_SPLIT_SEED` in `data_engineering/split.py`) so the same corpus always splits identically. A run-id derived seed is used only when `run_id_override` is set, because a fresh uuid per run would reshuffle the split on every re-run.
- Recorded outcome: train 15,011, val 1,556, test 889 (17,456 cleaned records).

### 2.5 Optional augmentation and enrichment

Two opt-in flags, both applied to the train split only, after splitting:

- `--augment-codecontests`: Python solutions from `deepmind/code_contests` turned into synthetic `IssueRecord`s (repo `synthetic/codecontests`, stub to solution unified diffs).
- `--augment-codealpaca`: `sahil2801/CodeAlpaca-20k`, keyword-filtered (repo `synthetic/codealpaca`).

`--bigquery` (separate flag, runs right after ingest) enriches `metadata` with repo stats from `bigquery-public-data.github_repos.sample_repos`, cached to `bigquery_repo_stats.json`.

### 2.6 Golden, `golden.py`

The recorded golden set was neither carved from the test split nor held out from training. Current code behaves differently again, as the next two paragraphs set out.

What the recorded run produced. The recorded `golden.jsonl` holds 2,313 records from 16 repos, sourced by SWE-bench provenance from the verified, test and dev source splits (`source_split` in `golden.py` terminology: `"verified+test+dev"`). By `issue_id` it overlaps the recorded pipeline splits: 671 records also appear in train, 1,418 in val and 224 in test. So the recorded golden set was not held out, and eval numbers measured on it (the released 100-instance comparison) share instances with the training data. Nobody should quote that artifact as leakage-free.

What current code does. `DataPipelineConfig.golden_source_split` defaults to `"test"` (`data_engineering/config.py:72`). Extraction (`data_engineering/split.py::extract_golden`) then runs over the repo-stratified test split only (889 records in the recorded corpus), applying the F2P keyword proxy: `test_files_changed` non-empty and fix, close or resolve keywords in `commit_messages` or `pr_description`. `_check_golden_isolation` raises `RuntimeError` if any golden repo falls outside the test repos or overlaps the train repos. The explicit opt-in `source_split="all"` keeps a log-only warning instead of raising, and logs a data leakage risk warning upstream. A third mode, `"verified+test+dev"`, filters the test split by provenance and skips the keyword heuristic; it still never sources from train or val.

Consequence, stated plainly: current code cannot reproduce the recorded artifact. A default run today builds a smaller test-split golden set and refuses the recorded one's shape. Reproducing the recorded 2,313 records means setting `golden_source_split` to the provenance mode and accepting the overlaps, or restoring the recorded file from GCS or W&B. Output shape is `GoldenSet{records, f2p_verified_count, source_split}` with a fixed `run_id` convention (immutable once evaluated, so compare results stay comparable). Minimum size defaults to 100 (`min_golden_examples`); falling below it logs a warning, it does not fail.

### 2.7 Tokenize, `tokenize.py`

Converts the splits to model-ready sequences:

```bash
python -m data_engineering.cli tokenize \
  --run-id <id> --model-name qwen3-14b --max-seq-length 8192
```

| Setting | Value | Why |
| ------- | ----- | --- |
| Tokenizer | Registry model tokenizer (`AutoTokenizer`, `trust_remote_code`) | Same tokenizer as the base and fine-tune, so no id drift |
| `max_length` | The trainer's effective window capped by registry context. Default 4,096 for `qwen3-14b` via the matching trainer variant; the recorded run passed 8,192 | Tokenize at or under the training window so nothing is truncated by the trainer |
| Labels | `[-100] * prompt_len + input_ids[prompt_len:]` | Loss computed on the completion only |
| Over-length records | Dropped, never truncated | Truncation would corrupt the prompt and completion boundary. The recorded run dropped 178 train, 6 val, 4 test and 9 golden |
| Prompt parity | `inference.prompt_builder.render_system_and_user` | Byte-identical prompts at train and inference time (context files capped at 20, test files at 10, snippets five files by 150 lines) |
| Output | `data/{run_id}_tokenized/`, a Hugging Face `DatasetDict` saved via `save_to_disk` (arrow shards plus `dataset_dict.json`), splits train, val, test and golden; mirrored to GCS under `tokenized/{run_id}/` | Consumed directly by training |

Recorded outcome: 14,833 / 1,550 / 885 / 2,304. `DATA_PIPELINE_TOKENIZE_MODEL` overrides the tokenizer model for tokenization only; the config resolves it through the registry and raises on an unknown key rather than falling back silently.

Packing is not a tokenize-side concern. The trainer forces `packing=False`; see the experiments guide.

Failure mode: tokenizing above the trainer window (a hand-set `--tokenize-max-length` over the variant window) produces shards the trainer then has to handle, and dropping is silent apart from the logged per-split counts. Keep the two lengths aligned; the contract test pins the default alignment.

---

## 3. Quality Criteria (Definition of Done for a Record)

1. Schema: validates as `IssueRecord` (both validators pass).
2. Patch: plausible unified diff, at most 500 patch lines, no binary content.
3. Scope: Python repository, problem statement present.
4. Signal: has a failing-to-passing test pair (a verifiable fix), or is carried as golden.
5. Uniqueness: no kept record shares its exact `(repo, issue_id, pr_number)` key, nor the same SHA256 content hash of `patch_diff`.
6. Split isolation: its repo belongs to one pipeline split only (train, val or test). The recorded golden artifact is the documented exception: it overlaps all three splits by `issue_id`, as detailed in section 2.6.
7. Auditability: any failure produced a `ValidationError` with record id, field and reason.

---

## 4. Reproducibility and Versioning

```bash
python -m data_engineering.cli run \
  --run-id expanded-repos \
  --tokenize-model qwen3-14b --tokenize-max-length 8192

python -m data_engineering.cli run --run-id expanded-repos --resume-from cleaned --stages split,golden,tokenize

python -m data_engineering.cli config
```

- Every stage writes versioned W&B artifacts and mirrors stage JSONL plus lineage files to GCS (`datasets/<run_id>/swebench/<stage>.jsonl` plus `manifest.json` plus `dataset_card.md`, plus `tokenized/<run_id>/` for the tokenized shards). Per-stage streaming checkpoints also mirror to GCS during the run.
- `_build_manifest` writes a lineage `manifest.json`: `{run_id, source, git_sha, generated_at, stages: {name: {records, bytes, sha256}} for all eight JSONL stages, effective config}`. Its SHA256 becomes `manifest_hash` on `PipelineResult`, so any change to the corpus, the config or the code moves it. `card.py` then generates `dataset_card.md` from the run's own stats (per-stage counts, repos, quality gates).
- `PipelineResult` records `run_id`, `manifest_hash`, per-repo `RepoResult` counters, `gcs_paths`, `wandb_artifacts` and `tokenized_paths`: the full lineage of a run in one object.
- `--stages` and `--resume-from` make partial re-runs cheap. Resume after a flick of a cleaner rule costs one stage, not 20,477 records.

---

## 5. Storage Layout

```text
gs://swe-qwen-datasets/
  datasets/<run_id>/
    swebench/
      raw.jsonl, validated.jsonl, cleaned.jsonl
      train.jsonl, val.jsonl, test.jsonl, golden.jsonl
      validation_errors.jsonl
    manifest.json
    dataset_card.md
  tokenized/<run_id>/
  dataset/
```

W&B `swe-qwen-data` artifacts for the recorded run: `dataset-raw:v8`, `validated:v8`, `cleaned:v8`, `train:v23`, `val:v18`, `test:v14`, `golden:v23`, `validation_errors:v2`.

Per-stage streaming checkpoints mirror to GCS during the run, which is what makes `--resume-from` cheap after an interruption.

Note on public read: the GCP org enforces `iam.disableServiceAccountKeyCreation`, which blocks HMAC keys for private-bucket access from Modal. Dev relies on public-read buckets. Production swaps to signed URLs or WIF-authorised access. Anything placed in the dev bucket is world-readable, so nothing secret belongs there.
