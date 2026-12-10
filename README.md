# SWE-Qwen

> I fine-tuned Qwen3-14B with QLoRA and measured the result by running real coding tests inside SWE-bench Docker images. On a golden sample of **100** instances, my champion adapter `higher_rank_14b` resolves **17.20%** of fail-to-pass tests against **2.46%** for the base model, a **7.0x** gain from an execution-based evaluation (n=100). My scale-to-zero Modal serving endpoint speaks the OpenAI API, and the champion adapter is published on the Hugging Face Hub.
>
> The platform around that result is where I spent most of the work. I built a model registry where `model add <hf_id>` wires **any** Hugging Face causal LM into training, evaluation and serving with one command and no code edits. Terraform on Google Cloud provisions the buckets and identity, Modal runs training, evaluation and serving, Weights & Biases tracks every run, and GitHub Actions gates the tests and the champion promotion. The published adapter is [`ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b`](https://huggingface.co/ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b).

<p align="center">
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?style=for-the-badge&labelColor=000000&logo=python"></a>
<a href="https://docs.python.org/3/library/asyncio.html"><img src="https://img.shields.io/badge/asyncio-3776AB?style=for-the-badge&labelColor=000000&logo=python"></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.13.0-EE4C2C?style=for-the-badge&labelColor=000000&logo=pytorch"></a>
<a href="https://huggingface.co/docs/transformers/index"><img src="https://img.shields.io/badge/Transformers-%3E%3D5.5%2C%3C5.27-FFD21E?style=for-the-badge&labelColor=000000&logo=huggingface"></a>
<a href="https://github.com/artidoro/qlora"><img src="https://img.shields.io/badge/QLoRA-8B5CF6?style=for-the-badge&labelColor=000000"></a>
<a href="https://github.com/unslothai/unsloth"><img src="https://img.shields.io/badge/Unsloth-FF6B6B?style=for-the-badge&labelColor=000000"></a>
<a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&labelColor=000000&logo=fastapi"></a>
<a href="https://jinja.palletsprojects.com/"><img src="https://img.shields.io/badge/Jinja2-B41717?style=for-the-badge&labelColor=000000"></a>
<a href="https://modal.com/"><img src="https://img.shields.io/badge/Modal-007FFF?style=for-the-badge&labelColor=000000"></a>
<a href="https://docs.vllm.ai/"><img src="https://img.shields.io/badge/vLLM-5A67D8?style=for-the-badge&labelColor=000000"></a>
<a href="https://qwen.ai/"><img src="https://img.shields.io/badge/Qwen3-7C3AED?style=for-the-badge&labelColor=000000"></a>
<a href="https://www.terraform.io/"><img src="https://img.shields.io/badge/Terraform-844EBA?style=for-the-badge&labelColor=000000&logo=terraform"></a>
<a href="https://cloud.google.com/"><img src="https://img.shields.io/badge/Google_Cloud-4285F4?style=for-the-badge&labelColor=000000&logo=googlecloud"></a>
<a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&labelColor=000000&logo=docker"></a>
<a href="https://wandb.ai/"><img src="https://img.shields.io/badge/Weights_%26_Biases-FFBE00?style=for-the-badge&labelColor=000000&logo=weightsandbiases"></a>
<a href="https://github.com/features/actions"><img src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&labelColor=000000&logo=githubactions"></a>
<a href="https://huggingface.co/"><img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&labelColor=000000&logo=huggingface"></a>
<a href="https://langfuse.com/"><img src="https://img.shields.io/badge/Langfuse-BB8FF7?style=for-the-badge&labelColor=000000"></a>
<a href="https://docs.pytest.org/"><img src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&labelColor=000000&logo=pytest"></a>
</p>

<p align="center">
  <a href="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/ci.yml"><img src="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/cd.yml"><img src="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/cd.yml/badge.svg" /></a>
  <a href="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/eval.yml"><img src="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/eval.yml/badge.svg" /></a>
  <a href="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/promote.yml"><img src="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/promote.yml/badge.svg" /></a>
  <a href="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/codeql.yml"><img src="https://github.com/AhmedIkram05/SWE-Qwen/actions/workflows/codeql.yml/badge.svg" /></a>
  <a href="https://codecov.io/gh/AhmedIkram05/SWE-Qwen"><img src="https://img.shields.io/codecov/c/github/AhmedIkram05/SWE-Qwen" /></a>
</p>
<p align="center">
  <img src="assets/media/data-pipeline-volume.png" width="700" alt="One data-pipeline run · 20,477 issues in, tokenized out" />
  <br/>
  <em>One recorded data-pipeline run: 20,477 raw SWE-bench records, 17,456 after cleaning, a 15,011 / 1,556 / 889 train, val and test split, a recorded golden set of 2,313 records, and 14,833 tokenized training examples.</em>
</p>

## Contents

- [How It Fits Together](#how-it-fits-together)
- [Every Piece, in One Line](#every-piece-in-one-line)
- [Why It's Interesting](#why-its-interesting)
- [Key Metrics at a Glance](#key-metrics-at-a-glance)
- [Demos (the system, run)](#demos-the-system-run)
- [Anatomy of a Real Run](#anatomy-of-a-real-run-recorded-run-august-2026)
- [Trade-offs That Mattered](#trade-offs-that-mattered)
- [Deep Dives](#deep-dives)
- [Quick Start](#quick-start)
- [Security](#security)
- [Documentation](#documentation)
- [Related Projects](#related-projects)
- [About This Project](#about-this-project)

I built SWE-Qwen to answer one question with evidence: does a fine-tuned model actually fix real GitHub issues? I organise the work as a typed pipeline. It ingests SWE-bench issues and gold patches, cleans them into a training corpus, fine-tunes a model with QLoRA, generates patches, and runs the failing and passing tests inside the real repository images. A patch counts only when it flips the failing tests to passing.

## How It Fits Together

```mermaid
flowchart TB
    subgraph DATA["DATA ENGINEERING · data_engineering/"]
        direction LR
        ING["Ingest<br/>20,477 raw instances<br/>46 SWE-bench repos"]
        VAL["Validate<br/>20,470 ok · 7 rejected"]
        CLEAN["Clean<br/>17,456 ok · 3,014 dropped"]
        SPLIT["Split<br/>15,011 train · 1,556 val · 889 test"]
        GOLD["Recorded golden set<br/>2,313 records"]
        TOK["Tokenize<br/>registry tokenizer · drop-not-truncate<br/>14,833 train examples"]
        ING --> VAL --> CLEAN --> SPLIT --> GOLD
        CLEAN --> TOK
    end
    subgraph TRAIN["QLORA TRAINING · training/ · per-model Modal GPU"]
        direction LR
        BASE["baseline_14b<br/>r16 · alpha32 · lr2e-5"]
        RANK["higher_rank_14b<br/>r32 · alpha64 · lr2e-5<br/>champion"]
        LR["higher_lr_14b<br/>r16 · alpha32 · lr5e-5"]
        MORE["+2 configs<br/>efficient · strong (staged)"]
    end
    subgraph EVAL["EXECUTION-BASED EVALUATION · evaluation/"]
        direction LR
        SAMPLE["Sample 100 from recorded golden<br/>seed 42"]
        DOCKER["Materialise repo<br/>official SWE-bench image"]
        PATCH["Generate patch<br/>LoRA variant"]
        TEST["Run FAIL_TO_PASS + PASS_TO_PASS<br/>30 s/test · flaky retries"]
        STATS["Statistics<br/>Wilson CI · McNemar · paired bootstrap"]
        TEST --> STATS
    end
    subgraph SERVE["INFERENCE SERVING · inference/ · Modal scale-to-zero"]
        direction LR
        API["FastAPI<br/>POST /v1/chat/completions<br/>SSE streaming"]
        VLLM["vLLM + per-model quant<br/>per-request LoRA swap"]
    end
    OBS["OBSERVABILITY · observability/<br/>Weights & Biases · Langfuse · structured logs"]
    DATA --> TRAIN
    TOK --> TRAIN
    TRAIN --> SAMPLE
    TRAIN --> API
    EVAL --> PROMO1["Promotion gate · 4 conditions<br/>F2P >= 15% · P2P >= 90%<br/>margin >= +5pt · P2P drop <= 2pt<br/>paired-bootstrap LB > 0"]
    PROMO1 --> API
    API --> OBS
    EVAL --> OBS
    TRAIN --> OBS

    classDef src fill:#2a2a52,color:#fff,stroke:#1e1e4f
    classDef proc fill:#3b82f6,color:#fff,stroke:#1e40af
    classDef ml fill:#8b5cf6,color:#fff,stroke:#5b21b6
    classDef evl fill:#f59e0b,color:#1f2937,stroke:#b45309
    classDef srv fill:#10b981,color:#fff,stroke:#065f46
    classDef obs fill:#ef4444,color:#fff,stroke:#991b1b
    class ING,VAL,CLEAN,SPLIT,GOLD,TOK proc
    class BASE,RANK,LR,MORE ml
    class SAMPLE,DOCKER,PATCH,TEST,STATS evl
    class API,VLLM srv
    class OBS,PROMO1 obs
    class DATA,TRAIN,EVAL,SERVE src
```

### End-to-end flow

`github issues + PR patches -> schema-validated IssueRecords -> quality-cleaned corpus -> train/val/test splits -> QLoRA fine-tuning (3 evaluated variants, per-model GPU) -> execution-based evaluation on the recorded golden sample -> statistical compare -> champion LoRA adapter -> OpenAI-compatible scale-to-zero inference -> per-request adapter inference -> W&B + Langfuse telemetry`

Each stage has its own typed CLI command. I use pydantic schemas for the data, fixed seeds, W&B and GCS for artifacts, and five GitHub Actions workflows for the gates.

## Every Piece, in One Line

| Layer | What it does | Scale / evidence |
| ----- | ------------ | ---------------- |
| `registry/` | `model add <hf_id>` wires any HF causal LM into every stage. Four validation probes check the model, and a gitignored user overlay deep-merges over the tracked config. | 4 models registered; one command, no code edits |
| `data_engineering/` | A 9-stage typed pipeline: ingest, validate, clean, split, golden, version, archive, card, tokenize. Schemas use pydantic `IssueRecord` objects and artifacts land in GCS. | 20,477 to 17,456 to 15,011/1,556/889, plus 2,313 recorded golden records and 14,833 tokenized |
| `training/` | QLoRA through Unsloth, with a TRL, PEFT and bitsandbytes fallback, on a per-model Modal GPU. The image is code, so there is no Dockerfile to maintain. | 5 variants configured, 3 evaluated (efficient is a debug config, strong is staged and unevaluated) |
| `evaluation/` | An execution-based harness that runs inside official SWE-bench Docker images. | FAIL_TO_PASS and PASS_TO_PASS, 30 s/test, flaky retries, a 100-instance sample from the recorded golden set, paired statistics |
| `promotion/` | A statistical champion/challenger gate with an audit trail and a W&B decision record. | 4 conditions: F2P floor 15%, P2P floor 90%, margin at least +5pt, P2P drop at most 2pt, and a paired-bootstrap lower bound above 0 |
| `inference/` | An OpenAI-compatible FastAPI service with SSE streaming. vLLM loads a pre-quantised AWQ or FP8 base, or plain bf16 per model, and swaps LoRA adapters per request. | `POST /v1/chat/completions`; idle cost is $0.00 because Modal scales to zero |
| `observability/` | Weights & Biases across 2 projects with dashboards as code, Langfuse traces for sampled successful serving requests, and JSON structured logs. | Langfuse sampling, errors in metrics and logs, every run attributable by run id |
| `infra/terraform` | GCS buckets and the workload identity pool, managed fully as IaC. | Workload Identity Federation (OIDC), with no service-account keys on the project |

## Why It's Interesting

I would defend these choices in review.

| Decision | What it means in practice |
| -------- | -------------------------- |
| Execution over proxies | A patch counts only when it flips the real failing tests inside the real repository. The harness uses official SWE-bench Docker images, runs FAIL_TO_PASS and PASS_TO_PASS, repairs hunk headers, tries three patch-apply strategies, records the winning `method_used`, and caps flaky retries at 2. |
| The gate reads the interval, then the point estimate | On the 100-instance sample the champion scores 17.20% F2P against 2.46% for the base model. The 95% Wilson interval runs from 11.1% to 25.8%, McNemar gives p around 6e-05, and the paired-bootstrap lower bound sits above 0. Promotion needs all four conditions to pass, so a lucky point estimate alone cannot flip the champion. |
| One registry, every stage | Training, evaluation, serving and promotion resolve the model, tokenizer, context length and GPU tier from `config/models.yaml` plus the user overlay. `model add` validates a new Hugging Face model with four probes and writes the overlay. Only qwen3-14b has run through the full loop; the 30B entry stays excluded from phase 4. |
| Scale-to-zero serving with per-request adapters | One OpenAI-compatible Modal service hosts the variants and swaps the LoRA adapter per request, with no engine restart. The champion adapter file is 490 MB locally. An unresolvable adapter returns a 404 with code `model_not_found`. |
| Small local checks that pin the seams | Contract tests pin tokenize length against the training window, exact loss masks, train and eval prompt parity, and an AST walk that confirms every W&B metric is registered. The suite is offline and sits behind a 90 coverage gate in CI. |
| Gates a PR author cannot waive | `eval.yml` runs on pull requests with read-only repository access, and only runs on main may write the smoke baseline. `promote.yml` re-runs the paired comparison before anything flips. CodeQL adds the security-extended suite on its weekly schedule. |

## Key Metrics at a Glance

Recorded run: August 2026. Test suite re-run: 2026-12-09.

| Category | Metric | Value |
| -------- | ------ | ----- |
| Dataset | Raw SWE-bench instances ingested | **20,477** across 46 repos |
| | Records that passed schema validation | **20,470** (7 rejected) |
| | Corpus after cleaning | **17,456** (3,014 dropped: binary, non-Python, oversized, duplicates) |
| | Train / val / test split | **15,011 / 1,556 / 889** |
| | Recorded golden set | **2,313** |
| | Tokenized training examples (registry tokenizer, drop-not-truncate) | **14,833** |
| Training | QLoRA variants configured and evaluated | **5 configured, 3 evaluated** (`efficient_14b` is the debug config, `strong_14b` is staged and unevaluated) |
| | Recorded champion run (`higher_rank_14b`) | **3,000** rows capped to **1,214** packed examples, **76** steps, **4,708** s, `train_loss` **0.627** (last logged loss **0.5843**) |
| | Registry coverage | **4** models registered; only `qwen3-14b` runs end to end (the 30B entry is `phase4_excluded`) |
| Evaluation | Fail-to-pass, base Qwen3-14B (n=100) | **2.46%** |
| | Fail-to-pass, `baseline_14b` (n=100) | **12.30%** |
| | Fail-to-pass, champion `higher_rank_14b` (n=100) | **17.20%** (95% Wilson CI **11.1-25.8%**) |
| | Fail-to-pass, `higher_lr_14b` (n=100) | **14.80%** |
| | Pass-to-pass, base / baseline / champion / higher_lr | **28.54% / 85.90% / 90.10% / 87.60%** |
| | Champion comparison against base | **7.0x** F2P, McNemar p around **6e-05**, paired-bootstrap lower bound above **0** (receipt `n_boot=1,000`; code default **10,000**) |
| | Promotion gate | Floors F2P >= **15%** and P2P >= **90%** are hardcoded; margin >= **+5pt** (`PROMOTE_MIN_F2P_GAIN`); P2P drop <= **2pt** (`PROMOTE_MAX_P2P_REGRESSION`); paired-bootstrap lower bound > **0** |
| Serving | OpenAI-compatible endpoint | `POST /v1/chat/completions` |
| | Unknown adapter behaviour | Returns **404** with code `model_not_found`; the server never falls back to the base model in silence |
| | GPU choice | Registry gives A100-80GB for `qwen3-14b`; CD overrides it through `vars.SERVING_GPU`, default `A10G:1`, when deploying through CD |
| | Idle cost | $0.00 (scale-to-zero) |
| Quality | Offline test suite, 2026-12-09 | **1,886 passed, 2 skipped, 1 deselected** in **214.82** s; **1,889** collected |
| | Coverage gate in CI | **90** (`--cov-fail-under=90` in `ci.yml`) |
| | Lint and format | `ruff check` clean; `ruff format --check` clean on **160** files (CI directory set) |
| | Type check | `mypy` clean on **77** files across **8** packages |

One caveat on the recorded evaluation pool: the recorded golden set overlaps train by 671, val by 1,418 and test by 224 instances by `issue_id`, so the recorded results are not from a clean held-out split, and the current pipeline extracts the golden set from the test split only and raises on train overlap.

The full results are in [assets/results.txt](assets/results.txt), with the method in [docs/evaluation.md](docs/evaluation.md). On the 100-instance sample from the recorded golden set, `higher_rank_14b` scores 17.20% F2P (95% Wilson CI 11.1-25.8%) and 90.10% P2P, against 2.46% F2P and 28.54% P2P for the base model. The champion adapter is published at [`ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b`](https://huggingface.co/ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b).

## Demos (the system, run)

Each caption below gives a date. Screenshots marked August 2026 come from the recorded run against the live GCS bucket, the Modal volumes, the Weights & Biases artifacts, the trained adapters and a running inference server.

### Evaluation results

<p align="center">
  <img src="assets/media/eval-f2p-p2p.png" width="700" alt="Execution-based eval · F2P / P2P with 95% Wilson CIs" />
  <br/><em>From <code>assets/results.txt</code>, output of <code>evaluation.cli compare --run_ids run_baseline,run_golden</code>. The sample is 100 instances per variant from the recorded golden set, seed 42, with 95% Wilson intervals on the binary resolve statistic.</em>
</p>

### Training curves

<p align="center">
  <img src="assets/media/training-loss-curve.png" width="700" alt="Real loss curve from Modal training log" />
  <br/><em>Recorded August 2026 training log for the champion variant, <code>logs/modal-higher_rank_14b-20260806-030415.log</code>: a 3,000-row cap packed into 1,214 examples, 76 steps, 4,708 seconds, <code>train_loss</code> 0.627 with the last logged loss at 0.5843. Current code sets <code>packing: false</code>.</em>
</p>

<p align="center">
  <img src="assets/media/training.gif" width="700" alt="Modal volumes + trained adapters (carousel)" />
  <br/><em>Recorded August 2026: the five Modal volumes (<code>serve-model-cache</code>, <code>eval-model-cache</code>, <code>eval-repo-cache</code>, <code>eval-test-cache</code>, <code>swe-qwen-models</code>) and the three trained adapters that shipped from the run (<code>adapter_model.safetensors</code>, <code>chat_template.jinja</code>, tokenizer, <code>training_args.bin</code>).</em>
</p>

### Inference demo

<p align="center">
  <img src="assets/media/serve-demo.png" width="700" alt="Live uvicorn serve + /health + chat + error handling" />
  <br/><em>Recorded August 2026 server receipt: <code>/health</code> against the stub engine, a real <code>chatcmpl-998dfe608954</code> completion, a 401 without a bearer token, and the <code>model_not_found</code> envelope. The champion adapter file is 490 MB locally.</em>
</p>

<p align="center">
  <img src="assets/media/inference-demo.png" width="700" alt="SSE streaming demo · data: chunks to [DONE]" />
  <br/><em>Recorded August 2026 streaming receipt (port 8753): with <code>stream: true</code>, chunks arrive as SSE <code>data:</code> events and end with <code>[DONE]</code>.</em>
</p>

### Data pipeline run

<p align="center">
  <img src="assets/media/data-pipeline-run.png" width="700" alt="real pipeline run transcript" />
  <br/><em>Recorded run <code>expanded-repos</code> (<code>assets/data-eng.txt</code>): 20,477 ingested, 20,470 validated (7 rejected), 17,456 cleaned, a 15,011/1,556/889 split plus 2,313 recorded golden records, and 14,833 tokenized, with W&B artifact versions and GCS keys in one transcript.</em>
</p>

### Every subsystem is one command

<p align="center">
  <img src="assets/media/cli-tour.gif" width="700" alt="CLI tour · data_engineering.cli to evaluation.cli to training.qlora_train to model add to model list" />
  <br/><em>Recorded August 2026 tour of the CLIs: the 9-stage data pipeline (<code>run</code>, <code>tokenize</code>, <code>config</code>), the six-subcommand evaluation harness (<code>run</code>, <code>run-golden</code>, <code>run-swebench</code>, <code>run-prompt-ab</code>, <code>run-baseline</code>, <code>compare</code>), the training CLI, and the registry (<code>model add</code>, <code>model list</code>). Model, tokenizer and length defaults resolve from the registry throughout.</em>
</p>

### CI/CD gates (5 workflows)

<p align="center">
  <img src="assets/media/cicd-tour.gif" width="700" alt="CI/CD tour · ci.yml, cd.yml, eval.yml, promote.yml" />
  <br/><em>Recorded August 2026 tour of four workflow run pages, same frame size and styling throughout: <code>ci.yml</code> (Lint &amp; Test, Terraform Validate), <code>cd.yml</code> (Terraform Plan, Terraform Apply, Deploy Modal Endpoint, PR #9), <code>eval.yml</code> (smoke gate run page; its annotations show the <code>RUN_MODAL_EVAL=false</code> credential-check path), and <code>promote.yml</code> (run #1: Init Weights &amp; Biases Project, Decide Champion vs Challenger, Deploy Champion). CodeQL has no slide; it is covered by the badge and the table below.</em>
</p>

| Workflow | Trigger | Gate behaviour |
| -------- | ------- | -------------- |
| `ci.yml` | Push and pull request to main or develop; `paths-ignore` covers `**.md` and `docs/**`, so documentation-only changes skip CI | Lint, type check and tests, with a 90 coverage floor |
| `cd.yml` | Pull request and push touching infra, inference or config paths, plus manual dispatch | Terraform plan runs only when `ENABLE_TF_PLAN` is `true`; apply and the Modal deploy run only when `GCP_DEPLOY_ENABLED` is `true` on non-PR events, behind the `production` environment |
| `eval.yml` | Pull request and push touching evaluation, training, inference or config paths, plus manual dispatch | With `RUN_MODAL_EVAL=false` the workflow checks Modal credentials and stops. Otherwise it runs the smoke gate (20 instances). Dependabot actors are skipped. Pull request runs keep read-only access; only main may write the baseline |
| `promote.yml` | Manual dispatch only | Re-runs the paired champion/challenger comparison behind the same `RUN_MODAL_EVAL` gate, in the `production` environment |
| `codeql.yml` | Push and pull request to main, a Monday 10:00 UTC schedule, and manual dispatch | The `security-extended` query suite runs on the weekly schedule only |

### Infra proof (Modal + GCS)

<p align="center">
  <img src="assets/media/infra-proof.gif" width="700" alt="Infra proof · Modal server to volumes to GCS artifacts to trained adapters" />
  <br/><em>Recorded August 2026 receipts, normalised so every slide fills the same frame: the Modal serving console (the class was then named <code>QwenServer</code>), a <code>modal volume list</code> terminal card, <code>gsutil</code> GCS listings, and the trained adapter tree. The volume list predates the current five volume names in code.</em>
</p>

### Quality & observability receipts

<p align="center">
  <img src="assets/media/pytest-summary.png" width="700" alt="pytest summary · 1886 passed, 2 skipped, 1 deselected" />
  <br/><em>Local receipt dated 2026-12-09: 1,886 passed, 2 skipped, 1 deselected (1,889 collected) in 214.82 s.</em>
</p>

<p align="center">
  <img src="assets/media/quality-gates.png" width="700" alt="quality gates: ruff, ruff format, mypy, pytest" />
  <br/><em>Local receipt dated 2026-12-09: <code>ruff check</code> clean, <code>ruff format --check</code> clean on 160 files (CI directory set), <code>mypy</code> clean on 77 files across 8 packages, and 1,886 tests passed, 2 skipped, 1 deselected in 214.82 s.</em>
</p>

<p align="center">
  <img src="assets/media/langfuse.png" width="700" alt="Langfuse trace dashboard" />
  <br/><em>Recorded August 2026 Langfuse receipt: serving traces sampled successful requests at a 10% rate (<code>SERVING_TELEMETRY_TRACE_SAMPLE_RATE</code>, default 0.1); errors stay in metrics and structured logs. Evaluation logs one trace per completed example.</em>
</p>

<p align="center">
  <img src="assets/media/wandb-dashboards.webp" width="700" alt="W&B dashboards-as-code" />
  <br/><em>Recorded August 2026 W&B receipt: dashboards as code through <code>scripts/build_dashboards.py</code> and <code>scripts/seed_dashboards.py</code> with wandb-workspaces, so the layout lives in git. Two projects (<code>swe-qwen-data</code> and <code>swe-qwen</code>) cover the pipeline artifacts and the training and evaluation runs, with live loss curves.</em>
</p>

## Anatomy of a Real Run (recorded run, August 2026)

The table below is the August 2026 receipt for the recorded run. Each stage left an artifact in GCS, on a Modal volume, or in W&B.

| Stage | Object / Event | Real artifact |
| ----- | -------------- | ------------- |
| `21:32:46` | Ingest wrote `raw.jsonl` | 796,629,716 B |
| `21:35:19` | Validation wrote `validated.jsonl` | 796,618,866 B (7 schema errors in `validation_errors.jsonl`, 848 B) |
| `21:36:04` | Cleaning wrote `cleaned.jsonl` | 223,394,448 B (3,014 dropped) |
| after | Split wrote `train/val/test` | 184.2 MB / 25.6 MB / 13.6 MB |
| after | `golden.jsonl` | 48,983,535 B (2,313 recorded instances) |
| `07-31 to 08-06 00:33` | Tokenized train splits written to arrow files | 25 MB + 374 MB + 327 MB in `tokenized/expanded-repos/` |
| `2026-08-06` | QLoRA training log for the champion | `logs/modal-higher_rank_14b-20260806-030415.log`: 1,214 packed examples, 76 steps, 4,708 s, `train_loss` 0.627, last logged loss 0.5843 |
| `2026-08-06 01:38` | StubEngine pulled the LoRA artifact from W&B | 40 files under `./artifacts/` |
| recorded | `compare run_baseline,run_golden` on the 100-instance sample from the recorded golden set | `assets/results.txt` |
| recorded | Modal volumes | `serve-model-cache`, `eval-model-cache`, `eval-repo-cache`, `eval-test-cache`, `swe-qwen-models` |

The table above is the receipt for that run.

## Trade-offs That Mattered

| Decision | Alternatives considered | Why this won |
| -------- | ----------------------- | ------------ |
| Execution over unit-test proxies | Reward-model scoring, unit-test eval harnesses | The score that matters is a patch that flips the real failing tests in the real repository. Everything else measures a stand-in. |
| QLoRA with Unsloth over full fine-tuning | Full 14B fine-tune on 8 GPUs, PEFT only | About 1% of parameters train in 4-bit NF4, so each variant fits one A100-80GB and three variants cost roughly one full run each. |
| Exact loss masks, packing off in current code | SFT packing for throughput | Packing joins examples across prompt boundaries marked with -100 and corrupts the loss mask. The recorded run packed (3,000 rows into 1,214 examples); current code sets `packing: false`, and a contract test pins the mask. |
| Modal over VMs and Dockerfiles | Raw GCP VMs, custom Dockerfiles | Image-as-code plus scale-to-zero plus per-request GPU types suit bursty train, test and serve workloads. |
| GCS backbone plus the W&B registry | Modal CloudBucketMount, local disks | A public-read GCS bucket avoids the Modal CloudBucketMount HMAC limit, which matters with `iam.disableServiceAccountKeyCreation` on the project. |
| CI-gated evaluation | Quarterly manual evals | `eval.yml` and `promote.yml` answer the regression question on evaluation-path changes and on manual dispatch, rather than once a quarter. |
| Typed schemas everywhere | Dicts and stringly-typed config | pydantic schemas cover the data, the evaluation and the OpenAI wire format, so failures come back structured. |

Phase-by-phase engineering plans (ADRs and vision docs) live in [docs/planning/](docs/planning/).

## Deep Dives

Component deep dives cover the model registry, data engineering, QLoRA training, the evaluation harness, promotion and the registry, inference serving, observability, the testing strategy, Terraform infra, CI/CD and the security model. You will find them in [docs/deep-dives.md](docs/deep-dives.md).

## Quick Start

### Prerequisites

Do these first, because the later steps need the credentials in place.

- Python 3.11 or later, with `uv` for the environment
- A Modal account and token, a Weights & Biases account and API key, and a Hugging Face token
- A Google Cloud project when you want Terraform to provision the buckets and identity. You can skip Terraform and read the public dataset bucket instead
- Docker, only when you run the evaluation harness or serve locally with vLLM
- `gcloud` signed in, only for the Terraform step

### Run it

```bash
# 1. Clone and install dependencies
git clone git@github.com:AhmedIkram05/SWE-Qwen.git && cd SWE-Qwen
uv sync --extra dev --extra training --extra eval --extra inference

# 2. Configure
cp .env.example .env            # add MODAL_TOKEN_ID, MODAL_TOKEN_SECRET, WANDB_API_KEY, HF_TOKEN, LANGFUSE_*
source .venv/bin/activate

# 3. Provision infra (needs gcloud auth), or skip it: the dataset bucket is public-read
gcloud auth login
terraform -chdir=infra/terraform init
terraform -chdir=infra/terraform apply \
  -var gcp_project_id=$GCP_PROJECT_ID -var gcp_region=europe-west2 \
  -var dataset_bucket_name=swe-qwen-datasets -var model_bucket_name=swe-qwen-models \
  -var enable_workload_identity=true
export GCP_WIF_PROVIDER="projects/$GCP_PROJECT_ID/locations/global/workloadIdentityPools/github-actions-pool-dev/providers/github-provider-dev"
gcloud iam workload-identity-pools create-cred-config "$GCP_WIF_PROVIDER" \
  --service-account="github-actions-dev@$GCP_PROJECT_ID.iam.gserviceaccount.com" \
  --output-file=gha-wif.json

# 4. (optional) plug in any Hugging Face causal LM; every stage below resolves it from the registry
model add meta-llama/Llama-3.1-8B-Instruct --name llama-31-8b --context 8192
model list

# 5. Build the dataset (tokenizer and context default come from the registry)
python -m data_engineering.cli run --run-id expanded-repos

# 6. Train QLoRA variants on Modal (per-model GPU)
modal run training/modal_train.py::train_qlora --model-name qwen3-14b --variant baseline_14b --run-id expanded-repos
modal run training/modal_train.py::train_qlora --model-name qwen3-14b --variant higher_rank_14b --run-id expanded-repos
modal run training/modal_train.py::train_qlora --model-name qwen3-14b --variant higher_lr_14b --run-id expanded-repos
# ...or in one shot:
python scripts/run_3config_comparison.py --run-id expanded-repos   # add --max-train-samples for a smoke loop

# 7. Evaluate (base model and variants on the same seeded sample)
export EVAL_DATASET_RUN_ID=expanded-repos
python -m evaluation.cli run --split golden --sample 100 --models qwen3-14b:baseline --resume run_baseline
python -m evaluation.cli run --split golden --sample 100 \
  --models qwen3-14b:baseline_14b,qwen3-14b:higher_rank_14b,qwen3-14b:higher_lr_14b --resume run_golden

# 8. Compare (statistics; champion promotion is attempted best-effort automatically)
python -m evaluation.cli compare --run_ids run_baseline,run_golden

# 9. Serve the champion (OpenAI-compatible, scale-to-zero)
modal serve inference.modal_serve
curl -s http://127.0.0.1:8000/health
# {"status":"ok","model":"Qwen/Qwen3-14B-AWQ","engine":"VLLMEngine"}  (model and quantisation resolve from the registry; SERVING_BASE_MODEL switches the model)
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $MODAL_SERVE_TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"qwen3-14b:higher_rank_14b","messages":[{"role":"user","content":"Explain QLoRA in one sentence"}]}'
```

### Configuration

The table lists variables the code reads. `HF_TOKEN` reaches Modal through the `hf-secret` Modal secret, and the GCP variables reach Terraform through `-var` flags and GitHub Actions through repository secrets.

| Variable | What reads it | Default |
| -------- | ------------- | ------- |
| `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` | Modal CLI and SDK authentication; the same pair sits in GitHub Actions secrets | - |
| `MODAL_SERVE_TOKEN` | Bearer check on `/v1/chat/completions` in `inference/serve.py`; also the promotion probe | required for the chat route |
| `MODAL_WEB_URL` / `MODAL_WEB_TOKEN` | `scripts/preflight_serve.py`, `inference/benchmark.py` and the promotion probe only | - |
| `WANDB_API_KEY` | Training, the data pipeline config check, and the W&B clients | - |
| `HF_TOKEN` | Hugging Face Hub access; Modal jobs receive it through the `hf-secret` secret, and GitHub Actions passes the `HF_TOKEN` secret | - |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | `observability/langfuse.py` (`LANGFUSE_HOST` because the SDK reads the host, not a base URL) | `https://cloud.langfuse.com` |
| `GCP_PROJECT_ID` / `GCP_REGION` | Terraform `-var` inputs locally; GitHub Actions secrets in `cd.yml`, `eval.yml` and `promote.yml` | - |
| `DATA_PIPELINE_GCS_BUCKET` | Data pipeline config (`DATA_PIPELINE_` prefix, field `gcs_bucket`) | empty |
| `EVAL_DATASET_RUN_ID` | `EvalConfig.dataset_run_id`, which resolves the golden path and tokenized splits | empty (workflows set `expanded-repos`) |
| `EVAL_MIN_F2P_THRESHOLD` | `EvalConfig.min_f2p_threshold`, the smoke gate floor | 0.15 |
| `OBSERVABILITY_RATE_PER_HOUR` | `observability/cost.py`, overriding the rate table in `config/observability.yaml` | config rates table |
| `PROMOTE_MIN_F2P_GAIN` | `PromotionConfig.min_f2p_gain` | 0.05 |
| `PROMOTE_MAX_P2P_REGRESSION` | `PromotionConfig.max_p2p_regression` | 0.02 |
| `SERVING_STUB` | `inference/serve.py` picks the stub engine unless this is `0` | stub engine |
| `SERVING_BASE_MODEL` | `ServeConfig.base_model` and the Modal GPU resolver in `inference/modal_serve.py` | registry default key (`qwen3-14b`) |
| `SERVING_GPU` | `inference/modal_serve.py` only, resolved at Modal import time for the `gpu=` decorator argument. CD sets it from `vars.SERVING_GPU` | registry `gpu_mapping` primary tier, then `A10G:1` |
| `SERVING_GPU_TYPE` | `ServeConfig.gpu_type` only: its sole consumer is cost naming, the telemetry flush in `inference/telemetry.py` passing it to `rate_per_hour_from_config` for `serve/cost_usd`. It does not select the Modal GPU (`SERVING_GPU`, above, does that) | `a10g-24gb` |
| `SERVING_DEFAULT_VARIANT` | `ServeConfig.default_variant` in the OpenAI-compatible layer | registry `default_variant` |
| `SERVING_TELEMETRY_TRACE_SAMPLE_RATE` | `ServeConfig.telemetry_trace_sample_rate`; successful requests only | 0.1 |

GitHub Actions secrets: `GCP_WIF_PROVIDER`, `GCP_SERVICE_ACCOUNT`, `GCP_PROJECT_ID`, `GCP_REGION`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `WANDB_API_KEY`, `HF_TOKEN`, `MODAL_SERVE_TOKEN`, `MODAL_WEB_URL`, `MODAL_WEB_TOKEN`, `CODECOV_TOKEN`. Training config lives in `config/qlora_variants.yaml` and `config/models.yaml`, plus the gitignored `config/models.user.yaml` overlay written by `model add`. The `registry/` package is the single loader every stage reads through.

### Tests

```bash
uv sync --extra dev
ruff check data_engineering/ training/ tests/ evaluation/ inference/ observability/ scripts/ promotion/ registry/
ruff format --check data_engineering/ training/ tests/ evaluation/ inference/ observability/ scripts/ promotion/ registry/
mypy data_engineering/ training/ evaluation/ inference/ observability/ scripts/ promotion/ registry/
pytest -m "not requires_credentials"
```

CI adds the coverage floor with `--cov-fail-under=90` on the same pytest run.

### Deployment

```bash
terraform -chdir=infra/terraform apply   # GCS buckets + WIF pool
modal deploy inference.modal_serve       # scale-to-zero serving endpoint (SERVING_BASE_MODEL / SERVING_GPU via repo vars, see cd.yml)
gh workflow run promote.yml -f candidate_variant=higher_rank_14b   # re-run the paired champion/challenger gate
```

## Security

The serving route checks an exact bearer token and fails closed when `MODAL_SERVE_TOKEN` is unset (`inference/serve.py`). `/health` stays open and returns no model data. An unknown model returns a 404 with code `model_not_found`, and the server reports the error in metrics and logs. Terraform creates the GitHub Actions service account as `github-actions-${environment}` (for example `github-actions-dev@$GCP_PROJECT_ID.iam.gserviceaccount.com`) and federates it through Workload Identity, so CI authenticates with OIDC and stores no service-account key. `eval.yml` runs pull requests with read-only repository access and Dependabot actors skipped, and CodeQL runs the `security-extended` queries on its Monday schedule. Secrets stay in GitHub Actions secrets, Modal secrets (`hf-secret`, `wandb-secret`, `serve-token`), or Terraform `-var` inputs. Nothing sensitive belongs in the tracked config files.

## Documentation

| Doc | What it covers |
| --- | -------------- |
| [docs/api.md](docs/api.md) | OpenAI-compatible endpoints, request and response schemas, SSE, errors, model resolution |
| [docs/experiments.md](docs/experiments.md) | The full loop: dataset, train, eval, compare, promote, serve |
| [docs/dataset.md](docs/dataset.md) | Pipeline stages, schema, quality gates, reproducibility, and the recorded golden set caveat |
| [docs/evaluation.md](docs/evaluation.md) | F2P/P2P method, statistics, and the recorded golden set caveat |
| [docs/benchmarks.md](docs/benchmarks.md) | Final benchmark report: measured F2P, P2P, latency and cost, champion selection |
| [docs/observability/architecture.md](docs/observability/architecture.md) | System architecture, telemetry flows, dashboards layout |
| [docs/observability/dashboards.md](docs/observability/dashboards.md) | Dashboards as code: `scripts/build_dashboards.py` and `scripts/seed_dashboards.py` |
| [docs/planning/](docs/planning/) | Phase-by-phase engineering plans (ADR and vision, phases 2-14 design docs) |
| [docs/IMPLEMENTATION-LOG.md](docs/IMPLEMENTATION-LOG.md) | Chronological record of every stage built, run and evaluated |
| [docs/deep-dives.md](docs/deep-dives.md) | Component deep dives, testing strategy, Terraform infra, CI/CD, security |

## Related Projects

Each project below sits in the same local workspace. I keep each one short here because the AI work above carries the page.

- [LAAD](https://github.com/AhmedIkram05/laad) - ATM log aggregation and diagnostics: Kafka streaming, three-layer ML anomaly detection, and an agentic RAG assistant on AWS ECS Fargate.
- [StockLens](https://github.com/AhmedIkram05/StockLens) - FinTech mobile app: OCR receipt scanning, portfolio analytics, LSTM forecasting, and a self-built MCP server.
- [W3C ETL Pipeline](https://github.com/AhmedIkram05/w3c-etl-pipeline) - Serverless Azure ELT: W3C web logs through Databricks DLT, dbt and Power BI.
- [WikiStream](https://github.com/AhmedIkram05/WikiStream) - Wikimedia recentchange edits streamed into ClickHouse hourly, then exported to partitioned BigQuery tables.
- [DevSync](https://github.com/AhmedIkram05/DevSync) - Project tracker with real-time collaboration, GitHub issue and PR linking, and OAuth sign-in.

## About This Project

I am Ahmed Ikram, and I built SWE-Qwen as an end-to-end AI engineering system: data engineering first, then QLoRA training on Modal GPUs, then an evaluation harness that runs real tests in Docker, a statistical promotion gate, and an OpenAI-compatible serving endpoint. I care most about the boring parts working together, because the model score only means something when the pipeline, the registry and the gates around it hold up. The champion adapter is open on the Hugging Face Hub at [`ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b`](https://huggingface.co/ahmedikram/SWE-Qwen-qwen3-14b-higher_rank_14b), and the full method sits in [docs/deep-dives.md](docs/deep-dives.md).

<p align="center">SWE-Qwen - model registry, SWE-bench data, QLoRA training, execution-based evaluation, statistical promotion, OpenAI-compatible serving.<br/>Built with Python, PyTorch, Modal, Terraform, Google Cloud, Weights & Biases and GitHub Actions.<br/>Licensed under the Apache License, Version 2.0 © Ahmed Ikram</p>
