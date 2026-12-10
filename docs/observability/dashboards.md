# SWE-Qwen W&B Dashboards

Status: live dashboards as code. Owner: Ahmed.

The four W&B dashboards (Training, Evaluation, Serving, Infrastructure/Cost) are defined as code in `observability/dashboards.py::PANELS`, the versioned single source of truth. Both build paths below are mechanical from it.

## 1. PANELS spec

The spec defines 26 panels across the four dashboards: Training 5, Evaluation 6, Serving 8, Infrastructure/Cost 7. Panels draw from `METRIC_REGISTRY` in `observability/metrics.py`, which holds 49 keys in eight domains (serve 11, sweep 9, train 7, eval 7, cost 3, data 4, deploy 2, promote 6). Every `PanelSpec` has a registered metric key, a type (`line`, `bar` or `custom`; `run-table` is reserved and unused), a title, and optionally a `target` (horizontal reference line, for example the cold-start SLO target from `observability/slo.py`) and `aggregate` (cross-run aggregation override).

### Training

| Metric | Type | Title | Notes |
| --- | --- | --- | --- |
| `train/loss` | line | Training Loss | |
| `train/lr` | line | Learning Rate | |
| `train/grad_norm` | line | Gradient Norm | |
| `train/gpu_util` | line | GPU Utilization | |
| `train/cost_usd` | line | Training Cost (USD) | |

### Evaluation

| Metric | Type | Title | Notes |
| --- | --- | --- | --- |
| `eval/f2p_rate` | line | Fail-to-Pass Rate | |
| `eval/p2p_rate` | line | Pass-to-Pass Rate | |
| `eval/*/latency_p50` | line | Eval Segment Latency p50 (ms) | Wildcard is `eval/{model}/{variant}/{template}/latency_p50` |
| `eval/*/latency_p95` | line | Eval Segment Latency p95 (ms) | Wildcard is `eval/{model}/{variant}/{template}/latency_p95` |
| `eval/cost_per_fix` | bar | Cost per Fix (USD) | |
| `eval/num_examples` | bar | Examples Evaluated | |

### Serving

| Metric | Type | Title | Notes |
| --- | --- | --- | --- |
| `serve/request_count` | line | Request Count | |
| `serve/error_rate` | line | Error Rate | |
| `serve/ttfb_p50_ms` | line | TTFB p50 (ms) | SLO target 25,000 ms from `SLO_TARGETS["ttfb_p50_ms"]` in `observability/slo.py`. Alert threshold is 2000 ms on p95 |
| `serve/ttfb_p95_ms` | line | TTFB p95 (ms) | |
| `serve/latency_p50_ms` | line | Latency p50 (ms) | |
| `serve/tokens_per_sec` | line | Tokens per Second | |
| `serve/gpu_util` | line | GPU Utilization | |
| `serve/cost_usd` | line | Serving Cost (USD) | |

### Infrastructure/Cost

| Metric | Type | Title | Notes |
| --- | --- | --- | --- |
| `cost/cost_usd` | bar | Cost (USD, cumulative across runs) | `aggregate="sum"` |
| `cost/gpu_seconds` | bar | GPU-Seconds (cumulative across runs) | `aggregate="sum"` |
| `cost/rate_per_hour` | line | GPU Rate (USD/hour) | Auditable alongside every cost number |
| `eval/cost_per_fix` | bar | Cost per Fix (USD) | Same key as the Evaluation panel |
| `serve/cold_start_s` | line | Cold Start vs SLO Target | `target` is `SLO_TARGETS["cold_start_s"]` (180). `dashboards.py` imports it from `observability/slo.py`, one source of truth. Note the panel title in code still says "Cold Start vs S9 Target (10s)": the title is stale, the target line value is 180 |
| `deploy/status` | custom | Deploy Status | One point per `cd.yml` run |
| `deploy/duration_s` | line | Deploy Duration (s) | |

## 2. Build paths

### (a) As code (primary)

```bash
uv sync --extra dashboards
uv run python scripts/seed_dashboards.py --project swe-qwen
uv run --extra dashboards python scripts/build_dashboards.py --project swe-qwen
```

1. Seed run: `seed_dashboards.py` logs one synthetic run (`dashboard-seed`, tagged `seed`, deterministic RNG seed 42) that emits every registered key over `--steps` steps (default 60), including the hierarchical eval keys under their real shape (`eval/{model}/baseline_14b/template_v1/...`) and a planted deploy failure once per 45-step cycle (the red dot). Panels need real-shaped curves to be useful. Once the seed has served its purpose it can be archived or deleted.
2. Build: `build_dashboards.py` validates the spec (`assert_panels_registered()`), then creates one Workspace per dashboard (Training, Evaluation, Serving, Infrastructure-Cost). Panel mapping is mechanical: `line` to `wr.LinePlot` (plus a target expression when the spec carries a target line, for example the 180 second cold-start SLO target), `bar` to `wr.BarPlot` (`groupby_aggfunc` from `aggregate`), `custom` to `wr.ScalarChart`. Requires `wandb login` or `WANDB_API_KEY`.

### (b) Manual UI fallback

The `wandb-workspaces` API is a Public Preview and is not a dependency of the contract. If it fights back (breaking schema, auth quirks), build the same panels manually in the W&B UI from `PANELS`. The spec here is the source of truth either way, and `test_panels_spec_subset_of_registry` keeps the panel keys CI-approved regardless of how they were rendered.

## 3. Dashboard locations

Workspaces live in the W&B project `swe-qwen` under the entity `2571642-university-of-dundee`:

| Dashboard | Workspace name (as created) |
| --- | --- |
| Training | `Training` |
| Evaluation | `Evaluation` |
| Serving | `Serving` |
| Infrastructure/Cost | `Infrastructure-Cost` |

Workspace URLs (the `?nw=` workspace ids) and seed run ids are external, dated receipts: a workspace rebuilt after a `PANELS` change gets a fresh URL, and seed runs are disposable by design. They are deliberately not pinned in this document. To find the current workspaces, open the `swe-qwen` project in W&B and look for the four names above, or re-run `build_dashboards.py`, which prints the created workspace handles. If you record a URL here after a rebuild, date it and expect it to go stale.

## 4. How to interpret each panel

- Training: loss, lr and grad-norm curves show one training run each. `train/cost_usd` is the running estimated cost from train duration times rate.
- Evaluation: `eval/f2p_rate` and `eval/p2p_rate` are per-group F2P and P2P rates (the last group wins the W&B series; full per-group detail lives in the `eval-aggregate-{run_id}` artifact). The latency panels render one line per model, variant and template segment (wildcard). Cost per fix is eval cost divided by F2P-passing golden examples: the dollar cost of one working fix on this dataset run, computed as `total_cost_usd` divided by the count of results with `f2p > 0.0`, zero passes guarded so it can never divide by zero.
- Serving: real-time flush-loop aggregates (default every 60 seconds). `serve/ttfb_p50_ms` is the median time to first byte, rendered against the 25,000 ms SLO target. An error rate above 0.10 or a TTFB p95 above 2000 ms fires the email alert. `serve/gpu_util` only renders when `nvidia-smi` is reachable (it is `None` on local macOS). Cost is uptime times rate. Note that serving errors are counted here as metrics but are not traced to Langfuse; only sampled successes are traced (see `docs/observability/architecture.md` section 3).
- Infrastructure/Cost: `cost/cost_usd` and `cost/gpu_seconds` accumulate across runs (sum aggregation), so total platform spend reads as one number. `cost/rate_per_hour` shows the assumed rate for auditability. `deploy/status` is one point per `cd.yml` run: green for success, red for failure. The `if: always()` report step guarantees failed deploys appear too, subject to the `cd.yml` gating variables (`ENABLE_TF_PLAN` for plan, `GCP_DEPLOY_ENABLED` for apply and deploy). `serve/cold_start_s` trends against the 180 second SLO target line, imported from `observability/slo.py`, so panel and SLO layer share one source of truth. Cost-per-fix appears here as the cross-cutting economic panel.

## 5. Drift protection

`test_panels_spec_subset_of_registry` (CI `lint-and-test`) asserts every `PANELS` metric key is a registered key in `METRIC_REGISTRY`, and `build_dashboards.py` re-runs the same check at build time. The registry and the dashboards therefore cannot drift apart: a code rename fails the test, an unregistered dashboard key fails the build, and the seed run proves every registered key renders real-shaped data before the workspaces are saved. Eval hierarchical keys are accepted from three segments up (`_MIN_EVAL_SEGMENTS = 3` in `observability/metrics.py`).
