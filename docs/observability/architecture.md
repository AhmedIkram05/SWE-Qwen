# SWE-Qwen Observability Architecture

Status: live architecture. Owner: Ahmed.

The metric keys cited here are those actually emitted and registered in `observability/metrics.py`. This document matches the code, not aspiration.

## 1. Overview

V1 observability is a dual-store setup. W&B holds aggregated metrics and dashboards and is the only write target for scalars. Langfuse (cloud) holds per-call traces of LLM generations, with the sampling limits stated in section 3. On top of those sit a structured JSON logging layer shared by every component entry point, a metric registry that pins every `{domain}/{metric}` key W&B may receive, an SLO and error-budget layer over the serving metrics, email alerts on serving degradation, and deploy telemetry from `cd.yml`. OpenTelemetry, Prometheus and Grafana are explicitly v2, and the registry is the seam they slot into.

## 2. Dataflow

| Component | Emission site | Registry keys | Destination |
| --- | --- | --- | --- |
| Data pipeline | `data_engineering/run_pipeline.py` stage boundaries (`log_metrics`) | `data/records_ingested`, `data/records_validated`, `data/records_cleaned`, `data/pipeline_seconds` | W&B aggregates (registered; no panel in V1) |
| Training | `training/callbacks.py` WandbCallback; `training/qlora_trainer.py` finish | `train/loss`, `train/lr`, `train/grad_norm`, `train/gpu_util`, `train/epoch`, `train/step`, `train/cost_usd`; `cost/*` via `log_run_cost` | W&B, Training dashboard |
| Evaluation | `evaluation/harness.py` (`log_aggregate`, `log_eval_run`, `_log_finish_scalars`) | `eval/f2p_rate`, `eval/p2p_rate`, `eval/num_examples`, `eval/total_cost_usd`, `eval/cost_per_fix`, hierarchical `eval/{model}/{variant}/{template}/latency_p50` and `latency_p95`; `cost/*` at finish | W&B, Evaluation dashboard. Langfuse per-example traces (`trace_generation`) |
| Serving | `inference/telemetry.py` flush loop (`run_flush_loop`, `log_cold_start`); request records via `inference/serve.py` | `serve/request_count`, `serve/error_rate`, `serve/ttfb_p50_ms`, `serve/ttfb_p95_ms`, `serve/latency_p50_ms`, `serve/latency_p95_ms`, `serve/tokens_per_sec`, `serve/gpu_util`, `serve/cold_start_s`, `serve/cost_usd`, `serve/cost_per_inference_usd` | W&B, Serving dashboard. Langfuse sampled-success traces (`trace_request` via flush-loop drain) |
| Deploy | `.github/workflows/cd.yml` report step, then `scripts/log_deploy.py` | `deploy/status` (1 success, 0 failure), `deploy/duration_s` | W&B, Infrastructure/Cost dashboard |
| Cost | `observability/cost.py` (`estimate_cost_usd`, `log_run_cost`), called at train finish, eval finish and serving flush | `cost/cost_usd`, `cost/gpu_seconds`, `cost/rate_per_hour` | W&B, Infrastructure/Cost dashboard |

Key names are exactly `observability/metrics.py::METRIC_REGISTRY`. The evaluation hierarchical pattern covers only the `latency_p50` and `latency_p95` segment suffixes (for example `eval/qwen3-14b/baseline_14b/template_v1/latency_p50`).

## 3. Dual-write contract

One event has two legal representations:

| Store | Content | Scope |
| --- | --- | --- |
| W&B | Aggregated scalars only, never per-sample raw data (free-tier cost guard) | Every `{domain}/{metric}` registry key. Dashboards aggregate across runs |
| Langfuse | Per-call generation traces (prompt, completion, scores) | Evaluation: one trace per completed eval example, never sampled; the `prompt=` field carries the issue body, not the rendered prompt. Serving: sampled successes only, errors are not traced. Training: no Langfuse path |

Cross-links: evaluation traces carry `run_id` and `instance_id` (plus prompt template and variant) in `trace_generation(metadata=...)`, so the same example is addressable in W&B as an aggregate series and in Langfuse as a per-call trace. Serving traces are drained within the long-lived serving run and carry template name plus timing and `output_tokens` metadata.

Serving sampling, stated exactly because earlier docs got it backwards: `_record_and_trace` in `inference/serve.py` (line 276) returns immediately when `rec.error` is set. Errors are therefore recorded as metrics (`error_rate`, `error_type`, `status`) and are not traced. Successful requests are traced with probability `telemetry_trace_sample_rate` (default 0.1 in `inference/config.py`): the guard is `if rec.error or random.random() >= config.telemetry_trace_sample_rate: return`. The trace itself is an O(1) append on a bounded deque (`_trace_queue`, `maxlen=500` in `inference/telemetry.py`); Langfuse IO happens in the background flush loop (`_drain_trace_queue`), never on the hot path. A full queue drops the oldest traces rather than blocking requests, which is the deliberate trade-off: bounded memory and latency over complete traces. Evaluation traces are never sampled, one per completed example, because every example counts toward F2P and P2P scoring and prompt comparison. Training has no Langfuse path.

Two honest limits on the traces themselves. Eval traces record `prompt=` as `example.issue_body`, the problem statement, not the rendered prompt the model saw, because the rendered text is not in the harness scope at trace time. And serving traces record no prompt text at all (model, timing, output tokens), so a serving trace cannot reconstruct what was asked. Both are known gaps, documented here rather than smoothed over.

## 4. Structured JSON logging

`observability/logging.py::JsonFormatter` emits one JSON object per line: `{"ts": ISO8601-UTC, "level", "logger", "msg", ...extras}`. Extras are any non-standard `LogRecord` attributes passed via `extra={...}`. The codebase convention is `extra={"event": ..., "run_id": ...}`. The `msg` stays lazily formatted.

```json
{"ts": "2026-08-07T14:23:11.482713+00:00", "level": "INFO", "logger": "training.qlora_trainer", "msg": "training run started", "run_id": "swe-qwen-20260807-1423", "event": "train_start"}
```

Enable and disable:

| Call | Effect |
| --- | --- |
| `configure_logging(json=True)` (default, `level=logging.INFO`) | Root handler with `JsonFormatter`, production and container stdout |
| `configure_logging(json=False)` | Human-readable `%(asctime)s [%(levelname)s] %(name)s: %(message)s`, local dev |

Details:

- The `logging.basicConfig` call sites were replaced with `configure_logging(...)` (data_engineering, evaluation, scripts, training and inference container mains). Loggers from `logging.getLogger(__name__)` inherit the root handler automatically.
- `configure_logging` is idempotent-friendly: if the root logger already has handlers it re-formats them in place instead of stacking a second handler.
- Unserialisable extras fall back to `str(value)`, so a bad value can never break the log line.
- There is no `google-cloud-logging` SDK integration: `configure_logging()` emits JSON lines to stdout, which land in the Modal container logs. GCP Logging exists only as the IAM grant `roles/logging.logWriter` on the Modal runner service account.

## 5. Metric registry contract

`observability/metrics.py::METRIC_REGISTRY` is the single source of truth: one namespace per domain, flat `{domain}/{metric}` keys, plus eval's hierarchical suffix pattern `eval/{model}/{variant}/{template}/latency_p50` or `latency_p95`. The registry holds 49 keys in eight domains: serve 11, sweep 9, train 7, eval 7, cost 3, data 4, deploy 2, promote 6. Enforcement is belt-and-braces:

| Check | Where | Failure mode |
| --- | --- | --- |
| `assert_registered(metrics)` | `log_metrics()` and `scripts/log_deploy.py::build_payload` | `KeyError` naming the offending key |
| `test_all_wandb_log_keys_registered` | CI `lint-and-test` | `tests/observability/test_telemetry_contract.py`: a pure-AST walk over the emission sites; every `wandb.log({...})` or `log_metrics({...})` dict literal must use a `METRIC_REGISTRY` key (`run_pipeline.py` legacy `stage_*`, `dedup_*` and `clean_*` scalars are explicitly out of scope). Any key outside the registry fails the PR |
| `test_panels_spec_subset_of_registry` | CI `lint-and-test` | Every key in `dashboards.py::PANELS` must be registered. `assert_panels_registered()` rechecks at build time too |

The plan's clutter guard caps each domain at roughly five to seven keys. The registry table is the cap: nothing outside it may be emitted. Serve carries the full flush-loop set (11 keys). Eval adds the two hierarchical latency patterns as one entry each.

To add a key: edit `METRIC_REGISTRY` (or reuse an existing key, which is preferable), add the emission site, and let the CI contract test prove the keys match. Removing a key breaks `build_payload` and any dashboard panel referencing it loudly rather than silently.

On the dashboard side, `observability/dashboards.py::PANELS` pins 26 panels across the four dashboards (Training 5, Evaluation 6, Serving 8, Infrastructure/Cost 7). See `docs/observability/dashboards.md`.

Eval hierarchy: `_is_eval_hierarchical` accepts any `eval/` key with at least three segments whose last segment is `latency_p50` or `latency_p95`, governed by `_MIN_EVAL_SEGMENTS = 3` in `observability/metrics.py`. The harness emits per-repo permutation strings, and the dashboard spec only ever writes the wildcard form `eval/*/latency_p50`.

## 6. SLO layer

`observability/slo.py` operationalises the serving success criteria with no new metric keys, derived from the existing `serve/*` collector summary. The targets carry deliberate headroom above the measured warm path (about 4.9 seconds time to first byte p50 at concurrency 1) and the measured cold start (about 140 to 150 seconds), per `docs/planning/SERVING-BENCHMARK-REPORT.md` (measured aggregate time to first byte p50 14,434.9 ms including cold starts):

| SLO | Target | Basis |
| --- | --- | --- |
| Time to first byte p50 | at most 25,000 ms (`SLO_TARGETS["ttfb_p50_ms"] = 25_000.0`) | Headroom over the measured warm-path p50 |
| Cold start | at most 180 seconds (`SLO_TARGETS["cold_start_s"] = 180.0`) | Headroom over the measured 140 to 150 second cold start |

Mechanics, all in the flush loop (`inference/telemetry.py::run_flush_loop`):

- Attainment per flush: `attainment(summary)` returns 1.0 if `summary[key] <= target`, else 0.0, for each SLO key present in the collector summary. In practice the loop tracks `ttfb_p50_ms`; `cold_start_s` is scored when a cold-start measurement lands in the summary and is rendered against the 180 second target on the Infrastructure dashboard.
- Error-budget maths: budget is 1 percent (99% SLO). Consumed per flush interval is `(1 - attainment) * (flush_interval_s / window_s)`; `burn_rate` sums consumption across the trailing 3600 second window and divides by the budget.
- Levels: `burn_level` returns `None` (healthy) when fewer than 10 samples exist (a min-sample guard against low-traffic noise), WARN at or above 1x the window budget, ERROR at or above 5x (the budget would drain in about six days at that pace).
- Alert: `maybe_alert_burn` fires `wandb.alert` (title `SLO error budget burn rate {level}`) only while a W&B run is active.
- OTel v2 replaces this heuristic with proper SLO tooling.

Failure mode: with low traffic the min-sample guard suppresses burn alerts entirely, so a quiet endpoint can breach time-to-first-byte without paging. The SLO panel still shows the raw series; the alert is what goes quiet.

## 7. Alerts

Email via `wandb.alert`, configured once in the W&B UI (project, alerts, notification destination). Fired from the flush loop, per flush, when the collector summary tripped a threshold and the window has requests (`count > 0`):

| Condition | Alert |
| --- | --- |
| `error_rate > ServeConfig.alert_error_rate_threshold` (0.10) | `serve/error_rate above threshold`, level error |
| `ttfb_p95_ms > ServeConfig.alert_ttfb_p95_threshold_ms` (2000) | `serve/ttfb_p95 above threshold`, level warn |
| SLO burn at or above 1x or 5x budget | `SLO error budget burn rate WARN` or `ERROR` (section 6) |

`wandb.alert` only fires while a run is active; this works because the serving run is long-lived. CI eval runs are already gated by the quality gate, so no alert duplication. A Slack webhook is deferred.

## 8. Cost tracking

Estimate-first, with no Modal usage API dependency:

```text
cost_usd = gpu_seconds / 3600 * rate_per_hour
```

`rate_per_hour` is looked up by GPU type in `config/observability.yaml` (`a10g-24gb: 1.0`, `a100-40gb: 2.0`, `a100-80gb: 2.5`, `h100-80gb: 4.0`, `default: 2.0`), overridable by `OBSERVABILITY_RATE_PER_HOUR` (wins when set and parseable). Unparseable or missing config falls back to `DEFAULT_RATE_PER_HOUR = 1.0`. `config/observability.yaml` carries only this GPU rate table: trace sample rate, W&B entity and project names live in Python config (`inference/config.py` `telemetry_trace_sample_rate = 0.1`; `evaluation/config.py`).

| Caller | Emits | Meaning |
| --- | --- | --- |
| Training finish (`qlora_trainer.py`) | `cost/cost_usd`, `cost/gpu_seconds`, `cost/rate_per_hour`, `train/cost_usd` | Train duration times rate |
| Eval finish (`harness.py::_log_finish_scalars`) | `cost/*` trio, `eval/total_cost_usd`, `eval/cost_per_fix` | Eval wall time times rate (rate from `inference_gpu` config). `cost_per_fix = total_cost_usd / max(f2p_passes, 1)`, so zero F2P passes is guarded rather than a division by zero |
| Serving flush loop | `serve/cost_usd` (uptime times rate), `serve/cost_per_inference_usd` | Container uptime since loop start times rate, divided by request count |

Every `cost/*` emission logs `rate_per_hour` alongside, so each number is auditable. The Infrastructure dashboard accumulates `cost/cost_usd` and `cost/gpu_seconds` across runs (sum aggregation). Deploy cost is tracked by the CI to `log_deploy.py` loop below.

## 9. Deploy telemetry

Three steps in `.github/workflows/cd.yml`:

1. Record deploy start (`if: always()`): writes `DEPLOY_START_EPOCH`, anchored before the deploy so even a failed install still anchors the clock.
2. Deploy the serving endpoint (`id: deploy`): `uv run modal deploy -m inference.modal_serve`.
3. Report deploy telemetry (`if: always()`): maps `steps.deploy.outcome` to `STATUS` (1 success, 0 failure), computes `DURATION = now - DEPLOY_START_EPOCH`, then runs `uv run python scripts/log_deploy.py --status "$STATUS" --duration-s "$DURATION" --sha "${{ github.sha }}"`.

`log_deploy.py` logs the two registered keys (`deploy/status`, `deploy/duration_s`) to a short-lived `wandb.init(project=swe-qwen, job_type="deploy")` run using the `WANDB_API_KEY` provisioned in CI. `build_payload` is pure and `assert_registered`-checked, so the CI contract test covers it without credentials. The commit SHA goes in the run config, not as a metric (it is not a registered key).

`if: always()` on the report step is deliberate: a failed deploy must still emit, because the red dot on the dashboard is the point. The Infrastructure dashboard shows the full loop: code push, CI gate, `deploy/status` plus `deploy/duration_s`, and cold-start trend against the SLO target imported from `observability/slo.py`.

Gating, stated factually: `cd.yml` plan jobs run only when `vars.ENABLE_TF_PLAN == 'true'`, and apply plus deploy jobs run only when `vars.GCP_DEPLOY_ENABLED == 'true'` and the event is not a pull request. Deploy telemetry from a run where the gate was off therefore proves the reporting path works, not that a deploy happened.

## 10. v2 upgrade path

OpenTelemetry plus Prometheus and Grafana slot in behind the same registry. OTel instrumentation emits the same canonical `{domain}/{metric}` keys, so dashboards and alerts keep working while the transport (W&B scalars plus Langfuse traces, moving to OpenTelemetry spans and metrics) evolves. OTel also replaces the heuristic SLO burn model with proper SLO tooling. The JSON-log schema and the registry contract are intentionally transport-agnostic, so the migration is additive.
