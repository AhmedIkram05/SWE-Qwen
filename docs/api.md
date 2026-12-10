# API Reference: OpenAI-Compatible Inference

SWE-Qwen serves an OpenAI wire-compatible API on Modal (`POST /v1/chat/completions`) with optional SSE streaming and per-request LoRA adapter switching. Any OpenAI SDK or `curl` client works without changes to client code.

- Base URL: `https://<your-workspace>.modal.run` (dev: `https://<your-workspace>--swe-qwen-serve.modal.run`)
- Auth: Bearer token (`MODAL_SERVE_TOKEN`), compared with `hmac.compare_digest`, read lazily per request, fail-closed. A missing env var or a missing header returns `401`.
- Implementation: `inference/openai_compat.py` (wire format and model resolution) plus `inference/serve.py` (FastAPI app).
- Library surface: the serve image pins `vllm>=0.26,<0.29` (`inference/modal_serve.py`). `pyproject.toml` allows `vllm>=0.26,<0.35` on Linux. Quote the surface you mean.

---

## 1. Endpoints

| Method | Path | Auth | Description |
| ------ | ---- | ---- | ----------- |
| `POST` | `/v1/chat/completions` | Bearer | Chat completion; streaming via SSE when `"stream": true` |
| `GET` | `/health` | none | Liveness; returns serving model and engine |

`/health` response:

```json
{
  "status": "ok",
  "model": "Qwen/Qwen3-14B-AWQ",
  "engine": "VLLMEngine"
}
```

The `model` field reports `config.serving_hf_id`. For a plain-base model with no pre-quantised serving base that value is the empty string (`""`). Clients must treat an empty health model as valid and must not expect the registry `hf_id` there.

GPU selection happens at Modal import time, before any request: `SERVING_GPU` in the environment wins verbatim; otherwise the serving model's registry `gpu_mapping` tier maps to a spec (A100-80GB for `qwen3-14b`); otherwise `A10G:1`. CD substitutes `vars.SERVING_GPU` and defaults it to `A10G:1`, so a deployed endpoint can run a different GPU from the registry default.

---

## 2. Request

### `POST /v1/chat/completions`

```json
{
  "model": "qwen3-14b:higher_rank_14b",
  "messages": [
    { "role": "system", "content": "You are an expert software engineer." },
    { "role": "user", "content": "Fix this failing test.\n\n```python\ndef test_reverse():\n    assert reverse([1, 2, 3]) == [3, 2, 1]\n```\n" }
  ],
  "temperature": 0.1,
  "top_p": 0.95,
  "max_tokens": 1024,
  "stream": false,
  "stop": ["```"],
  "repetition_penalty": 1.05
}
```

### Fields

| Field | Type | Default | Notes |
| ----- | ---- | ------- | ----- |
| `model` | `string` | none | Required. See model resolution below |
| `messages` | `array<{role, content}>` | none | Required. `role` is `system`, `user` or `assistant` |
| `temperature` | `number` | `0.1` | Sampling temperature |
| `top_p` | `number` | `0.95` | Nucleus sampling |
| `max_tokens` | `int` or `null` | `null` | Max completion tokens; `null` uses the server default, capped by the registry context window |
| `stream` | `boolean` | `false` | When `true`, respond with SSE chunks |
| `stop` | `string`, `array<string>` or `null` | `null` | Stop sequences |
| `repetition_penalty` | `number` or `null` | `null` | Non-standard passthrough to vLLM |
| `swe_bench` | `object` or `null` | `null` | Non-standard: server-side SWE-bench issue assembly, used by the eval harness |

Unknown and extra fields are ignored (`model_config.extra = "ignore"`), so newer OpenAI SDKs keep working.

### Model resolution

The `model` field resolves through `resolve_engine_model` in `inference/openai_compat.py`:

| Value | Result |
| ----- | ------ |
| `qwen3-14b` | The configured default variant (the champion LoRA adapter, pinned by `SERVING_DEFAULT_VARIANT` when set); the raw base model with no adapter only when no default variant is configured |
| `qwen3-14b:<variant>` | Base plus LoRA adapter for `<variant>` |
| `model-qwen3-14b-<variant>` | W&B artifact name form, base plus LoRA adapter for `<variant>` |
| `<variant>` (bare) | Base plus LoRA adapter for `<variant>`, when the variant is registered |

An unknown model or variant returns `404` `model_not_found`. A known variant whose adapter cannot be resolved also returns `404` `model_not_found`, raised as `ModelNotFoundError` (`inference/openai_compat.py:172`). The server never silently serves the base model under the requested variant's label: a client that asked for `qwen3-14b:higher_rank_14b` and got no adapter gets an error, not base-model completions wearing the adapter's name. Serving the plain base is available only by asking for a model with no variant resolved (bare key with no default variant configured).

---

## 3. Responses

### 3.1 Non-streaming (`200 OK`)

```json
{
  "id": "chatcmpl-1f2e3d4a5b6c",
  "object": "chat.completion",
  "created": 1710000000,
  "model": "Qwen/Qwen3-14B-AWQ",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "diff --git a/tests/test_reverse.py ..." },
      "finish_reason": "stop"
    }
  ],
  "usage": { "prompt_tokens": 214, "completion_tokens": 96, "total_tokens": 310 }
}
```

### 3.2 Streaming (`200 OK`, SSE)

`stream: true` returns an SSE stream of `data:` frames. Sequence:

1. Role chunk: `{"object":"chat.completion.chunk","choices":[{"delta":{"role":"assistant"}}]}`
2. Content chunks: `{"object":"chat.completion.chunk","choices":[{"delta":{"content":"diff "}}]}`
3. Final chunk: `{"object":"chat.completion.chunk","choices":[{"delta":{},"finish_reason":"stop"}]}`
4. Termination: `data: [DONE]`

Each chunk is flushed as a complete `data: <json>` frame followed by a blank line (SSE via `sse-starlette`). Content is chunked on whitespace-delimited segments, not token by token. Time to first byte is recorded at the first chunk.

### 3.3 Errors

`401` uses a FastAPI-style `detail` body, not the OpenAI envelope, and 401s are not recorded in telemetry:

```json
{ "detail": "invalid or missing bearer token" }
```

All other errors use the OpenAI shape:

```json
{
  "error": {
    "message": "model 'qwen3-14b:does-not-exist' not found",
    "type": "invalid_request_error",
    "param": null,
    "code": "model_not_found"
  }
}
```

| HTTP | Shape | Type | Trigger |
| ---- | ----- | ---- | ------- |
| `401` | FastAPI `detail` | none | Missing or invalid Bearer token (fail-closed, constant-time compare); not recorded in telemetry |
| `422` | OpenAI envelope | `invalid_request_error` | Payload fails Pydantic validation |
| `404` | OpenAI envelope | `invalid_request_error`, code `model_not_found` | Unresolvable `model` string, unknown variant, or known variant with an unresolvable adapter (`ModelNotFoundError`) |
| `500` | OpenAI envelope | `server_error` | Engine or generation failure |

Errors are recorded as telemetry metrics (error type and status on the `RequestRecord`) but they are not traced to Langfuse. See section 7.

Request IDs use the OpenAI convention: `chatcmpl-` plus 12 hex characters.

---

## 4. Engines

| Engine | Selection | Behaviour |
| ------ | --------- | --------- |
| `VLLMEngine` | `SERVING_STUB=0` | vLLM `AsyncLLMEngine` over the resolved serving base (for `qwen3-14b`, AWQ int4 `Qwen/Qwen3-14B-AWQ`), `enable_lora=True`, `max_lora_rank=64`, `gpu_memory_utilization=0.85`, `max_num_seqs=16`, `max_model_len` from the registry `context_window` (32768 for `qwen3-14b`), `enforce_eager=False`. The `quantization` kwarg applies only when the registry entry has a `serving_hf_id`. Per-request `LoRARequest` with int id 1. The engine is a process singleton keyed by engine model id, not by variant |
| `StubEngine` | default unless `SERVING_STUB=0` | Deterministic fake: `stub[{lora_name or "base"}]: ...` plus the prompt tail. No GPU. Used by tests and by `uvicorn inference.serve:app` |

### Prompt assembly

- LoRA requests use the raw `### Response` continuation prompt (system prompt, blank line, user text), with the first `### Response` marker rewritten to `/no_think\n### Response` when the registry `prompt_behavior.no_think` flag is set. This soft switch applies at inference only.
- Base requests use the tokenizer chat template with `enable_thinking=False`, only for thinking-flagged models.

`/no_think` is never inserted by training or evaluation. The contract constant `NO_THINK_POLICY = "inference_wrapper_only"` pins it to the inference wrapper.

### Adapter resolution

For a request with a variant, the server checks `models/checkpoints/{variant}` locally first, then downloads the W&B artifact `model-{key}-{variant}:latest`. The first request per variant pulls and caches the adapter on the `serve-model-cache` Modal volume, so later requests need no engine restart. The local adapter file (`adapter_model.safetensors` inside a variant directory) is about 490 MB. If neither location resolves, `resolve_engine_model` raises `ModelNotFoundError` and the request returns `404`; the base model is not substituted.

### Failure modes

- Wrong GPU at deploy: CD defaults `SERVING_GPU` to `A10G:1` while the registry tier for `qwen3-14b` maps to A100-80GB. A deploy that forgets the variable runs the 14B AWQ base on the smaller GPU. Check the Modal app's GPU spec after deploy.
- Empty health model: a plain-base deployment reports `"model": ""` from `/health`. Dashboards and probes must handle that value.
- Adapter missing: a known variant with no local directory and no W&B artifact returns `404 model_not_found`, repeatedly, until the artifact exists. The error is deliberate; serving the base under the variant's name would return the wrong model's completions silently.

---

## 5. Example Clients

### cURL

```bash
curl -s https://<workspace>.modal.run/v1/chat/completions \
  -H "Authorization: Bearer $MODAL_SERVE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-14b:baseline_14b",
       "messages":[{"role":"user","content":"Write a pytest for a queue implementation."}]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="https://<workspace>.modal.run/v1", api_key="modaltoken")
resp = client.chat.completions.create(
    model="qwen3-14b:higher_rank_14b",
    messages=[{"role": "user", "content": "Explain what F2P means in SWE-bench."}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="")
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="qwen3-14b:baseline_14b",
    base_url="https://<workspace>.modal.run/v1",
    api_key="modaltoken",
)
```

---

## 6. Deployment and Local Dev

```bash
# Local: FastAPI with StubEngine (no GPU, deterministic)
uvicorn inference.serve:app --reload          # SERVING_STUB defaults to 1

# Modal dev: hot reload, scale to zero
modal serve inference.modal_serve

# Modal prod: deploy a persistent endpoint
modal deploy inference.modal_serve

# Preflight GPU smoke before deploy (needs MODAL_WEB_URL and MODAL_WEB_TOKEN)
python scripts/preflight_serve.py
```

Deployment is wired into CI: `cd.yml` deploys the serving app on merge to `main` (Modal), gated by `GCP_DEPLOY_ENABLED` and never on pull requests. It substitutes `SERVING_GPU` from `vars.SERVING_GPU` (default `A10G:1`) and `SERVING_BASE_MODEL` from the workflow configuration. `SERVING_GPU` is read at Modal import time by `inference/modal_serve.py`, so it must be present in the deploy environment, not set per request. The `ServeConfig` in `inference/serve.py` reads the remaining `SERVING_` prefixed env vars, including `SERVING_DEFAULT_VARIANT` and `SERVING_GPU_TYPE` (the `gpu_type` field).

---

## 7. Telemetry

Each recorded request emits a `RequestRecord` (`inference/telemetry.py`):

| Field | Meaning |
| ----- | ------- |
| `ts` | `time.time()` at request completion |
| `model` | The `model` string as sent by the client |
| `stream` | Whether the request streamed |
| `ttfbs_ms` | Time to first streamed byte (streaming only) |
| `latency_ms` | End-to-end request latency |
| `output_tokens` | Completion tokens |
| `error`, `error_type`, `status` | Failure classification (404, 422 and 500 are recorded; 401 is not) |

Metrics flow to W&B (latency and cost per inference). Langfuse tracing covers sampled successes only: `_record_and_trace` in `inference/serve.py` returns immediately when the record carries an error, so errors are recorded as metrics and are never traced. Successful requests are traced at `telemetry_trace_sample_rate` (default 0.1) through a bounded in-process queue (`deque(maxlen=500)`) drained by the background flush loop. The default in `inference/config.py` is `telemetry_trace_sample_rate = 0.1`.
