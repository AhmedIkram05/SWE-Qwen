---
language:
  - en
license: apache-2.0
base_model: Qwen/Qwen3-14B
tags:
  - swe-bench
  - code
  - qwen
  - qlora
  - peft
  - software-engineering
pipeline_tag: text-generation
library_name: peft
---

# SWE-Qwen: Qwen3-14B `higher_rank_14b` (software-issue resolution)

`SWE-Qwen-qwen3-14b-higher_rank_14b` is a QLoRA fine-tune of Qwen3-14B for automated software-issue resolution: given a GitHub issue, it generates a patch that flips `FAIL_TO_PASS` tests and preserves `PASS_TO_PASS` tests inside the real repository.

## Model description

- Base model: [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B) (Apache-2.0)
- Method: QLoRA (4-bit NF4) via Unsloth plus FlashAttention 2.8.3, trained on Modal serverless A100-80GB
- Adapter: `higher_rank_14b`, LoRA r32, alpha 64, lr 2e-5, 1 epoch, bf16, `paged_adamw_8bit`, cosine (warmup 0.03), weight decay 0.01. The recorded run trained at the A100-80GB override window (sequence length 8,192, batch 8 by 2) because the GPU override replaces the YAML base shape (4,096, batch 1 by 16 for this variant). Current code sets `packing: false` and forces it in every GPU override; the recorded run packed via Unsloth, which is why 3,000 capped examples became 1,214 packed examples. Read the training details below for the run that produced this adapter, not the current config defaults.
- Training data: the recorded champion run used a 3,000 row cap (`--max-train-samples 3000`) drawn from the tokenized SWE-bench train split (14,833 tokenized examples in total). It did not train on all 14,833. Tokenization dropped over-length records rather than truncating them.
- Full platform: [github.com/AhmedIkram05/SWE-Qwen](https://github.com/AhmedIkram05/SWE-Qwen)

## Evaluation results

Execution-based evaluation inside official SWE-bench Docker images on a 100-instance sample (seed 42) of the recorded 2,313 record golden set. Statistics: Wilson 95% CI per rate, McNemar plus paired bootstrap for champion selection. The receipt in `assets/results.txt` records `n_boot=1,000` for the bootstrap; the code default today is 10,000.

<p align="center"><img src="../assets/media/eval-f2p-p2p.png" alt="Execution-based evaluation, F2P and P2P per variant" width="700"/></p>

| Variant | F2P (95% Wilson CI) | P2P | Latency | Flaky | Note |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-14B (base) | 2.46% (0.8 to 7.7%) | 28.54% | 10.04 s | 0.06% | rejected: p2p under 90%, f2p under 15% |
| baseline_14b (r16) | 12.30% (7.2 to 20.2%) | 85.90% | 9.47 s | 0.03% | rejected: p2p under 90% |
| higher_rank_14b | **17.20% (11.1 to 25.8%)** | **90.10%** | **8.92 s** | **0.01%** | champion |
| higher_lr_14b | 14.80% (9.1 to 23.1%) | 87.60% | 9.12 s | 0.02% | rejected: p2p under 90% |

Champion against base: F2P 2.46% to 17.20% (a factor of seven), P2P 28.54% to 90.10% (a gain of 61.6 points). McNemar p is about 6e-05 on the paired 100 instances, and the paired-bootstrap 95% CI lower bound is greater than zero. The champion also clears both absolute promotion floors (F2P at least 15%, P2P at least 90%) under the four-condition gate in `promotion/rules.py`.

Golden-set caveat: the recorded golden set (2,313 records, 16 repos, sourced by SWE-bench provenance from verified, test and dev) overlaps the training, validation and test splits by `issue_id` (train 671, val 1,418, test 224). It was not held out from training. Every number above was measured on that pool, so absolute rates carry that caveat even though the comparison across variants is paired on identical instances. Current code cannot reproduce that artifact: its default builds golden from the 889 record test split and raises on train overlap. Full detail is in the SWE-Qwen repository docs (`docs/dataset.md`, `docs/deep-dives.md`, `docs/evaluation.md`).

## Training details

One recorded comparison run per variant on one A100-80GB budget, each capped at 3,000 rows:

- Champion `higher_rank_14b`: 3,000 capped examples packed by Unsloth into 1,214 examples, 76 steps, 4,708 seconds (about 1.3 hours), `train_loss` 0.627 with last logged loss 0.5843 (`logs/modal-higher_rank_14b-20260806-030415.log`). Packing was on for this recorded run; current code forces `packing: false`.
- Baseline `baseline_14b`: 4,214 seconds, `train_loss` 0.6472 in its log. Those two numbers belong to the baseline, not to this champion.
- A full epoch over the tokenized 14,833 train examples at effective batch 16 would be about 927 steps and sits near the five hour Modal timeout. No evaluated variant trained on the full tokenized split.
- Prompts are versioned Jinja2 templates shared with inference, so there is no silent prompt drift between runs.
- Full experiment history: Weights and Biases (`model-qwen3-14b-{variant}`), and the logs named above in the repository.

## Usage

Serve with vLLM (AWQ base plus per-request LoRA swap, OpenAI-compatible):

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3-14B-AWQ", enable_lora=True)
params = SamplingParams(temperature=0.2, max_tokens=2048)
out = llm.generate(
    ["<full prompt: system + issue>"], params, lora_request=...
)  # adapter via LoRARequest
```

## Limitations and licence

Fine-tune shares the base model's licence (Apache-2.0). Benchmarks target the curated SWE-bench subset (Python); latency was measured on warm Modal A100-80GB pull-through caching. The eval pool caveat above applies to the absolute rates. Eval harness and full audit trail: see the [SWE-Qwen](https://github.com/AhmedIkram05/SWE-Qwen) repository.
