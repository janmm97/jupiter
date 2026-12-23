# Jupiter · Local LLM classification and document reranking

<img src="docs/assets/jupiter-logo.svg" alt="Jupiter icon and wordmark" width="420">

[![CI](https://github.com/janmm97/jupiter/actions/workflows/ci.yml/badge.svg)](https://github.com/janmm97/jupiter/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)

**Jupiter is an open-source Python server for classifying text, scoring ordered criteria and reranking search results on your own hardware.** It runs locally with PyTorch and Hugging Face models. Use the TypeSafe System One text API for structured decisions or the lexical and Qwen3 rerankers to sort candidate documents for retrieval-augmented generation (RAG).

[Install Jupiter](#install-jupiter) · [Coding agent skill](#install-the-jupiter-skill-for-coding-agents) · [API examples](#classify-text-with-the-system-one-api) · [Benchmarks](#benchmarks) · [Migration](#migrate-from-quickverdict)

| What do you need? | Start with | Read from the response |
| --- | --- | --- |
| Route a ticket to a team | `jupiter serve` · Choice | Winning label and a probability for each option |
| Rate urgency on an ordered scale | `jupiter serve` · Score | Expected zero-based level, legend and probabilities |
| Check whether a customer requested a refund | `jupiter serve` · Noul | Probability of yes, from 0 to 1 |
| Find the most relevant snippets for a query | `jupiter rerank` | Original document indices, ranked by relevance |

## Install Jupiter

Use Python 3.10 or newer. Select the [PyTorch build for your hardware](https://pytorch.org/get-started/locally/) before installing Jupiter if you need a particular GPU build.

```bash
git clone https://github.com/janmm97/jupiter.git
cd jupiter
python -m venv .venv
source .venv/bin/activate
python -m pip install .
jupiter serve
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The first start downloads model weights. The default classifier on CPU and small GPUs is Qwen2.5-1.5B-Instruct (~3 GB download). Pin a model with `jupiter serve --model Qwen/Qwen2.5-1.5B-Instruct` to control the download on larger GPUs.

Check the running server in a second terminal with `curl http://127.0.0.1:8000/v1/models`. Both modes bind to loopback by default. Run them on separate ports if you have memory for both models.

## Install the Jupiter skill for coding agents

From the project where you use your agent, run the [skills CLI](https://github.com/vercel-labs/skills) and select your agent.

```bash
npx skills add janmm97/jupiter --skill jupiter
```

For a manual install, copy the [jupiter folder](skills/jupiter) into your agent's skills directory, such as `~/.codex/skills/jupiter/` or `~/.claude/skills/jupiter/`. The skill provides API instructions. Install and start the Python server separately.

Try this with a running classifier.

> Use Jupiter to classify “I paid twice. Please refund the second payment.” into billing, shipping or other. Return the probabilities and check whether the customer asked for a refund.

## Classify text with the System One API

Send several questions about one state in a single `POST /v1/systemone`. The state can be a string, JSON object or array. The model loaded at startup serves every request.

```bash
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "jupiter",
    "state": {"ticket": "I paid twice. Please refund the second payment."},
    "questions": {
      "team": {"type": "choice", "criteria": {"billing": "payments or refunds", "shipping": "delivery", "other": null}},
      "urgency": {"type": "score", "criteria": ["routine", "urgent", "blocked"]},
      "refund": {"type": "noul", "instructions": "Does the customer explicitly request a refund?"}
    }
  }'
```

Read `answers.team.choice` and `answers.team.probabilities` for routing. A Score can be fractional because it averages level indices by probability. Read `answers.refund.noul` for the probability of yes. Choose automation thresholds using labeled examples from your application.

### Can I use the TypeSafe Python SDK with Jupiter?

Yes. Install `typesafe-sdk` and point the client at Jupiter. The integration test exercises Choice, Score, Noul and model listing through the [official Python client](tests/test_sdk_compat.py).

```python
from typesafe_sdk import Choice, Noul, TypeSafeClient

with TypeSafeClient(api_key="local", model="jupiter", base_url="http://127.0.0.1:8000") as client:
    result = client.system_one(
        {"ticket": "I paid twice. Please refund the second payment."},
        {
            "team": Choice(criteria={"billing": None, "shipping": None, "other": None}),
            "refund": Noul(instructions="Does the customer request a refund?"),
        },
    )
print(result.answers["team"].choice, result.answers["team"].probabilities)
```

Use your configured bearer key in place of `local` when authentication is enabled. Jupiter supports up to 255 Choice options locally, 10 Score levels, gzip and zstd bodies. Box questions and image assets are unsupported.

### Can I run Jupiter directly in Python?

```python
from jupiter.engine import Engine
from jupiter.schema import SystemOneRequest

engine = Engine("Qwen/Qwen2.5-1.5B-Instruct")
request = SystemOneRequest.model_validate({
    "model": "jupiter",
    "state": "Please refund the duplicate payment.",
    "questions": {"refund": {"type": "noul", "instructions": "Is a refund requested?"}},
})
print(engine.system_one(request.state, request.questions)["answers"]["refund"]["noul"])
```

## Rerank search results with lexical matching or Qwen3

Pass a shortlist from keyword or vector search. Choose one server for port 8001.

- **Exact terms and identifiers** — `jupiter rerank --model lexical --port 8001` runs on CPU without downloading model weights. It rewards shared terms that occur in fewer candidates and caps repetitions at their query frequency. Use it for names, citations and code identifiers.
- **Semantic relevance** — `jupiter rerank --port 8001` loads [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B). Only this mode accepts an optional `instruction` defining relevance.

```bash
curl http://127.0.0.1:8001/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Where is the retry delay configured?",
    "documents": ["Run the test suite with pytest.", "Set retry_ms in client.toml."],
    "top_n": 1
  }'
```

Each entry in `results` has a zero-based `index` into the original documents and a `relevance_score`. Lexical mode returns weighted term overlap. Qwen3 returns the yes logit minus the no logit. Higher scores rank first. Ties preserve input order. Omit `top_n` to get all results.

Both modes accept 1–512 documents. Qwen3 groups similar lengths to limit padding, evaluates only two output tokens and restores the original document indices. Qwen3 accepts up to 8 million expanded input characters. Each query and document pair must fit the model context. Reduce `--batch-tokens` from 2048 to limit batch memory. A single longer pair runs alone.

## Benchmarks

### How does Jupiter compare with TypeSafe Jev?

The [TypeSafe CLERC cookbook](https://docs.typesafe.ai/cookbooks/rerank_typesafe) evaluates whether a search system can recover a cited legal passage. For each of 40 queries, BM25 selects 30 of 3,565 passages. Top‑k measures the fraction of queries with the target among the first k results. One query moves the rate by 2.5 percentage points.

| Method | Top‑1 | Top‑5 | Top‑10 |
| --- | ---: | ---: | ---: |
| BM25 shortlist | 5% | 15% | 37.5% |
| QuickVerdict 0.1 · Qwen2.5-1.5B Noul, historical | 5% | 22.5% | 50% |
| Jupiter · Qwen3-Reranker-0.6B | 2.5% | 12.5% | 30% |
| Jupiter · lexical CPU | 17.5% | 25% | 55% |
| Jev · TypeSafe's published results | 30% | 57% | 65% |

**Jupiter's lexical mode found the target first for 7 of 40 queries and in the first ten for 22 of 40.** Jev leads on all three accuracy measures. We compared several methods on this slice before choosing the lexical scorer, so these results are exploratory.

| Jupiter reranker | Hardware | p50 per 30 documents | p90 per 30 documents |
| --- | --- | ---: | ---: |
| Lexical | Intel Core i7‑10750H | 7.54 ms | 8.55 ms |
| Qwen3-Reranker-0.6B, FP16 | RTX 3050 Laptop, 4 GB | 12.43 s | 16.27 s |

Each run scored 1,200 pairs locally. Timings cover ranking each shortlist and exclude model loading, BM25 retrieval and HTTP. The runs used PyTorch 2.11.0, Transformers 5.23.0 and BM25S 0.3.17. We did not time the hosted Jev API.

Qwen3 receives the query and the cookbook question as its retrieval instruction. Lexical mode uses the query alone. Jev answers a Noul question with explicit criteria for each pair. These are separate runs with different models and scoring formats. The [original results](https://github.com/janmm97/jupiter/blob/c60d919/README.md#benchmarks) also include the historical self-consistency test.

### What changed in classification latency?

Median request time in milliseconds, measured with FastAPI TestClient on an Intel Core i7‑10750H, two PyTorch threads, 2 warmups and 30 timed requests per case. This CPU microbenchmark uses a tiny random Qwen2 model to isolate processing overhead. Production model speed and predictive quality require separate measurement.

| Request | QuickVerdict `c60d919` | Jupiter, fresh inference | Jupiter, cache hit |
| --- | ---: | ---: | ---: |
| One Noul | 7.84 | 7.64 | 2.67 |
| Choice + Score + Noul | 15.57 | 10.35 | 2.81 |
| Eight identical Noul questions under different IDs | 17.01 | 8.43 | 2.80 |

The local classifier shares the state across questions, reuses identical prompts in the same request and projects only the required output rows for eligible single-token keys. Multi-token keys use sequence log-likelihood. The duplicate case processed 88 tokens, down from 242. Cache hits reuse a previous response and skip inference.

### Reproduce the measurements

```bash
python -m pip install -e ".[bench,dev]"
python bench/clerc_rerank.py --rerank --model lexical --out lexical.json
python bench/clerc_rerank.py --rerank --dtype float16 --batch-tokens 2048 --out rank.json
python bench/latency.py
python bench/latency.py --cache
```

For the CPU baseline, run the same latency script with `PYTHONPATH` pointing to the `src` directory of commit `c60d919`. For separate classifier benchmarks, run `python bench/clerc_rerank.py` or `python bench/consistency.py`. The CLERC script streams the dataset on its first run and caches the selected slice.

## Configuration and troubleshooting

### Which GPU and model does Jupiter use?

`jupiter serve --model auto` estimates a model size from visible memory. It considers CUDA (including ROCm), Intel XPU, Apple MPS and CPU, in that order. Multiple CUDA GPUs can share a model. Other processes and long inputs can reduce available memory.

| Approximate NVIDIA memory | Qwen2.5 Instruct model | Download |
| --- | --- | ---: |
| Under 7 GiB | 1.5B | 3 GB |
| 7–11 GiB | 7B, 4-bit | 15 GB |
| 12–22 GiB | 14B, 4-bit | 30 GB |
| 23–71 GiB | 32B, 4-bit | 66 GB |
| 72+ GiB | 32B, dense | 66 GB |

Automatic 4-bit loading requires NVIDIA and bitsandbytes. Other devices use dense weights. Choose a smaller model or reduce `--chunk-tokens` if a classifier request runs out of memory.

### Does Jupiter send my data to a remote service?

Local inference processes requests on your hardware. Setting `--api-base` or `JUPITER_API_BASE` forwards the classifier state and prompts to the configured backend. It must implement OpenAI-compatible chat completions with first-token `top_logprobs` and return bare answer keys. Remote Choice supports up to 26 options. Missing keys receive an estimated probability floor.

```bash
jupiter serve --api-base http://localhost:8080/v1 --model your-served-model --concurrency 8
```

Set `JUPITER_BACKEND_API_KEY` for outbound credentials and `JUPITER_API_KEY` for incoming bearer authentication. Export variables in your environment. See [example variables](.env.example) and [deployment notes](SECURITY.md).

### Are the probabilities calibrated?

Jupiter normalizes scores over the supplied answer keys. A high model probability can still be wrong. Evaluate calibration on labeled data before relying on a threshold. `--temperature` controls distribution sharpness (default 1). Choice averages up to three cyclic orderings to reduce position effects. Set `--permutations 1` to favor speed.

### How do I tune performance?

- Group questions about the same state in one call. `--chunk-tokens` defaults to 2048. `--compile` trades extra startup work for potential speedups on repeated workloads.
- Both servers accept `--cache-ttl 60` to reuse successful responses for 60 seconds. The default is off. Each process holds up to 1,024 responses and 16 MiB of response bodies. Entries expire on lookup or eviction. Identical decompressed JSON bytes produce a hit. The `x-jupiter-cache` header identifies hits and misses. A hit returns the original token counts.
- Use `--device`, `--dtype` or `--model` to override defaults. See `jupiter serve --help` and `jupiter rerank --help` for all options.

### Why did a request fail?

| HTTP status | Check |
| --- | --- |
| 400 | JSON syntax, context size, GPU memory or unsupported assets |
| 401 | Bearer key |
| 404 | Server mode and port |
| 413 | 32 MiB body limit before and after decompression |
| 422 | Request fields listed in `detail` |
| 502 | Remote backend availability, authentication and logprob support |

## Migrate from QuickVerdict

Jupiter was previously called QuickVerdict. Update your remote with `git remote set-url origin https://github.com/janmm97/jupiter.git`. Install from this checkout in a fresh virtual environment. The Python distribution is `jupiter-system-one`.

| Previous | Preferred |
| --- | --- |
| `quickverdict serve` | `jupiter serve` |
| `from quickverdict.engine import Engine` | `from jupiter.engine import Engine` |
| `QUICKVERDICT_*` | `JUPITER_*` |

Legacy commands, imports and environment variables work in this release. Nonempty Jupiter variables take precedence. The System One endpoint stays at `/v1/systemone`.

## Project

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [MIT license](LICENSE)

Jupiter is an independent project by [janmm97](https://github.com/janmm97). TypeSafe and Jev are referenced for API compatibility and benchmarking.
