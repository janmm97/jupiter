---
name: jupiter
description: Use Jupiter to classify text, score ordered levels, estimate yes/no probabilities, or rerank candidate documents through a local System One API. Use when integrating Jupiter or running structured decisions with it.
---

# Jupiter

Check `GET /v1/models` on the user's Jupiter server (default `http://127.0.0.1:8000`). Read the model name and description to identify the active mode. Send `Authorization: Bearer <key>` from `JUPITER_API_KEY` when configured. Keep keys out of examples, logs and shell history.

If a local server is needed, use the project's virtual environment. Install from [the Jupiter repository](https://github.com/janmm97/jupiter) with `python -m pip install .` in the checkout. Run `jupiter serve` for decisions or `jupiter rerank` for retrieval. First use downloads weights. Check for `JUPITER_API_BASE` and legacy `QUICKVERDICT_API_BASE` before launching a classifier for private data. These settings forward inputs to another backend. Use only destinations the user authorized.

## Classify one state

POST JSON to `/v1/systemone`. Group questions about the same state in one request. Use distinct, stable IDs and keep untrusted input inside `state`. The server selects the model at startup.

```json
{
  "model": "jupiter",
  "state": "I was charged twice. Can you refund the second charge?",
  "questions": {
    "team": {"type":"choice","criteria":{"billing":"payments or refunds","delivery":"shipments","other":null}},
    "urgency": {"type":"score","criteria":["routine","time sensitive","blocked"]},
    "refund": {"type":"noul","instructions":"Does the customer explicitly request a refund?"}
  }
}
```

Read `answers[id]`. Choice returns the winning `choice` and label probabilities. Score returns a fractional, zero-based expected `score` with a legend. Noul returns the probability of yes in `noul`. Keep probabilities numeric. Apply the user's threshold or report the probability. Use held-out examples to set automated thresholds.

## Rerank a shortlist

POST JSON to `/v1/rerank` on a rerank server. Supply the original query and candidate texts. For Qwen3, set `instruction` for a domain-specific definition of relevance. For `jupiter rerank --model lexical`, use precise search terms and omit `instruction`.

```json
{"query":"Where is retry delay set?","documents":["Set retry_ms in client.toml.","Run pytest."],"top_n":1}
```

Map each `results[].index` back to the original zero-based list, preserving source paths or IDs. Higher `relevance_score` ranks first. Qwen3 returns logit differences and lexical mode returns weighted term overlap. Read the selected sources before citing them.

On 404 verify the server mode. On 422 inspect `detail` and fix the request. On context overflow, shorten or split the inputs and disclose any omitted content. On 502 check backend logprob support. Report failed inference explicitly and keep examples distinct from measured results.
