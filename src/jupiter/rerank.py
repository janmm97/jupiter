"""Local Qwen3 reranking with length buckets and a two-token output head."""

import math
import re
import threading
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .engine import RequestError, default_device, default_dtype

DEFAULT_RERANKER = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_TASK = "Retrieve passages that answer the query."

# Qwen3-Reranker chat format, including its empty reasoning turn.
HEADER = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
          'and the Instruct provided. Note that the answer can only be "yes" or "no".'
          "<|im_end|>\n<|im_start|>user\n")
FOOTER = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _results(scores, top_n, tokens):
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
    return {"results": [{"index": i, "relevance_score": scores[i]} for i in ranked[:top_n]],
            "usage": {"input_tokens": tokens, "output_tokens": 0}}


class LexicalReranker:
    """IDF-weighted multiset overlap for exact wording, names and reference numbers."""

    model_id = "lexical"
    device = "cpu"

    @staticmethod
    def _terms(text):
        return Counter(re.findall(r"[^\W_]+", text.casefold()))

    def rerank(self, query, documents, instruction=None, top_n=None):
        if instruction is not None:
            raise RequestError("lexical ranking only uses query terms; omit instruction or use Qwen3")
        if not documents or (top_n is not None and top_n < 1):
            raise RequestError("provide documents and a positive top_n")
        terms = self._terms(query)
        if not terms:
            raise RequestError("query needs at least one word or number")
        matches = []
        frequency = Counter()
        for doc in documents:
            overlap = self._terms(doc) & terms
            frequency.update(overlap.keys())
            matches.append(overlap)
        # Reward repeated evidence only up to the number of occurrences in the query.
        weights = {w: math.log((len(documents) + 1) / (df + 0.5)) for w, df in frequency.items()}
        scores = [math.fsum(weights[w] * count for w, count in match.items()) for match in matches]
        return _results(scores, top_n, 0)


class Reranker:
    def __init__(self, model_id=DEFAULT_RERANKER, device=None, dtype=None, batch_tokens=2048):
        if batch_tokens < 1:
            raise ValueError("batch_tokens must be positive")
        self.model_id = model_id
        self.device = device or default_device()
        self.batch_tokens = batch_tokens
        self.lock = threading.Lock()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        precision = getattr(torch, dtype) if dtype else default_dtype(self.device)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=precision, attn_implementation="sdpa").eval()
        self.max_len = model.config.max_position_embeddings
        keys = [self.tok.encode(word, add_special_tokens=False) for word in ("no", "yes")]
        if any(len(key) != 1 for key in keys):
            raise ValueError("Expected a Qwen3 reranker with single-token yes/no keys")
        self.weights = model.get_output_embeddings().weight.detach()[[key[0] for key in keys]].to(self.device)
        self.body = model.get_decoder().to(self.device)
        self.footer = self.tok.encode(FOOTER, add_special_tokens=False)

    @torch.inference_mode()
    def _batch(self, rows):
        width = max(map(len, rows))
        # Right padding is invisible to all real tokens under causal attention.
        tokens = [row + [0] * (width - len(row)) for row in rows]
        hidden = self.body(input_ids=torch.tensor(tokens, device=self.device), use_cache=False).last_hidden_state
        ends = torch.tensor([len(row) - 1 for row in rows], device=self.device)
        last = hidden[torch.arange(len(rows), device=self.device), ends]
        logits = torch.nn.functional.linear(last, self.weights).float()
        return (logits[:, 1] - logits[:, 0]).tolist()

    def rerank(self, query: str, documents: list[str], instruction: str = DEFAULT_TASK, top_n: int | None = None):
        if not documents or (top_n is not None and top_n < 1):
            raise RequestError("provide documents and a positive top_n")
        with self.lock:
            try:
                return self._rank(query, documents, instruction, top_n)
            except torch.cuda.OutOfMemoryError as exc:
                raise RequestError("out of GPU memory: lower --batch-tokens or shorten documents") from exc

    def _rank(self, query, documents, instruction, top_n):
        prefix = f"{HEADER}<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "
        if len(prefix) * len(documents) + sum(map(len, documents)) > 8_000_000:
            raise RequestError("expanded query and documents exceed 8 million characters")
        encoded = self.tok([prefix + doc for doc in documents], add_special_tokens=False)["input_ids"]
        rows = [ids + self.footer for ids in encoded]
        if any(len(row) > self.max_len for row in rows):
            raise RequestError(f"max_tokens_exceeded: each pair must fit {self.max_len} tokens")
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        scores = [0.0] * len(rows)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and (end - start + 1) * len(rows[order[end]]) <= self.batch_tokens:
                end += 1
            group = order[start:end]
            for i, score in zip(group, self._batch([rows[i] for i in group])):
                scores[i] = score
            start = end
        return _results(scores, top_n, sum(map(len, rows)))
