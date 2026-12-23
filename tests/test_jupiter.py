import pytest
from fastapi.testclient import TestClient

from jupiter.cache import ResponseCache
from jupiter.engine import Engine, RequestError, aggregate
from jupiter.rerank import LexicalReranker, Reranker
from jupiter.schema import SystemOneRequest
from jupiter.server import create_app

BODY = {"model": "m", "state": "hello", "questions": {"check": {"type": "noul"}}}


def test_migration(monkeypatch):
    from quickverdict.cli import _env
    from quickverdict.engine import Engine as Legacy
    from quickverdict.schema import SystemOneRequest as Request

    assert Legacy is Engine and Request is SystemOneRequest
    monkeypatch.delenv("JUPITER_API_KEY", raising=False)
    monkeypatch.setenv("QUICKVERDICT_API_KEY", "old")
    assert _env("API_KEY") == "old"
    monkeypatch.setenv("JUPITER_API_KEY", "new")
    assert _env("API_KEY") == "new"


@pytest.mark.parametrize("chunk", [32, 2048])
def test_restricted_head_matches_full_normalization(engine, chunk, monkeypatch):
    monkeypatch.setattr(engine, "chunk_tokens", chunk)
    req = SystemOneRequest.model_validate({**BODY, "questions": {
        "label": {"type": "choice", "criteria": {"x": None, "y": None}},
        "level": {"type": "score", "criteria": ["low", "medium", "high"]},
        "check": {"type": "noul"},
    }})
    prefix = engine._ids(engine._pre + req.state + engine._mid, special=engine._bos)
    items = engine._items(req.questions)
    full, _ = engine._scores(prefix, items)
    expected = aggregate(req.questions, [(x.qid, x.options) for x in items], full, engine.temperature)
    actual = engine.system_one(req.state, req.questions)["answers"]
    for name in ("label", "level"):
        assert actual[name]["probabilities"] == pytest.approx(expected[name]["probabilities"], abs=1e-5)
    assert actual["check"]["noul"] == pytest.approx(expected["check"]["noul"], abs=1e-5)


def test_duplicate_questions_share_work(engine):
    q = SystemOneRequest.model_validate(BODY).questions
    one = engine.system_one("state", q)
    two = engine.system_one("state", {**q, "copy": q["check"]})
    assert two["answers"]["copy"] == two["answers"]["check"] == one["answers"]["check"]
    assert one["usage"] == two["usage"]


def test_http_cache_is_authenticated_and_preserves_order(engine):
    client = TestClient(create_app(engine, api_key="test", cache_ttl=30))
    url = "/v1/systemone"
    auth = {"authorization": "Bearer test"}
    first = client.post(url, json=BODY, headers=auth)
    assert first.headers["x-jupiter-cache"] == "miss"
    assert client.post(url, json=BODY).status_code == 401
    second = client.post(url, json=BODY, headers=auth)
    assert second.headers["x-jupiter-cache"] == "hit"
    assert second.json() == first.json()
    assert first.headers["x-typesafe-request-id"] != second.headers["x-typesafe-request-id"]
    for options in (["a", "b"], ["b", "a"]):
        body = {**BODY, "questions": {"q": {"type": "choice", "criteria": dict.fromkeys(options)}}}
        assert client.post(url, json=body, headers=auth).headers["x-jupiter-cache"] == "miss"


def test_cache_expiry_and_eviction(monkeypatch):
    monkeypatch.setattr("jupiter.cache.monotonic", lambda: 1)
    cache = ResponseCache(5, max_bytes=4, max_entries=2)
    cache.put(b"a", b"12")
    cache.put(b"b", b"3")
    assert cache.get(b"a") == b"12"
    cache.put(b"c", b"45")
    assert cache.get(b"b") is None and cache.size == 4
    cache.put(b"c", b"6")
    assert cache.size == 3
    monkeypatch.setattr("jupiter.cache.monotonic", lambda: 6)
    assert cache.get(b"a") is None and cache.get(b"c") is None and cache.size == 0


def test_lexical_relevance_and_stable_ties():
    engine = LexicalReranker()
    docs = ["common common common", "Zürich-42", "common", "unrelated"]
    result = engine.rerank("common zürich 42", docs)
    assert [r["index"] for r in result["results"]] == [1, 0, 2, 3]
    assert result["usage"]["input_tokens"] == 0
    with pytest.raises(RequestError, match="instruction"):
        engine.rerank("test", docs, instruction="find something")


def test_reranker_matches_individual_scores_and_serves_http(engine):
    ranker = Reranker(engine.model_id, device="cpu")
    docs = ["one longer passage containing extra words", "two", "two"]
    scores = [ranker.rerank("test", [doc])["results"][0]["relevance_score"] for doc in docs]
    result = ranker.rerank("test", docs)
    assert [x["index"] for x in result["results"]] == sorted(range(3), key=lambda i: -scores[i])
    for row in result["results"]:
        assert row["relevance_score"] == pytest.approx(scores[row["index"]], abs=1e-5)
    ranker.batch_tokens = 1
    client = TestClient(create_app(ranker, rerank=True))
    payload = {"query": "test", "documents": docs, "top_n": 2}
    response = client.post("/v1/rerank", json=payload)
    assert response.status_code == 200
    assert [r["index"] for r in response.json()["results"]] == [r["index"] for r in result["results"][:2]]
    for invalid in ({"top_n": 0}, {"documents": []}, {"documents": [""]}, {"query": ""}):
        assert client.post("/v1/rerank", json={**payload, **invalid}).status_code == 422
    ranker.max_len = 1
    with pytest.raises(RequestError, match="max_tokens_exceeded"):
        ranker.rerank("test", docs)
