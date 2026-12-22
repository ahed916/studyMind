from unittest.mock import patch

import httpx
import pytest

from core import embeddings
from core.embeddings import EmbeddingError, embed_query, embed_texts, settings


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def post(self, url, json):
        self.requests.append((url, json))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def _response(vectors, status=200):
    request = httpx.Request("POST", "http://localhost:11434/api/embed")
    return httpx.Response(status, json={"embeddings": vectors}, request=request)


def test_embeds_one_text_with_local_bge_model():
    client = FakeClient([_response([[0.1, 0.2]])])

    with patch("core.embeddings.httpx.Client", return_value=client) as client_factory:
        assert embed_texts(["hello"]) == [[0.1, 0.2]]

    client_factory.assert_called_once_with(
        timeout=settings.ollama.timeout,
        trust_env=False,
    )
    url, payload = client.requests[0]
    assert url == "http://localhost:11434/api/embed"
    assert payload == {"model": "bge-m3", "input": ["hello"]}


def test_embeds_multiple_texts_in_response_order():
    client = FakeClient([_response([[1, 0], [0, 1], [0.5, 0.5]])])

    with patch("core.embeddings.httpx.Client", return_value=client):
        assert embed_texts(["first", "second", "third"]) == [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ]


def test_batches_inputs_in_groups_of_at_most_32():
    vectors = [[float(index)] for index in range(70)]
    client = FakeClient(
        [
            _response(vectors[:32]),
            _response(vectors[32:64]),
            _response(vectors[64:]),
        ]
    )

    with patch("core.embeddings.httpx.Client", return_value=client):
        result = embed_texts([f"text-{index}" for index in range(70)])

    assert [len(request[1]["input"]) for request in client.requests] == [32, 32, 6]
    assert result == vectors


def test_empty_input_does_not_make_an_http_request():
    with patch("core.embeddings.httpx.Client") as client:
        assert embed_texts([]) == []
    client.assert_not_called()


def test_embed_query_uses_the_single_text_result():
    client = FakeClient([_response([[0.25, 0.75]])])
    with patch("core.embeddings.httpx.Client", return_value=client):
        assert embed_query("question") == [0.25, 0.75]


def test_http_error_is_reported_without_retrying_client_errors(monkeypatch):
    client = FakeClient([_response([], status=400)])
    monkeypatch.setattr(embeddings.time, "sleep", lambda _delay: None)

    with patch("core.embeddings.httpx.Client", return_value=client):
        with pytest.raises(EmbeddingError, match="HTTP 400"):
            embed_texts(["hello"])

    assert len(client.requests) == 1


def test_transient_http_error_is_retried(monkeypatch):
    client = FakeClient(
        [_response([], status=503), _response([[1.0]])]
    )
    monkeypatch.setattr(embeddings.time, "sleep", lambda _delay: None)

    with patch("core.embeddings.httpx.Client", return_value=client):
        assert embed_texts(["hello"]) == [[1.0]]

    assert len(client.requests) == 2


def test_timeout_is_retried_then_reported(monkeypatch):
    timeout = httpx.ReadTimeout(
        "request timed out",
        request=httpx.Request("POST", "http://localhost:11434/api/embed"),
    )
    client = FakeClient([timeout, timeout, timeout])
    monkeypatch.setattr(embeddings.time, "sleep", lambda _delay: None)

    with patch("core.embeddings.httpx.Client", return_value=client):
        with pytest.raises(EmbeddingError, match="after 3 attempts"):
            embed_texts(["hello"])

    assert len(client.requests) == 3


def test_mismatched_embedding_count_is_reported():
    client = FakeClient([_response([[1.0]])])

    with patch("core.embeddings.httpx.Client", return_value=client):
        with pytest.raises(EmbeddingError, match="different number"):
            embed_texts(["one", "two"])


def test_remote_embedding_endpoint_is_rejected(monkeypatch):
    monkeypatch.setattr(
        embeddings.settings.ollama,
        "base_url",
        "https://example.com",
    )

    with pytest.raises(EmbeddingError, match="restricted to a local"):
        embed_texts(["hello"])
