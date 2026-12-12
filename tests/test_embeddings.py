"""Tests de la vectorisation (sans appel réel à Mistral : le client est simulé)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from chatbot_rag_culture.embeddings import embed_chunks, embed_texts, iter_batches

DIM = 8


class FakeMistral:
    """Imite ``client.embeddings.create`` : vecteur déterministe par texte."""

    def __init__(self, shuffle=False):
        self.calls: list[list[str]] = []
        self.shuffle = shuffle
        self.embeddings = self

    @staticmethod
    def vector(text: str) -> list[float]:
        rng = np.random.default_rng(abs(hash(text)) % 2**32)
        return rng.normal(size=DIM).tolist()

    def create(self, model, inputs):
        self.calls.append(list(inputs))
        data = [SimpleNamespace(index=i, embedding=self.vector(t)) for i, t in enumerate(inputs)]
        if self.shuffle:
            data.reverse()  # l'API ne garantit pas l'ordre : on s'appuie sur ``index``
        return SimpleNamespace(data=data)


def test_lots_respectent_les_limites():
    texts = ["a" * 10] * 7
    batches = list(iter_batches(texts, max_items=3, max_chars=1_000))
    assert batches == [[0, 1, 2], [3, 4, 5], [6]]

    batches = list(iter_batches(texts, max_items=100, max_chars=25))
    assert all(sum(len(texts[i]) for i in b) <= 25 for b in batches)
    assert sorted(i for b in batches for i in b) == list(range(7))


def test_texte_plus_long_que_la_limite_isole():
    batches = list(iter_batches(["court", "x" * 100, "court"], max_chars=50))
    assert batches == [[0], [1], [2]]


def test_embed_texts_forme_et_ordre():
    client = FakeMistral(shuffle=True)
    texts = [f"texte {i}" for i in range(10)]
    vectors = embed_texts(texts, client, max_items=4)

    assert vectors.shape == (10, DIM)
    assert vectors.dtype == np.float32
    assert len(client.calls) == 3
    for text, vector in zip(texts, vectors):
        np.testing.assert_allclose(vector, FakeMistral.vector(text), rtol=1e-6)


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_embed_texts_refuse_les_textes_vides(bad):
    with pytest.raises(ValueError, match="vide"):
        embed_texts(["ok", bad], FakeMistral())


def test_embed_texts_reponse_incomplete():
    client = FakeMistral()
    client.create = lambda model, inputs: SimpleNamespace(data=[])
    with pytest.raises(ValueError, match="0 vecteurs pour 2"):
        embed_texts(["a", "b"], client)


def test_embed_chunks_utilise_le_cache(tmp_path):
    chunks = pd.DataFrame(
        {"text": ["a", "b", "a"], "text_hash": ["ha", "hb", "ha"]}  # « a » en double
    )
    cache = tmp_path / "cache.parquet"

    client = FakeMistral()
    first = embed_chunks(chunks, client, cache_path=cache)
    assert first.shape == (3, DIM)
    assert sum(len(c) for c in client.calls) == 2  # le doublon n'est envoyé qu'une fois
    np.testing.assert_array_equal(first[0], first[2])

    # Deuxième passage avec un nouveau chunk : seul « c » est envoyé à l'API
    chunks2 = pd.concat([chunks, pd.DataFrame({"text": ["c"], "text_hash": ["hc"]})])
    client2 = FakeMistral()
    second = embed_chunks(chunks2, client2, cache_path=cache)
    assert client2.calls == [["c"]]
    np.testing.assert_array_equal(second[:3], first)
