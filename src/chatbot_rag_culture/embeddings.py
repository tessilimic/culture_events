"""Vectorisation des textes avec l'API d'embeddings de Mistral (modèle mistral-embed).

- Les textes sont envoyés par lots, en respectant une taille maximale par requête.
- Les erreurs temporaires (429 « trop de requêtes », 5xx) sont réessayées
  automatiquement par le SDK, avec un délai croissant.
- Un cache (empreinte du texte -> vecteur) évite de payer deux fois le même texte :
  relancer le pipeline ne vectorise que les événements nouveaux ou modifiés,
  et une interruption en cours de route ne fait pas perdre le travail déjà fait.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import MISTRAL_EMBED_MODEL, get_mistral_api_key

logger = logging.getLogger(__name__)

# Limites prudentes par requête (mistral-embed : 8 192 tokens max par texte,
# et un plafond de tokens par requête). ~3 caractères par token en français.
MAX_ITEMS_PER_BATCH = 64
MAX_CHARS_PER_BATCH = 30_000


def create_mistral_client(api_key: str | None = None):
    """Crée un client Mistral qui réessaie automatiquement les erreurs temporaires."""
    from mistralai.client import Mistral
    from mistralai.client.utils import BackoffStrategy, RetryConfig

    retry = RetryConfig(
        "backoff",
        BackoffStrategy(
            initial_interval=1_000,  # ms
            max_interval=60_000,
            exponent=2.0,
            max_elapsed_time=10 * 60_000,
        ),
        retry_connection_errors=True,
    )
    return Mistral(api_key=api_key or get_mistral_api_key(), retry_config=retry)


def iter_batches(
    texts: Sequence[str],
    max_items: int = MAX_ITEMS_PER_BATCH,
    max_chars: int = MAX_CHARS_PER_BATCH,
) -> Iterator[list[int]]:
    """Regroupe les indices des textes en lots respectant les deux limites."""
    batch: list[int] = []
    size = 0
    for index, text in enumerate(texts):
        length = len(text)
        if batch and (len(batch) >= max_items or size + length > max_chars):
            yield batch
            batch, size = [], 0
        batch.append(index)
        size += length
    if batch:
        yield batch


def embed_texts(
    texts: Sequence[str],
    client: Any,
    model: str = MISTRAL_EMBED_MODEL,
    max_items: int = MAX_ITEMS_PER_BATCH,
    max_chars: int = MAX_CHARS_PER_BATCH,
) -> np.ndarray:
    """Vectorise une liste de textes. Retourne une matrice (n_textes, dimension) float32.

    Raises:
        ValueError: texte vide, ou réponse de l'API incohérente.
    """
    texts = list(texts)
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Impossible de vectoriser un texte vide : nettoyez les données avant.")

    vectors: list[list[float] | None] = [None] * len(texts)
    batches = list(iter_batches(texts, max_items, max_chars))
    for number, batch in enumerate(batches, start=1):
        response = client.embeddings.create(model=model, inputs=[texts[i] for i in batch])
        if len(response.data) != len(batch):
            raise ValueError(
                f"L'API a renvoyé {len(response.data)} vecteurs pour {len(batch)} textes."
            )
        # L'API indique la position de chaque vecteur dans le lot : on s'y fie
        # plutôt qu'à l'ordre de la réponse.
        for position, item in enumerate(response.data):
            offset = item.index if item.index is not None else position
            vectors[batch[offset]] = item.embedding
        if number % 10 == 0 or number == len(batches):
            logger.info("Lots vectorisés : %d/%d", number, len(batches))

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Vecteurs invalides (dimensions incohérentes ou valeurs non finies).")
    return matrix


def load_cache(path: Path) -> dict[str, np.ndarray]:
    """Charge le cache {empreinte du texte: vecteur}."""
    if not path.exists():
        return {}
    cache = pd.read_parquet(path)
    return {h: np.asarray(v, dtype=np.float32) for h, v in zip(cache["text_hash"], cache["embedding"])}


def save_cache(cache: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {"text_hash": list(cache), "embedding": [v.tolist() for v in cache.values()]}
    )
    frame.to_parquet(path, index=False)


def embed_chunks(
    chunks: pd.DataFrame,
    client: Any,
    cache_path: Path | None = None,
    model: str = MISTRAL_EMBED_MODEL,
    save_every: int = 500,
) -> np.ndarray:
    """Vectorise la colonne ``text`` des chunks, en réutilisant le cache si fourni.

    Returns:
        Une matrice alignée sur les lignes de ``chunks`` (ligne i <-> chunk i).
    """
    cache = load_cache(cache_path) if cache_path else {}
    missing = chunks.loc[~chunks["text_hash"].isin(cache)].drop_duplicates("text_hash")
    logger.info(
        "%d chunks, %d déjà en cache, %d à vectoriser",
        len(chunks), len(chunks) - len(missing), len(missing),
    )

    # Traitement par paquets, avec sauvegarde du cache entre chaque paquet
    for start in range(0, len(missing), save_every):
        part = missing.iloc[start : start + save_every]
        vectors = embed_texts(part["text"].tolist(), client, model=model)
        cache.update(zip(part["text_hash"], vectors))
        if cache_path:
            save_cache(cache, cache_path)

    if chunks.empty:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([cache[h] for h in chunks["text_hash"]])
