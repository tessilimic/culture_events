"""Base vectorielle Faiss, pilotée via LangChain.

- Les vecteurs déjà calculés par le pipeline (``embeddings.npy``) sont indexés tels
  quels : la construction de l'index ne coûte aucun appel à Mistral.
- Chaque vecteur est associé à un ``Document`` LangChain : le texte du chunk
  (en-tête + description) et les métadonnées de l'événement (dates, lieu,
  description, mots-clés, tarifs, URL…).
- Algorithme : HNSW (graphe de voisinage), choisi après mesure sur les vrais
  vecteurs. Pour ~13 000 vecteurs de dimension 1024, il est ~15x plus rapide que la
  recherche exacte (≈0,5 ms contre ≈8 ms par requête) pour un rappel@10 ≈ 100 %, et
  ne demande pas d'entraînement (contrairement à IVF). Voir ``benchmark_indexes``
  et le notebook 03.
- Similarité : produit scalaire sur des vecteurs normalisés = similarité cosinus.

Usage :
    uv run python -m chatbot_rag_culture.vectorstore   # (re)construit l'index
"""

from __future__ import annotations

import json
import logging
import math
import pickle
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import MISTRAL_EMBED_MODEL, PROCESSED_DIR
from .embeddings import create_mistral_client, embed_texts

logger = logging.getLogger(__name__)

INDEX_DIR = PROCESSED_DIR / "faiss_index"

# Paramètres HNSW retenus (voir le benchmark du notebook 03)
# M = voisins par nœud du graphe. Avec M=32, 3 chunks d'un groupe de quasi-doublons
# (« Mai à Vélo 2026 », similarité 0,96) devenaient inatteignables ; M=64 corrige
# cela pour une latence quasi identique et ~7 Mo de mémoire en plus.
HNSW_M = 64
HNSW_EF_CONSTRUCTION = 200  # qualité du graphe à la construction
HNSW_EF_SEARCH = 64  # largeur d'exploration à la recherche : compromis vitesse / rappel

# Recouvrement minimal pour qu'une séance commencée AVANT la période compte (filtre de dates)
MIN_OVERLAP_S = 3 * 3600

# Métadonnées enregistrées avec chaque vecteur
METADATA_FIELDS = [
    "chunk_id",
    "uid",
    "chunk_index",
    "n_chunks",
    "title",
    "description",
    "date_range",
    "first_begin",
    "last_end",
    "first_begin_ts",
    "last_end_ts",
    "occurrences",  # séances : liste de [début, fin] en horodatage (secondes)
    "location_name",
    "address",
    "postal_code",
    "city",
    "lat",
    "lon",
    "keywords",
    "conditions",
    "age_min",
    "age_max",
    "status",
    "attendance_mode",
    "url",
    "source_agenda",
    "text_hash",
]


# --- Embeddings LangChain ------------------------------------------------------
class MistralEmbeddings(Embeddings):
    """Interface LangChain autour de ``embed_texts`` (lots, reprises sur erreur).

    Utilisée par Faiss/LangChain pour vectoriser les QUESTIONS au moment de la
    recherche ; les documents, eux, sont déjà vectorisés par le pipeline.
    """

    def __init__(self, client: Any = None, model: str = MISTRAL_EMBED_MODEL):
        self._client = client
        self.model = model

    @property
    def client(self) -> Any:
        if self._client is None:  # création à la demande : pas de clé requise avant
            self._client = create_mistral_client()
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts, self.client, model=self.model).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


# --- Construction ---------------------------------------------------------------
def create_index(dim: int, kind: str = "hnsw") -> faiss.Index:
    """Crée un index Faiss vide en produit scalaire (= cosinus sur vecteurs normalisés).

    Args:
        kind: ``"hnsw"`` (recherche approchée rapide, par défaut) ou ``"flat"`` (exacte).
    """
    if kind == "flat":
        return faiss.IndexFlatIP(dim)
    if kind == "hnsw":
        index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
        index.hnsw.efSearch = HNSW_EF_SEARCH
        return index
    raise ValueError(f"Type d'index inconnu : {kind!r} (attendu : 'hnsw' ou 'flat')")


def _clean(value: Any) -> Any:
    """Convertit une valeur pandas/numpy en type Python simple (NaN/NaT -> None)."""
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def build_metadata(chunks: pd.DataFrame, events: pd.DataFrame) -> list[dict[str, Any]]:
    """Métadonnées de chaque chunk : infos du chunk + infos de son événement."""
    event_columns = [
        "uid", "description", "date_range", "occurrences", "address", "postal_code", "city",
        "lat", "lon",
        "keywords", "conditions", "age_min", "age_max", "status", "attendance_mode",
        "source_agenda",
    ]
    merged = chunks.merge(events[event_columns], on="uid", how="left", validate="many_to_one")
    # Horodatages numériques (secondes) pour filtrer rapidement par date
    merged["first_begin_ts"] = merged["first_begin"].map(lambda d: d.timestamp())
    merged["last_end_ts"] = merged["last_end"].map(lambda d: d.timestamp())
    merged["occurrences"] = merged["occurrences"].map(
        lambda occ: [
            [pd.Timestamp(o["begin"]).timestamp(), pd.Timestamp(o["end"]).timestamp()]
            for o in (occ if occ is not None else [])
        ]
    )
    return [
        {field: _clean(row[field]) for field in METADATA_FIELDS}
        for row in merged.to_dict(orient="records")
    ]


def build_vectorstore(
    chunks: pd.DataFrame,
    events: pd.DataFrame,
    vectors: np.ndarray,
    embeddings: Embeddings | None = None,
    kind: str = "hnsw",
) -> FAISS:
    """Construit la base vectorielle LangChain/Faiss à partir des vecteurs existants.

    Args:
        chunks: sortie de ``chunk_events`` (ligne i <-> vecteur i).
        events: sortie de ``prepare_events`` (métadonnées des événements).
        vectors: matrice (n_chunks, dim) produite par le pipeline.
        embeddings: modèle utilisé pour vectoriser les questions (Mistral par défaut).
        kind: algorithme Faiss (``"hnsw"`` ou ``"flat"``).
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks pour {len(vectors)} vecteurs : désalignés.")
    if chunks["chunk_id"].duplicated().any():
        raise ValueError("Identifiants de chunks en double.")

    vectors = np.ascontiguousarray(vectors, dtype=np.float32).copy()
    faiss.normalize_L2(vectors)  # garantit produit scalaire = cosinus

    store = FAISS(
        embedding_function=embeddings or MistralEmbeddings(),
        index=create_index(vectors.shape[1], kind),
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    store.add_embeddings(
        text_embeddings=zip(chunks["text"].tolist(), vectors),
        metadatas=build_metadata(chunks, events),
        ids=chunks["chunk_id"].tolist(),
    )
    logger.info("Index %s construit : %d vecteurs", kind, store.index.ntotal)
    return store


# --- Sauvegarde / chargement ------------------------------------------------------
def save_vectorstore(store: FAISS, folder: Path = INDEX_DIR) -> Path:
    """Enregistre l'index (index.faiss), les documents/métadonnées (index.pkl) et un résumé.

    Même format que ``FAISS.save_local`` de LangChain, mais les fichiers sont écrits
    par Python : les fonctions de fichier de Faiss (C++) échouent sous Windows sur
    les chemins contenant des accents (ex. D:\\Données\\...).
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.faiss").write_bytes(faiss.serialize_index(store.index).tobytes())
    with open(folder / "index.pkl", "wb") as file:
        pickle.dump((store.docstore, store.index_to_docstore_id), file)
    info = {
        "type": type(store.index).__name__,
        "vecteurs": int(store.index.ntotal),
        "dimension": int(store.index.d),
        "modele_embeddings": MISTRAL_EMBED_MODEL,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if isinstance(store.index, faiss.IndexHNSW):
        info.update(hnsw_m=HNSW_M, ef_construction=HNSW_EF_CONSTRUCTION, ef_search=HNSW_EF_SEARCH)
    (folder / "index_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return folder


def load_vectorstore(
    folder: Path = INDEX_DIR,
    embeddings: Embeddings | None = None,
    ef_search: int = HNSW_EF_SEARCH,
) -> FAISS:
    """Recharge la base vectorielle (format de ``FAISS.save_local``).

    Attention : les documents sont stockés en pickle (format LangChain), qui peut
    exécuter du code au chargement. Sans risque ici car le fichier est produit
    localement par ce projet ; ne chargez jamais un index venant d'ailleurs.
    """
    if not (folder / "index.faiss").exists():
        raise FileNotFoundError(
            f"Index introuvable dans {folder}. Lancez : "
            "uv run python -m chatbot_rag_culture.vectorstore"
        )
    index = faiss.deserialize_index(np.frombuffer((folder / "index.faiss").read_bytes(), np.uint8))
    with open(folder / "index.pkl", "rb") as file:
        docstore, index_to_docstore_id = pickle.load(file)
    store = FAISS(
        embedding_function=embeddings or MistralEmbeddings(),
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    if isinstance(store.index, faiss.IndexHNSW):
        store.index.hnsw.efSearch = ef_search
    return store


# --- Recherche --------------------------------------------------------------------
def date_filter(
    date_from: datetime | None = None, date_to: datetime | None = None
) -> Callable[[dict], bool] | None:
    """Filtre de métadonnées : événements dont au moins une SÉANCE a lieu dans [from, to].

    Un événement « les mercredis » du 1er au 31 n'est donc pas retenu pour un samedi.
    Une séance compte si elle COMMENCE dans la période, ou si elle la recouvre pendant
    au moins ``MIN_OVERLAP_S`` (ex. exposition en cours) : une soirée du dimanche qui
    finit à 2 h du matin n'est pas proposée pour « la semaine prochaine ».
    Sans séances connues, on se rabat sur la période globale [début, fin].
    """
    if date_from is None and date_to is None:
        return None
    start = date_from.timestamp() if date_from else -math.inf
    end = date_to.timestamp() if date_to else math.inf

    def keep(metadata: dict) -> bool:
        if metadata["last_end_ts"] < start or metadata["first_begin_ts"] > end:
            return False
        occurrences = metadata.get("occurrences")
        if not occurrences:
            return True
        return any(
            o_begin <= end and (o_begin >= start or o_end - start >= MIN_OVERLAP_S)
            for o_begin, o_end in occurrences
        )

    return keep


def search_events(
    store: FAISS,
    query: str | Sequence[float],
    k: int = 5,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
) -> list[tuple[Document, float]]:
    """Recherche les ``k`` événements les plus proches d'une question.

    - Un événement découpé en plusieurs chunks n'apparaît qu'une fois (meilleur chunk).
    - Avec un filtre de dates, on élargit progressivement la recherche jusqu'à
      trouver ``k`` événements qui le respectent (ou épuiser l'index).

    Args:
        query: question en texte, ou vecteur déjà calculé.
        date_from / date_to: ne garder que les événements ayant lieu dans cette période
            (ex. ``date_from=maintenant`` pour les événements à venir).

    Returns:
        Liste de (Document, score cosinus), du plus au moins pertinent.
    """
    vector = store.embeddings.embed_query(query) if isinstance(query, str) else list(query)
    keep = date_filter(date_from, date_to)
    total = store.index.ntotal
    fetch_k = min(max(4 * k, 50), total)

    while True:
        results = store.similarity_search_with_score_by_vector(
            vector, k=fetch_k, filter=keep, fetch_k=fetch_k
        )
        unique: dict[str, tuple[Document, float]] = {}
        for doc, score in results:
            unique.setdefault(doc.metadata["uid"], (doc, float(score)))
        if len(unique) >= k or fetch_k >= total:
            return list(unique.values())[:k]
        fetch_k = min(fetch_k * 4, total)


# --- Vérifications ------------------------------------------------------------------
def check_index(
    store: FAISS,
    chunks: pd.DataFrame,
    events: pd.DataFrame,
    vectors: np.ndarray,
    self_search_k: int = 10,
) -> list[str]:
    """Vérifie que tout est indexé correctement. Retourne la liste des problèmes (vide = OK).

    Contrôles : nombre de vecteurs, identifiants, présence de chaque événement,
    métadonnées, vecteurs stockés identiques aux vecteurs calculés, et
    « auto-recherche » (chaque vecteur doit se retrouver lui-même).
    """
    problems: list[str] = []
    n = len(chunks)
    if store.index.ntotal != n:
        problems.append(f"{store.index.ntotal} vecteurs dans l'index pour {n} chunks")
    ids = list(store.index_to_docstore_id.values())
    if set(ids) != set(chunks["chunk_id"]):
        missing = set(chunks["chunk_id"]) - set(ids)
        problems.append(f"{len(missing)} chunks absents de l'index (ex. {sorted(missing)[:3]})")
    if problems:
        return problems  # inutile d'aller plus loin

    docs = [store.docstore.search(chunk_id) for chunk_id in ids]
    absent_docs = [i for i, d in zip(ids, docs) if not isinstance(d, Document)]
    if absent_docs:
        return [f"{len(absent_docs)} documents absents du docstore"]

    indexed_uids = {d.metadata["uid"] for d in docs}
    if indexed_uids != set(events["uid"]):
        problems.append(f"{len(set(events['uid']) - indexed_uids)} événements non indexés")
    incomplete = [d.metadata["chunk_id"] for d in docs if set(METADATA_FIELDS) - set(d.metadata)]
    if incomplete:
        problems.append(f"{len(incomplete)} documents aux métadonnées incomplètes")

    texts = dict(zip(chunks["chunk_id"], chunks["text"]))
    wrong_text = [d.metadata["chunk_id"] for d in docs if d.page_content != texts[d.metadata["chunk_id"]]]
    if wrong_text:
        problems.append(f"{len(wrong_text)} documents dont le texte ne correspond pas au chunk")

    # Vecteurs stockés == vecteurs calculés (position i de l'index <-> chunk_id)
    row_of = {chunk_id: row for row, chunk_id in enumerate(chunks["chunk_id"])}
    order = np.array([row_of[store.index_to_docstore_id[i]] for i in range(n)])
    expected = np.ascontiguousarray(vectors[order], dtype=np.float32).copy()
    faiss.normalize_L2(expected)
    stored = store.index.reconstruct_n(0, n)
    if not np.allclose(stored, expected, atol=1e-5):
        problems.append("vecteurs stockés différents des vecteurs calculés")

    # Auto-recherche : chaque vecteur doit être retrouvé (ou un texte strictement identique)
    _, neighbours = store.index.search(stored, self_search_k)
    hashes = chunks["text_hash"].to_numpy()[order]
    found = (neighbours == np.arange(n)[:, None]).any(axis=1)
    found |= hashes[neighbours[:, 0]] == hashes
    if not found.all():
        problems.append(f"{int((~found).sum())} vecteurs introuvables par auto-recherche")
    return problems


def benchmark_indexes(
    vectors: np.ndarray,
    queries: np.ndarray,
    k: int = 10,
    configs: dict[str, Callable[[int], faiss.Index]] | None = None,
) -> pd.DataFrame:
    """Compare des index Faiss : temps de construction, latence par requête, rappel@k.

    Le rappel est mesuré par rapport à la recherche exacte (IndexFlatIP).
    """
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    dim = vectors.shape[1]

    def hnsw(ef_search: int) -> Callable[[int], faiss.Index]:
        def make(d: int) -> faiss.Index:
            index = create_index(d, "hnsw")
            index.hnsw.efSearch = ef_search
            return index
        return make

    def ivf(nlist: int, nprobe: int) -> Callable[[int], faiss.Index]:
        def make(d: int) -> faiss.Index:
            index = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
            index.nprobe = nprobe
            return index
        return make

    nlist = max(1, min(128, len(vectors) // 39))  # Faiss recommande >= 39 vecteurs par liste
    configs = configs or {
        "Flat (exact)": lambda d: faiss.IndexFlatIP(d),
        "HNSW efSearch=32": hnsw(32),
        f"HNSW efSearch={HNSW_EF_SEARCH} (retenu)": hnsw(HNSW_EF_SEARCH),
        "HNSW efSearch=128": hnsw(128),
        f"IVF{nlist} nprobe=8": ivf(nlist, 8),
        f"IVF{nlist} nprobe=16": ivf(nlist, 16),
    }

    exact = faiss.IndexFlatIP(dim)
    exact.add(vectors)
    _, truth = exact.search(queries, k)

    rows = []
    for name, make in configs.items():
        start = time.perf_counter()
        index = make(dim)
        if not index.is_trained:
            index.train(vectors)
        index.add(vectors)
        build_s = time.perf_counter() - start

        index.search(queries[:5], k)  # préchauffage
        start = time.perf_counter()
        for query in queries:  # une requête à la fois, comme dans le chatbot
            index.search(query[None, :], k)
        latency_ms = (time.perf_counter() - start) / len(queries) * 1000

        _, found = index.search(queries, k)
        recall = np.mean([len(set(f) & set(t)) / k for f, t in zip(found, truth)])
        rows.append(
            {"index": name, "construction_s": build_s, "latence_ms": latency_ms, f"rappel@{k}": recall}
        )
    return pd.DataFrame(rows).set_index("index").round(4)


# --- Point d'entrée -------------------------------------------------------------------
def build_from_processed(processed_dir: Path = PROCESSED_DIR, kind: str = "hnsw") -> dict:
    """Construit, vérifie et enregistre l'index à partir des fichiers du pipeline."""
    events = pd.read_parquet(processed_dir / "events.parquet")
    chunks = pd.read_parquet(processed_dir / "chunks.parquet")
    vectors_path = processed_dir / "embeddings.npy"
    if not vectors_path.exists():
        raise FileNotFoundError(
            "embeddings.npy introuvable : lancez d'abord le pipeline avec la vectorisation."
        )
    vectors = np.load(vectors_path)

    store = build_vectorstore(chunks, events, vectors, kind=kind)
    problems = check_index(store, chunks, events, vectors)
    if problems:
        raise RuntimeError(f"Index invalide : {problems}")
    folder = save_vectorstore(store, processed_dir / "faiss_index")
    logger.info("Index vérifié et enregistré dans %s", folder)
    return {
        "index": type(store.index).__name__,
        "vecteurs_indexes": int(store.index.ntotal),
        "evenements_indexes": int(chunks["uid"].nunique()),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(build_from_processed(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
