"""Tests de la base vectorielle Faiss/LangChain (sans réseau : vecteurs synthétiques)."""

from datetime import datetime, timedelta, timezone

import faiss
import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from chatbot_rag_culture.preprocessing import chunk_events, prepare_events
from chatbot_rag_culture.vectorstore import (
    METADATA_FIELDS,
    MistralEmbeddings,
    benchmark_indexes,
    build_vectorstore,
    check_index,
    date_filter,
    load_vectorstore,
    save_vectorstore,
    search_events,
)

from .conftest import NOW, make_event
from .test_embeddings import FakeMistral

DIM = 16


def _event(uid, begin_days, end_days, **overrides):
    """Événement commençant/finissant à ``*_days`` jours de NOW."""
    begin = (NOW + timedelta(days=begin_days)).isoformat()
    end = (NOW + timedelta(days=end_days)).isoformat()
    return make_event(uid, firstdate_begin=begin, lastdate_end=end, **overrides)


class QueryEmbeddings(Embeddings):
    """Faux modèle : renvoie un vecteur connu pour chaque question de test."""

    def __init__(self, vectors: dict[str, np.ndarray]):
        self.vectors = vectors

    def embed_documents(self, texts):
        return [self.vectors[t].tolist() for t in texts]

    def embed_query(self, text):
        return self.vectors[text].tolist()


@pytest.fixture(scope="module")
def data():
    long_text = " ".join(f"Phrase {i} d'une très longue description." for i in range(150))
    raw = [
        _event("passe", -100, -99),  # terminé il y a 100 jours
        _event("bientot", 5, 5),  # dans 5 jours
        _event("plus-tard", 60, 61),  # dans 2 mois
        _event("long-cours", -30, 200),  # en cours
        _event("multi-chunks", 10, 10, longdescription_fr=long_text),
        _event("sans-desc", 20, 20, description_fr=None, longdescription_fr=None),
    ] + [_event(f"autre-{i}", i, i) for i in range(1, 31)]
    events, _ = prepare_events(raw, now=NOW)
    chunks = chunk_events(events, chunk_size=500, chunk_overlap=50)
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(len(chunks), DIM)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return events, chunks, vectors


def vector_of(chunks, vectors, uid, chunk_index=0):
    row = chunks.index[(chunks["uid"] == uid) & (chunks["chunk_index"] == chunk_index)][0]
    return vectors[row]


@pytest.fixture(scope="module", params=["hnsw", "flat"])
def store(request, data):
    events, chunks, vectors = data
    queries = {
        "q-bientot": vector_of(chunks, vectors, "bientot"),
        "q-passe": vector_of(chunks, vectors, "passe"),
        "q-multi": vector_of(chunks, vectors, "multi-chunks", 1),
    }
    return build_vectorstore(chunks, events, vectors, QueryEmbeddings(queries), kind=request.param)


# --- Indexation complète ----------------------------------------------------------
def test_contexte_de_test_realiste(data):
    events, chunks, _ = data
    assert len(events) == 36
    assert chunks.groupby("uid").size()["multi-chunks"] > 1


def test_tous_les_chunks_et_evenements_indexes(store, data):
    events, chunks, vectors = data
    assert store.index.ntotal == len(chunks)
    assert check_index(store, chunks, events, vectors) == []


def test_type_d_index(store):
    assert isinstance(store.index, (faiss.IndexHNSWFlat, faiss.IndexFlatIP))
    assert store.index.metric_type == faiss.METRIC_INNER_PRODUCT


def test_metadonnees_completes_et_typees(store, data):
    _, chunks, _ = data
    doc = store.docstore.search("bientot-0")
    assert set(METADATA_FIELDS) <= set(doc.metadata)
    md = doc.metadata
    assert md["uid"] == "bientot" and md["title"] == "Concert bientot"
    assert md["description"].startswith("Un concert de jazz")
    assert md["location_name"] == "Salle Pleyel" and md["postal_code"] == "75008"
    assert datetime.fromisoformat(md["first_begin"]) == NOW + timedelta(days=5)
    assert md["first_begin_ts"] == pytest.approx((NOW + timedelta(days=5)).timestamp())
    assert md["keywords"] == ["Jazz", "Concert"] and isinstance(md["keywords"], list)
    assert isinstance(md["lat"], float)
    assert md["age_min"] is None  # NaN converti en None
    assert doc.page_content == chunks.set_index("chunk_id").loc["bientot-0", "text"]


def test_evenement_sans_description_indexe(store):
    doc = store.docstore.search("sans-desc-0")
    assert doc.metadata["description"] is None
    assert doc.page_content.startswith("Titre : ")


# --- Recherche ------------------------------------------------------------------------
def test_recherche_retrouve_l_evenement_attendu(store):
    doc, score = search_events(store, "q-bientot", k=3)[0]
    assert doc.metadata["uid"] == "bientot"
    assert score == pytest.approx(1.0, abs=1e-4)


def test_recherche_par_vecteur(store, data):
    _, chunks, vectors = data
    doc, _ = search_events(store, vector_of(chunks, vectors, "plus-tard"), k=1)[0]
    assert doc.metadata["uid"] == "plus-tard"


def test_un_evenement_n_apparait_qu_une_fois(store):
    results = search_events(store, "q-multi", k=10)
    uids = [doc.metadata["uid"] for doc, _ in results]
    assert uids[0] == "multi-chunks"
    assert len(uids) == len(set(uids)) == 10


def test_scores_decroissants(store):
    scores = [score for _, score in search_events(store, "q-bientot", k=10)]
    assert scores == sorted(scores, reverse=True)


def test_filtre_evenements_a_venir(store):
    """L'événement passé, le plus proche de la question, doit disparaître avec le filtre."""
    assert search_events(store, "q-passe", k=1)[0][0].metadata["uid"] == "passe"
    results = search_events(store, "q-passe", k=5, date_from=NOW)
    assert len(results) == 5
    assert all(doc.metadata["last_end_ts"] >= NOW.timestamp() for doc, _ in results)
    assert "passe" not in {doc.metadata["uid"] for doc, _ in results}


def test_filtre_periode_inclut_les_evenements_en_cours(store):
    start, end = NOW + timedelta(days=50), NOW + timedelta(days=70)
    results = search_events(store, "q-bientot", k=36, date_from=start, date_to=end)
    assert {doc.metadata["uid"] for doc, _ in results} == {"plus-tard", "long-cours"}


def test_filtre_trop_strict_renvoie_moins_de_resultats(store):
    far = NOW + timedelta(days=3650)
    assert search_events(store, "q-bientot", k=5, date_from=far) == []


def test_date_filter_sans_borne():
    assert date_filter() is None
    keep = date_filter(date_to=NOW)
    assert keep({"first_begin_ts": NOW.timestamp() - 1, "last_end_ts": 0})
    assert not keep({"first_begin_ts": NOW.timestamp() + 1, "last_end_ts": 0})


# --- Sauvegarde ------------------------------------------------------------------------
def test_sauvegarde_et_rechargement(store, data, tmp_path):
    events, chunks, vectors = data
    save_vectorstore(store, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} >= {"index.faiss", "index.pkl", "index_info.json"}

    loaded = load_vectorstore(tmp_path, embeddings=store.embeddings)
    assert check_index(loaded, chunks, events, vectors) == []
    before = [(d.metadata["uid"], round(s, 5)) for d, s in search_events(store, "q-bientot", k=5)]
    after = [(d.metadata["uid"], round(s, 5)) for d, s in search_events(loaded, "q-bientot", k=5)]
    assert before == after


def test_chargement_index_absent(tmp_path):
    with pytest.raises(FileNotFoundError, match="Index introuvable"):
        load_vectorstore(tmp_path)


# --- Détection des problèmes --------------------------------------------------------------
def test_construction_refuse_des_donnees_desalignees(data):
    events, chunks, vectors = data
    with pytest.raises(ValueError, match="désalignés"):
        build_vectorstore(chunks, events, vectors[:-1], QueryEmbeddings({}))


def test_check_index_detecte_un_chunk_manquant(data):
    events, chunks, vectors = data
    partial = build_vectorstore(chunks.iloc[:-1], events, vectors[:-1], QueryEmbeddings({}))
    problems = check_index(partial, chunks, events, vectors)
    assert problems and "vecteurs dans l'index" in problems[0]


def test_check_index_detecte_un_evenement_absent(data):
    events, chunks, vectors = data
    keep = (chunks["uid"] != "bientot").to_numpy()
    partial = build_vectorstore(chunks[keep].reset_index(drop=True), events, vectors[keep],
                                QueryEmbeddings({}))
    problems = check_index(partial, chunks[keep].reset_index(drop=True), events, vectors[keep])
    assert "1 événements non indexés" in problems


def test_check_index_detecte_des_vecteurs_inverses(data):
    events, chunks, vectors = data
    store = build_vectorstore(chunks, events, vectors, QueryEmbeddings({}), kind="flat")
    problems = check_index(store, chunks, events, vectors[::-1])
    assert "vecteurs stockés différents des vecteurs calculés" in problems


# --- Choix de l'algorithme ------------------------------------------------------------------
def test_benchmark_hnsw_proche_de_l_exact():
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(2000, 32)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = vectors[:50] + rng.normal(scale=0.05, size=(50, 32)).astype(np.float32)
    table = benchmark_indexes(vectors, queries, k=10)
    assert table.loc["Flat (exact)", "rappel@10"] == 1.0
    assert table.filter(like="(retenu)", axis=0)["rappel@10"].iloc[0] >= 0.95
    assert {"construction_s", "latence_ms"} <= set(table.columns)


# --- Embeddings LangChain ---------------------------------------------------------------------
def test_mistral_embeddings_interface_langchain():
    embeddings = MistralEmbeddings(client=FakeMistral())
    documents = embeddings.embed_documents(["a", "b"])
    query = embeddings.embed_query("a")
    assert len(documents) == 2 and isinstance(documents[0], list)
    assert query == documents[0]


def test_filtre_sur_les_seances_reelles():
    """Un événement « les mercredis » n'est pas retenu pour un samedi, même si sa période
    globale englobe ce samedi."""
    wednesday = datetime(2027, 1, 6, 18, tzinfo=timezone.utc)
    metadata = {
        "first_begin_ts": wednesday.timestamp(),
        "last_end_ts": (wednesday + timedelta(days=21, hours=2)).timestamp(),
        "occurrences": [
            [(wednesday + timedelta(days=7 * i)).timestamp(),
             (wednesday + timedelta(days=7 * i, hours=2)).timestamp()]
            for i in range(4)
        ],
    }
    saturday = datetime(2027, 1, 9, tzinfo=timezone.utc)
    assert not date_filter(saturday, saturday + timedelta(days=1))(metadata)
    assert date_filter(wednesday + timedelta(days=7), wednesday + timedelta(days=7, hours=1))(metadata)
    assert date_filter(saturday)(metadata)  # « à partir de samedi » : séances suivantes


def test_seance_de_nuit_et_exposition_en_cours():
    sunday_night = datetime(2026, 12, 13, 18, 30, tzinfo=timezone.utc)  # 19h30 -> 2h (Paris)
    monday = datetime(2026, 12, 13, 23, tzinfo=timezone.utc)  # lundi 0h à Paris
    night = {"first_begin_ts": sunday_night.timestamp(),
             "last_end_ts": (sunday_night + timedelta(hours=6, minutes=30)).timestamp(),
             "occurrences": [[sunday_night.timestamp(),
                              (sunday_night + timedelta(hours=6, minutes=30)).timestamp()]]}
    assert not date_filter(monday, monday + timedelta(days=7))(night)

    exhibition_start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    exhibition = {"first_begin_ts": exhibition_start.timestamp(),
                  "last_end_ts": (exhibition_start + timedelta(days=90)).timestamp(),
                  "occurrences": [[exhibition_start.timestamp(),
                                   (exhibition_start + timedelta(days=90)).timestamp()]]}
    assert date_filter(monday, monday + timedelta(days=7))(exhibition)


def test_seances_dans_les_metadonnees(store):
    occurrences = store.docstore.search("bientot-0").metadata["occurrences"]
    begin = (NOW + timedelta(days=5)).timestamp()
    assert occurrences == [[pytest.approx(begin), pytest.approx(begin)]]
