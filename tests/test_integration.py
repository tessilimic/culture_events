"""Tests d'intégration : appels RÉELS à l'API Open Agenda et à Mistral.

Exclus par défaut (réseau, quota). Pour les lancer :
    uv run pytest -m integration
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from chatbot_rag_culture.config import LOOKBACK_DAYS, PARIS
from chatbot_rag_culture.openagenda import build_where_clause, fetch_events
from chatbot_rag_culture.preprocessing import check_events, chunk_events, prepare_events

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def live():
    now = datetime.now(timezone.utc)
    since = (now - timedelta(days=LOOKBACK_DAYS)).date()
    records = fetch_events(build_where_clause(PARIS, since), limit=300)
    events, report = prepare_events(records, now=now, zone=PARIS)
    return now, records, events, report


def test_api_retourne_des_evenements_avec_les_champs_attendus(live):
    _, records, _, _ = live
    assert len(records) == 300
    for field in ["uid", "title_fr", "firstdate_begin", "lastdate_end", "location_coordinates"]:
        assert field in records[0]


def test_la_majorite_des_evenements_est_conservee(live):
    """Le pré-filtrage serveur doit déjà bien cibler Paris : peu de pertes au nettoyage."""
    _, records, events, report = live
    assert len(events) >= 0.8 * len(records), report


def test_donnees_reelles_respectent_les_invariants(live):
    now, _, events, _ = live
    assert check_events(events, now=now, zone=PARIS) == []
    # Contrôle indépendant de la règle de filtrage : chaque événement retenu
    # indique Paris dans sa ville, son adresse ou son nom de lieu.
    place = (events["city"].fillna("") + " " + events["address"].fillna("") + " "
             + events["location_name"].fillna(""))
    not_paris = events.loc[~place.str.lower().str.contains("paris")]
    # Tolérance : ville absente mais code postal parisien (adresse incomplète)
    assert not_paris["city"].isna().all(), not_paris[["city", "postal_code", "address"]]


def test_mistral_vectorise_de_vrais_evenements(live):
    from chatbot_rag_culture.config import get_mistral_api_key
    from chatbot_rag_culture.embeddings import create_mistral_client, embed_texts

    try:
        api_key = get_mistral_api_key()
    except RuntimeError:
        pytest.skip("MISTRAL_API_KEY non configurée")

    _, _, events, _ = live
    chunks = chunk_events(events.head(5))
    vectors = embed_texts(chunks["text"].tolist(), create_mistral_client(api_key))
    assert vectors.shape == (len(chunks), 1024)  # dimension de mistral-embed
    assert np.isfinite(vectors).all()


# --- Vecteurs produits par le pipeline (data/processed) ------------------------
# Ces tests vérifient les fichiers générés par :
#     uv run python -m chatbot_rag_culture.pipeline
# Ils sont ignorés si le pipeline n'a pas encore été lancé avec la vectorisation.


@pytest.fixture(scope="module")
def artifacts():
    import pandas as pd

    from chatbot_rag_culture.config import PROCESSED_DIR

    vectors_path = PROCESSED_DIR / "embeddings.npy"
    if not vectors_path.exists():
        pytest.skip("Vecteurs absents : lancez le pipeline sans --skip-embeddings")
    events = pd.read_parquet(PROCESSED_DIR / "events.parquet")
    chunks = pd.read_parquet(PROCESSED_DIR / "chunks.parquet")
    vectors = np.load(vectors_path)
    return events, chunks, vectors


@pytest.fixture(scope="module")
def mistral_client():
    from chatbot_rag_culture.config import get_mistral_api_key
    from chatbot_rag_culture.embeddings import create_mistral_client

    try:
        return create_mistral_client(get_mistral_api_key())
    except RuntimeError:
        pytest.skip("MISTRAL_API_KEY non configurée")


def test_un_vecteur_par_chunk_et_chaque_evenement_vectorise(artifacts):
    events, chunks, vectors = artifacts
    assert vectors.shape == (len(chunks), 1024)
    assert set(chunks["uid"]) == set(events["uid"])  # aucun événement oublié


def test_vecteurs_valides(artifacts):
    _, chunks, vectors = artifacts
    assert vectors.dtype == np.float32
    assert np.isfinite(vectors).all()
    # mistral-embed renvoie des vecteurs normalisés (norme 1)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
    # Textes identiques <=> vecteurs identiques (le cache ne mélange pas les textes)
    assert len(np.unique(vectors.round(5), axis=0)) == chunks["text_hash"].nunique()


def test_vecteurs_alignes_sur_les_textes(artifacts, mistral_client):
    """Re-vectorise quelques chunks au hasard : on doit retrouver le vecteur stocké
    à la même ligne (détecte un décalage entre chunks.parquet et embeddings.npy)."""
    from chatbot_rag_culture.embeddings import embed_texts

    _, chunks, vectors = artifacts
    sample = chunks.sample(5, random_state=42)
    fresh = embed_texts(sample["text"].tolist(), mistral_client)
    stored = vectors[sample.index.to_numpy()]
    similarities = (fresh * stored).sum(axis=1)
    assert (similarities > 0.99).all(), similarities


@pytest.mark.parametrize(
    "question, mot_attendu",
    [
        ("concert de jazz", "jazz"),
        ("atelier pour enfants", "enfant"),
        ("exposition de photographie", "photo"),
        ("visite d'un monument pendant les journées du patrimoine", "patrimoine"),
    ],
)
def test_recherche_semantique_pertinente(artifacts, mistral_client, question, mot_attendu):
    """Les 10 événements les plus proches d'une question doivent majoritairement
    en parler : c'est ce que fera la recherche du chatbot RAG."""
    from chatbot_rag_culture.embeddings import embed_texts

    _, chunks, vectors = artifacts
    query = embed_texts([question], mistral_client)[0]
    top = (
        chunks.assign(score=vectors @ query)
        .sort_values("score", ascending=False)
        .drop_duplicates("uid")
        .head(10)
    )
    share = top["text"].str.lower().str.contains(mot_attendu).mean()
    assert share >= 0.7, top[["score", "title"]]
