"""Tests de l'export vers Embedding Projector."""

from datetime import timedelta

import numpy as np
import pytest

from chatbot_rag_culture.projector import METADATA_COLUMNS, _arrondissement, export_projector
from chatbot_rag_culture.vectorstore import build_vectorstore

from .conftest import NOW
from .test_vectorstore import QueryEmbeddings, data  # noqa: F401  (fixture réutilisée)


@pytest.fixture
def store(data):  # noqa: F811
    events, chunks, vectors = data
    return build_vectorstore(chunks, events, vectors, QueryEmbeddings({}), kind="flat")


def read_metadata(path):
    return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]


def test_un_point_par_evenement_aligne_sur_les_metadonnees(store, data, tmp_path):  # noqa: F811
    events, chunks, vectors = data
    summary = export_projector(store, tmp_path, max_points=None, now=NOW)

    exported = np.loadtxt(tmp_path / "vectors.tsv", delimiter="\t")
    rows = read_metadata(tmp_path / "metadata.tsv")
    assert summary["points_exportes"] == len(events) == len(exported) == len(rows) - 1
    assert rows[0] == METADATA_COLUMNS
    assert all(len(row) == len(METADATA_COLUMNS) for row in rows)

    # La ligne i des vecteurs correspond bien à l'événement de la ligne i des métadonnées
    first_chunk_row = {uid: i for i, uid in reversed(list(enumerate(chunks["uid"])))}
    for vector, row in zip(exported, rows[1:]):
        expected = vectors[first_chunk_row[row[-1]]]
        np.testing.assert_allclose(vector, expected / np.linalg.norm(expected), atol=1e-4)


def test_periode_et_valeurs_manquantes(store, tmp_path):
    export_projector(store, tmp_path, max_points=None, now=NOW + timedelta(days=15))
    rows = {row[-1]: dict(zip(METADATA_COLUMNS, row)) for row in read_metadata(tmp_path / "metadata.tsv")[1:]}
    assert rows["bientot"]["periode"] == "passé"  # le 5e jour, déjà terminé au 15e
    assert rows["plus-tard"]["periode"] == "à venir / en cours"
    assert rows["bientot"]["arrondissement"] == "8e"
    assert rows["bientot"]["mot_cle"] == "jazz"


def test_echantillon_limite(store, tmp_path):
    summary = export_projector(store, tmp_path, max_points=10, now=NOW)
    assert summary["points_exportes"] == 10
    assert summary["evenements_dans_l_index"] == 36
    assert len(read_metadata(tmp_path / "metadata.tsv")) == 11


@pytest.mark.parametrize(
    "postal, expected",
    [("75001", "1er"), ("75008", "8e"), ("75116", "16e"), ("75020", "20e"),
     ("75270", None), ("73013", None), (None, None)],
)
def test_arrondissement(postal, expected):
    assert _arrondissement(postal) == expected
