"""Tests de la collecte Open Agenda (sans réseau : l'API est simulée)."""

from datetime import date
from unittest.mock import MagicMock

import pytest
import requests

from chatbot_rag_culture.config import PARIS
from chatbot_rag_culture.openagenda import (
    EXPORT_URL,
    FIELDS,
    build_where_clause,
    fetch_events,
    load_raw,
    save_raw,
)

from .conftest import make_event


def fake_session(payload, status=200):
    response = MagicMock()
    response.json.return_value = payload
    if status >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(f"{status}")
    session = MagicMock()
    session.get.return_value = response
    return session


def test_clause_where_zone_et_periode():
    where = build_where_clause(PARIS, date(2025, 12, 12))
    assert "search(location_city, 'Paris')" in where
    assert "startswith(location_postalcode, '75')" in where
    assert "location_department = 'Paris'" in where
    assert where.endswith("AND lastdate_end >= date'2025-12-12'")


def test_fetch_envoie_les_bons_parametres():
    session = fake_session([make_event("1")])
    fetch_events("where-clause", limit=10, session=session)

    url = session.get.call_args.args[0]
    params = session.get.call_args.kwargs["params"]
    assert url == EXPORT_URL
    assert params["where"] == "where-clause"
    assert params["select"].split(",") == FIELDS
    assert params["limit"] == 10


def test_fetch_retourne_les_evenements():
    records = [make_event("1"), make_event("2")]
    assert fetch_events("w", session=fake_session(records)) == records


def test_fetch_erreur_http():
    with pytest.raises(requests.HTTPError):
        fetch_events("w", session=fake_session({}, status=500))


def test_fetch_reponse_inattendue():
    with pytest.raises(ValueError, match="inattendue"):
        fetch_events("w", session=fake_session({"error_code": "ODSQLError"}))


def test_sauvegarde_et_rechargement(tmp_path):
    records = [make_event("1", title_fr="Théâtre à l'Odéon")]
    path = save_raw(records, tmp_path / "raw" / "events.json")
    assert load_raw(path) == records
