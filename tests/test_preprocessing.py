"""Tests du nettoyage, des filtres (zone, période) et de la structuration."""

import json
import math

import pandas as pd
import pytest

from chatbot_rag_culture.config import PARIS
from chatbot_rag_culture.preprocessing import (
    OUTPUT_COLUMNS,
    check_events,
    chunk_events,
    clean_text,
    extract_label,
    normalize_city,
    parse_coordinates,
    parse_keywords,
    prepare_events,
)

from .conftest import EXPECTED_UIDS, make_event


# --- Fonctions de nettoyage unitaires -----------------------------------------
class TestCleanText:
    def test_html_converti_en_texte(self):
        assert clean_text("<p>Bonjour <b>à</b> tous</p><p>Fin</p>") == "Bonjour à tous\nFin"

    def test_entites_html_et_markdown(self):
        assert clean_text("**Jazz**&nbsp;&amp; blues") == "Jazz & blues"

    @pytest.mark.parametrize("value", [None, "", "   ", "<p> </p>", float("nan")])
    def test_valeurs_vides(self, value):
        assert clean_text(value) is None


class TestExtractLabel:
    @pytest.mark.parametrize(
        "value, expected",
        [
            ('{"id": 6, "label": {"fr": "Annul\\u00e9", "en": "Canceled"}}', "Annulé"),
            ({"id": 1, "label": {"fr": "Sur place"}}, "Sur place"),
            ({"id": 1, "label": "Sur place"}, "Sur place"),
            ({"id": 2, "label": {"en": "Online"}}, "Online"),  # pas de français
            ("Sur place", "Sur place"),
            ("{json cassé", None),
            (None, None),
        ],
    )
    def test_formats(self, value, expected):
        assert extract_label(value) == expected


class TestParseKeywords:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (["Jazz", "jazz", " Concert "], ["Jazz", "Concert"]),  # doublons, espaces
            ('["Théâtre", "Danse"]', ["Théâtre", "Danse"]),
            ("Cirque, Clown", ["Cirque", "Clown"]),
            (None, []),
            (42, []),
        ],
    )
    def test_formats(self, value, expected):
        assert parse_keywords(value) == expected


class TestParseCoordinates:
    def test_valides(self):
        assert parse_coordinates({"lat": 48.85, "lon": 2.35}) == (48.85, 2.35)

    @pytest.mark.parametrize(
        "value",
        [None, {}, {"lat": "abc", "lon": 2}, {"lat": 95, "lon": 2}, {"lat": 0, "lon": 0}],
    )
    def test_invalides(self, value):
        assert parse_coordinates(value) == (None, None)


class TestNormalizeCity:
    @pytest.mark.parametrize(
        "value", ["Paris", "PARIS", "paris", "Paris 20ème", "75018 Paris", "Paris 75020", "Paris 1er"]
    )
    def test_variantes_de_paris(self, value):
        assert normalize_city(value) == "paris"

    @pytest.mark.parametrize(
        "value", ["Le Touquet-Paris-Plage", "Cormeilles-en-Parisis", "Parisot", "Issy-les-Moulineaux"]
    )
    def test_autres_villes(self, value):
        assert normalize_city(value) != "paris"


# --- Pipeline de préparation ----------------------------------------------------
class TestPrepareEvents:
    @pytest.fixture
    def result(self, raw_events, now):
        return prepare_events(raw_events, now=now, zone=PARIS)

    def test_garde_exactement_les_evenements_attendus(self, result):
        events, _ = result
        assert set(events["uid"]) == EXPECTED_UIDS

    def test_rapport_qualite(self, result, raw_events):
        _, report = result
        assert report["total_brut"] == len(raw_events)
        assert report["total_final"] == len(EXPECTED_UIDS)
        assert report["sans_identifiant"] == 1
        assert report["sans_titre"] == 1
        assert report["dates_manquantes"] == 1
        assert report["dates_incoherentes"] == 1
        assert report["dates_aberrantes"] == 1
        assert report["hors_zone"] == 3
        assert report["hors_periode"] == 1
        assert report["sans_description_conserves"] == 1
        assert report["ages_incoherents_corriges"] == 1

    def test_schema_et_types(self, result):
        events, _ = result
        assert list(events.columns) == OUTPUT_COLUMNS
        assert isinstance(events["first_begin"].dtype, pd.DatetimeTZDtype)
        assert str(events["first_begin"].dt.tz) == "UTC"
        assert events["lat"].dtype == "float64"
        assert events["uid"].is_unique

    def test_invariants_verifies(self, result, now):
        events, _ = result
        assert check_events(events, now=now, zone=PARIS) == []

    def test_textes_nettoyes(self, result):
        events, _ = result
        event = events.set_index("uid").loc["ok-standard"]
        assert event["description"] == "Un concert de jazz exceptionnel.\nEntrée libre."
        assert "<" not in event["document"]
        assert event["keywords"] == ["Jazz", "Concert"]
        assert event["status"] == "Programmé"

    def test_document_structure(self, result):
        events, _ = result
        document = events.set_index("uid").loc["ok-standard", "document"]
        assert document.startswith("Titre : Concert ok-standard\nDates : ")
        assert "Lieu : Salle Pleyel, 252 Rue du Faubourg" in document
        assert "Mots-clés : Jazz, Concert" in document
        assert document.endswith("Description : Un concert de jazz exceptionnel.\nEntrée libre.")
        assert "nan" not in document.lower().split()

    def test_statut_annule_mentionne(self, result):
        events, _ = result
        assert "Statut : Annulé" in events.set_index("uid").loc["ok-annule", "document"]

    def test_evenement_sans_description_garde_un_document(self, result):
        events, _ = result
        event = events.set_index("uid").loc["ok-sans-description"]
        assert event["description"] is None or pd.isna(event["description"])
        assert event["document"].startswith("Titre : ")
        assert "Description" not in event["document"]

    def test_ages_incoherents_mis_a_nan(self, result):
        events, _ = result
        event = events.set_index("uid").loc["ok-ages-incoherents"]
        assert math.isnan(event["age_min"]) and math.isnan(event["age_max"])

    def test_doublon_garde_la_version_la_plus_recente(self, now):
        old = make_event("double", title_fr="Ancien titre", updatedat="2026-01-01T00:00:00+00:00")
        new = make_event("double", title_fr="Nouveau titre", updatedat="2026-11-01T00:00:00+00:00")
        events, report = prepare_events([old, new], now=now)
        assert events["title"].tolist() == ["Nouveau titre"]
        assert report["doublons"] == 1

    def test_colonnes_manquantes_dans_la_source(self, now):
        minimal = {k: v for k, v in make_event("min").items()
                   if k not in {"keywords_fr", "age_min", "age_max", "status"}}
        events, _ = prepare_events([minimal], now=now)
        assert events["uid"].tolist() == ["min"]
        assert events.loc[0, "keywords"] == []

    def test_entree_vide(self, now):
        events, report = prepare_events([], now=now)
        assert events.empty and report["total_final"] == 0
        assert check_events(events, now=now) == ["aucun événement"]


# --- Pertinence des filtres : cas limites ---------------------------------------
class TestFiltresLimites:
    @pytest.mark.parametrize(
        "first_begin, last_end, kept",
        [
            ("2025-01-01T00:00:00+00:00", "2025-12-12T12:00:00+00:00", True),   # pile 365 jours avant
            ("2025-01-01T00:00:00+00:00", "2025-12-12T11:59:00+00:00", False),  # 1 minute trop tôt
            # Exposition longue (cas réel 2025 -> 2030) : conservée
            ("2025-05-02T08:00:00+00:00", "2030-06-25T10:00:00+00:00", True),
            # Début dans moins de 3 ans : conservé
            ("2029-12-01T00:00:00+00:00", "2029-12-01T02:00:00+00:00", True),
            # Date bidon observée dans Open Agenda : 01/01/2032 à 01h00
            ("2032-01-01T01:00:00+00:00", "2032-01-01T03:00:00+00:00", False),
            # Fin dans plus de 10 ans (cas réel : an 2503)
            ("2026-12-20T00:00:00+00:00", "2503-03-26T15:30:00+00:00", False),
        ],
    )
    def test_bornes_de_periode(self, now, first_begin, last_end, kept):
        event = make_event("e", firstdate_begin=first_begin, lastdate_end=last_end)
        events, _ = prepare_events([event], now=now)
        assert (len(events) == 1) is kept

    @pytest.mark.parametrize(
        "coords, kept",
        [
            ({"lat": 48.8462, "lon": 2.2550}, True),   # bois de Boulogne (Paris 16e)
            ({"lat": 48.8283, "lon": 2.4330}, True),   # bois de Vincennes (Paris 12e)
            ({"lat": 48.8970, "lon": 2.2860}, True),   # Porte de Champerret (17e)
            ({"lat": 48.9245, "lon": 2.3601}, False),  # Saint-Denis
            ({"lat": 48.7900, "lon": 2.3600}, False),  # Villejuif
        ],
    )
    def test_coordonnees_aux_limites_de_paris(self, now, coords, kept):
        events, _ = prepare_events([make_event("e", location_coordinates=coords)], now=now)
        assert (len(events) == 1) is kept

    def test_coordonnees_absentes_mais_adresse_parisienne(self, now):
        events, _ = prepare_events([make_event("e", location_coordinates=None)], now=now)
        assert len(events) == 1

    @pytest.mark.parametrize(
        "city, postal, address, kept",
        [
            # Cas réels d'Open Agenda : code postal parisien mais autre ville
            ("Bagnolet", "75020", "20 rue Marie-Anne Colombier 93170 Bagnolet", False),
            ("Nogent-sur-Marne", "75012", "23B Avenue de Joinville, 75012 Nogent-sur-Marne", False),
            ("Parigi", "75001", "rue de rivoli, paris", True),  # « Paris » en italien
            ("Issy-les-Moulineaux", "75014", "Parc Montsouris avenue Reille Paris", True),
            ("Le Touquet-Paris-Plage", "75008", "Front de mer, Le Touquet-Paris-Plage", False),
        ],
    )
    def test_ville_et_code_postal_contradictoires(self, now, city, postal, address, kept):
        event = make_event(
            "e", location_city=city, location_postalcode=postal,
            location_address=address, location_name="Lieu",
            location_coordinates={"lat": 48.8650, "lon": 2.4000},  # dans le rectangle de Paris
        )
        events, _ = prepare_events([event], now=now)
        assert (len(events) == 1) is kept

    def test_banlieue_avec_coordonnees_parisiennes_ecartee(self, now):
        """Ville et code postal hors Paris : écarté, même si le point GPS est dans Paris."""
        event = make_event("e", location_city="Montreuil", location_postalcode="93100")
        events, _ = prepare_events([event], now=now)
        assert events.empty


# --- Chunks ---------------------------------------------------------------------
class TestChunkEvents:
    def test_un_chunk_par_evenement_court(self, raw_events, now):
        events, _ = prepare_events(raw_events, now=now)
        chunks = chunk_events(events)
        assert len(chunks) == len(events)
        assert chunks["chunk_id"].is_unique
        assert (chunks["text"].str.len() > 0).all()

    def test_description_longue_decoupee_avec_entete(self, now):
        long_text = " ".join(f"Phrase numéro {i} de la description." for i in range(200))
        events, _ = prepare_events([make_event("long", longdescription_fr=long_text)], now=now)
        chunks = chunk_events(events, chunk_size=500, chunk_overlap=50)
        assert len(chunks) > 1
        assert (chunks["n_chunks"] == len(chunks)).all()
        # Chaque chunk est autonome : il rappelle le titre et le lieu de l'événement
        assert chunks["text"].str.startswith("Titre : Concert long").all()
        assert chunks["text"].str.contains("Lieu : Salle Pleyel").all()

    def test_empreinte_stable(self, raw_events, now):
        events, _ = prepare_events(raw_events, now=now)
        assert chunk_events(events)["text_hash"].tolist() == chunk_events(events)["text_hash"].tolist()


# --- Séances exactes (timings) ------------------------------------------------------
class TestParseTimings:
    @staticmethod
    def parse(value, cutoff="2025-12-12T12:00:00+00:00"):
        from chatbot_rag_culture.preprocessing import parse_timings

        return parse_timings(
            value,
            pd.Timestamp("2026-01-01T10:00:00+00:00"),
            pd.Timestamp("2026-01-31T12:00:00+00:00"),
            pd.Timestamp(cutoff),
        )

    def test_chaine_json_convertie_en_utc_et_triee(self):
        timings = ('[{"begin": "2026-01-10T15:00:00+01:00", "end": "2026-01-10T16:00:00+01:00"},'
                   ' {"begin": "2026-01-03T15:00:00+01:00", "end": "2026-01-03T16:00:00+01:00"}]')
        assert self.parse(timings) == [
            {"begin": "2026-01-03T14:00:00+00:00", "end": "2026-01-03T15:00:00+00:00"},
            {"begin": "2026-01-10T14:00:00+00:00", "end": "2026-01-10T15:00:00+00:00"},
        ]

    def test_seances_anciennes_doublons_et_invalides_ignores(self):
        timings = [
            {"begin": "2024-01-01T10:00:00+00:00", "end": "2024-01-01T11:00:00+00:00"},  # trop ancienne
            {"begin": "2026-01-05T10:00:00+00:00", "end": "2026-01-05T11:00:00+00:00"},
            {"begin": "2026-01-05T10:00:00+00:00", "end": "2026-01-05T11:00:00+00:00"},  # doublon
            {"begin": "2026-01-06T12:00:00+00:00", "end": "2026-01-06T11:00:00+00:00"},  # fin < début
            {"begin": "pas une date", "end": None},
            "n'importe quoi",
        ]
        assert self.parse(timings) == [
            {"begin": "2026-01-05T10:00:00+00:00", "end": "2026-01-05T11:00:00+00:00"}
        ]

    @pytest.mark.parametrize("value", [None, "", "{json cassé", "[]", []])
    def test_repli_sur_la_periode_globale(self, value):
        assert self.parse(value) == [
            {"begin": "2026-01-01T10:00:00+00:00", "end": "2026-01-31T12:00:00+00:00"}
        ]


def test_prepare_events_conserve_les_seances(now):
    timings = [
        {"begin": "2027-01-06T18:00:00+00:00", "end": "2027-01-06T20:00:00+00:00"},
        {"begin": "2027-01-13T18:00:00+00:00", "end": "2027-01-13T20:00:00+00:00"},
    ]
    events, _ = prepare_events([make_event("recurrent", timings=json.dumps(timings))], now=now)
    assert [o["begin"] for o in events.loc[0, "occurrences"]] == [
        "2027-01-06T18:00:00+00:00", "2027-01-13T18:00:00+00:00"
    ]
