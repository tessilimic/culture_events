"""Données de test : des événements fictifs reproduisant les cas réels observés
dans Open Agenda (variantes de « Paris », saisies incohérentes, dates aberrantes…)."""

from datetime import datetime, timezone

import pytest

# Date de référence fixe : les tests ne dépendent pas du jour où on les lance.
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)

PARIS_COORDS = {"lat": 48.8566, "lon": 2.3522}  # Hôtel de Ville
STATUS_SCHEDULED = (
    '{"id": 1, "label": {"fr": "Programm\\u00e9", "en": "Scheduled"}}'
)
STATUS_CANCELED = '{"id": 6, "label": {"fr": "Annul\\u00e9", "en": "Canceled"}}'
ON_SITE = {"id": 1, "label": {"fr": "Sur place"}}


def make_event(uid: str, **overrides) -> dict:
    """Un événement parisien valide et à venir ; ``overrides`` modifie les champs."""
    event = {
        "uid": uid,
        "title_fr": f"Concert {uid}",
        "description_fr": "Un concert de jazz ...",
        "longdescription_fr": "<p>Un <strong>concert</strong> de jazz&nbsp;exceptionnel.</p><p>Entrée libre.</p>",
        "keywords_fr": ["Jazz", "Concert"],
        "conditions_fr": "Gratuit",
        "daterange_fr": "Samedi 9 janvier 2027, 20h00",
        "firstdate_begin": "2027-01-09T19:00:00+00:00",
        "lastdate_end": "2027-01-09T21:00:00+00:00",
        "updatedat": "2026-12-01T10:00:00+00:00",
        "location_name": "Salle Pleyel",
        "location_address": "252 Rue du Faubourg Saint-Honoré, 75008 Paris",
        "location_postalcode": "75008",
        "location_city": "Paris",
        "location_department": "Paris",
        "location_region": "Île-de-France",
        "location_coordinates": dict(PARIS_COORDS),
        "status": STATUS_SCHEDULED,
        "attendancemode": ON_SITE,
        "age_min": None,
        "age_max": None,
        "canonicalurl": f"https://openagenda.com/events/{uid}",
        "originagenda_title": "Agenda culturel de test",
    }
    event.update(overrides)
    return event


@pytest.fixture
def now() -> datetime:
    return NOW


@pytest.fixture
def raw_events() -> list[dict]:
    """Jeu mixte. Les uid commençant par « ok » doivent être conservés, les autres écartés."""
    return [
        # --- À conserver --------------------------------------------------------
        make_event("ok-standard"),
        make_event("ok-majuscules", location_city="PARIS"),
        make_event("ok-arrondissement", location_city="Paris 20ème", location_postalcode="75020"),
        make_event("ok-cp-dans-ville", location_city="75018 Paris", location_postalcode=None),
        make_event("ok-ville-manquante", location_city=None),  # code postal 75008 suffit
        make_event(  # terminé il y a 6 mois : dans l'année d'historique
            "ok-passe-recent",
            firstdate_begin="2026-06-01T18:00:00+00:00",
            lastdate_end="2026-06-01T20:00:00+00:00",
        ),
        make_event(  # commencé il y a 3 ans mais toujours en cours
            "ok-longue-duree",
            firstdate_begin="2023-03-11T19:30:00+00:00",
            lastdate_end="2027-06-17T23:30:00+00:00",
        ),
        make_event("ok-sans-description", description_fr=None, longdescription_fr=None),
        make_event("ok-annule", status=STATUS_CANCELED),
        make_event("ok-ages-incoherents", age_min=12, age_max=6),
        # --- À écarter ----------------------------------------------------------
        make_event(  # « Paris » saisi, mais coordonnées dans la Somme
            "ko-paris-somme",
            location_department="Somme",
            location_postalcode="80000",
            location_coordinates={"lat": 49.894, "lon": 2.295},
        ),
        make_event(  # proche banlieue : dans le rectangle GPS mais pas à Paris
            "ko-issy",
            location_city="Issy-les-Moulineaux",
            location_postalcode="92130",
            location_coordinates={"lat": 48.8245, "lon": 2.2700},
        ),
        make_event("ko-touquet", location_city="Le Touquet-Paris-Plage",
                   location_postalcode="62520",
                   location_coordinates={"lat": 50.52, "lon": 1.59}),
        make_event(  # terminé il y a plus d'un an
            "ko-trop-ancien",
            firstdate_begin="2025-10-01T18:00:00+00:00",
            lastdate_end="2025-10-01T20:00:00+00:00",
        ),
        make_event("ko-an-2503", lastdate_end="2503-03-26T15:30:00+00:00"),
        make_event("ko-date-illisible", firstdate_begin="pas une date"),
        make_event(
            "ko-debut-apres-fin",
            firstdate_begin="2027-02-01T10:00:00+00:00",
            lastdate_end="2027-01-01T10:00:00+00:00",
        ),
        make_event("ko-sans-titre", title_fr="   "),
        make_event(None),  # sans identifiant
    ]


EXPECTED_UIDS = {
    "ok-standard",
    "ok-majuscules",
    "ok-arrondissement",
    "ok-cp-dans-ville",
    "ok-ville-manquante",
    "ok-passe-recent",
    "ok-longue-duree",
    "ok-sans-description",
    "ok-annule",
    "ok-ages-incoherents",
}
