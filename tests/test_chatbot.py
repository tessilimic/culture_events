"""Tests du chatbot (sans réseau : modèles de langage simulés, base Faiss synthétique)."""

import json
from datetime import date, datetime, timedelta, timezone

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from chatbot_rag_culture.chatbot import (
    NO_RESULT_ANSWER,
    OUT_OF_SCOPE_ANSWER,
    ChatSession,
    CultureChatbot,
    QueryAnalysis,
    Source,
    child_ages,
    drop_unrequested_today,
    filter_by_age,
    filter_by_score,
    format_context,
    format_profile,
    format_today,
    mentions_time,
    reference_dates,
    resolve_period,
    unknown_titles,
)
from chatbot_rag_culture.vectorstore import build_vectorstore

from .conftest import NOW
from .test_vectorstore import QueryEmbeddings, data, vector_of  # noqa: F401


class ScriptedChatModel(BaseChatModel):
    """Faux modèle : renvoie les réponses prévues dans l'ordre et enregistre les prompts."""

    responses: list[str]
    prompts: list[list] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.prompts.append(messages)
        text = self.responses[len(self.prompts) - 1]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])

    @property
    def _llm_type(self) -> str:
        return "scripted"


def analysis_json(intent="recherche_evenements", query="q-bientot", **dates) -> str:
    return json.dumps({"intent": intent, "search_query": query, **dates})


@pytest.fixture
def store(data):  # noqa: F811
    events, chunks, vectors = data
    queries = {
        "q-bientot": vector_of(chunks, vectors, "bientot"),
        "q-passe": vector_of(chunks, vectors, "passe"),
        "q-plus-tard": vector_of(chunks, vectors, "plus-tard"),
        # Requête « sans rapport » : vecteur opposé, similarité négative avec tout
        "q-rien": -vector_of(chunks, vectors, "bientot"),
        "question brute": vector_of(chunks, vectors, "plus-tard"),
    }
    return build_vectorstore(chunks, events, vectors, QueryEmbeddings(queries), kind="flat")


def make_bot(store, analysis: str, answers=("Réponse rédigée.",), **kwargs):
    analysis_llm = ScriptedChatModel(responses=[analysis], prompts=[])
    llm = ScriptedChatModel(responses=list(answers), prompts=[])
    # Base synthétique : vecteurs aléatoires, scores faibles -> seuils désactivés par défaut
    kwargs.setdefault("min_score", -1.0)
    kwargs.setdefault("max_gap", 2.0)
    bot = CultureChatbot(store=store, llm=llm, analysis_llm=analysis_llm, top_k=3, **kwargs)
    return bot, analysis_llm, llm


def prompt_text(model: ScriptedChatModel, call: int = 0) -> str:
    return "\n".join(m.content for m in model.prompts[call])


# --- Routage selon l'intention ----------------------------------------------------------
def test_hors_sujet_reponse_fixe_sans_appel_au_modele(store):
    bot, _, llm = make_bot(store, analysis_json("hors_sujet", ""))
    response = bot.ask("Qui a gagné la coupe du monde ?", now=NOW)
    assert response.answer == OUT_OF_SCOPE_ANSWER
    assert response.sources == []
    assert llm.prompts == []


def test_conversation_sans_recherche(store):
    bot, _, llm = make_bot(store, analysis_json("conversation", ""), answers=["Bonjour !"])
    response = bot.ask("Bonjour", now=NOW)
    assert response.answer == "Bonjour !"
    assert response.sources == []
    assert "CONTEXTE" not in prompt_text(llm)  # aucun événement transmis


def test_recherche_contexte_et_sources(store):
    bot, analysis_llm, llm = make_bot(store, analysis_json(query="q-bientot"))
    response = bot.ask("Un concert bientôt ?", now=NOW)

    assert response.answer == "Réponse rédigée."
    assert response.sources[0].title == "Concert bientot"
    assert response.sources[0].score == pytest.approx(1.0, abs=1e-3)
    # Le modèle de rédaction reçoit les événements retrouvés, avec leur score
    prompt = prompt_text(llm)
    assert "[1] Concert bientot  (similarité : 1.00)" in prompt
    assert "Lieu : Salle Pleyel" in prompt and "Lien : https://openagenda.com/events/bientot" in prompt
    assert "Un concert bientôt ?" in prompt
    # Le modèle d'analyse reçoit la date du jour et les repères de dates
    analysis_prompt = prompt_text(analysis_llm)
    assert "samedi 12 décembre 2026" in analysis_prompt
    assert "ce week-end : du samedi 2026-12-12 au dimanche 2026-12-13" in analysis_prompt


def test_evenements_passes_exclus_par_defaut(store):
    bot, _, _ = make_bot(store, analysis_json(query="q-passe"))
    response = bot.ask("Le concert passé ?", now=NOW)
    assert "passe" not in {s.uid for s in response.sources}
    assert response.date_from == NOW


def test_evenements_passes_si_demandes(store):
    bot, _, _ = make_bot(store, analysis_json(query="q-passe", include_past=True))
    response = bot.ask("Quels concerts ont eu lieu ?", now=NOW)
    assert response.sources[0].uid == "passe"


def test_periode_demandee_respectee(store):
    start, end = (NOW + timedelta(days=55)).date(), (NOW + timedelta(days=65)).date()
    bot, _, llm = make_bot(
        store, analysis_json(query="q-bientot", date_from=str(start), date_to=str(end))
    )
    response = bot.ask("Et dans deux mois ?", now=NOW)
    assert {s.uid for s in response.sources} <= {"plus-tard", "long-cours"}
    assert "événements entre le" in prompt_text(llm)


def test_aucun_resultat_reponse_honnete_sans_appel_au_modele(store):
    bot, _, llm = make_bot(store, analysis_json(query="q-rien"), min_score=0.99)
    response = bot.ask("Un concert de musique mongole ?", now=NOW)
    assert response.answer.startswith(NO_RESULT_ANSWER.split("{")[0][:40])
    assert response.sources == []
    assert llm.prompts == []


def test_analyse_illisible_recherche_avec_la_question(store):
    bot, _, _ = make_bot(store, "ceci n'est pas du JSON")
    response = bot.ask("question brute", now=NOW)
    assert response.analysis.intent == "recherche_evenements"
    assert response.sources[0].uid == "plus-tard"


@pytest.mark.parametrize("value", ["", "null", None])
def test_dates_vides_acceptees(value):
    analysis = QueryAnalysis.model_validate(
        {"intent": "recherche_evenements", "search_query": None, "date_from": value}
    )
    assert analysis.date_from is None and analysis.search_query == ""


def test_question_vide(store):
    bot, analysis_llm, _ = make_bot(store, analysis_json())
    assert "Posez-moi une question" in bot.ask("   ").answer
    assert analysis_llm.prompts == []


# --- Historique et profil -------------------------------------------------------------
def test_historique_transmis_et_limite(store):
    bot, analysis_llm, llm = make_bot(store, analysis_json())
    history = []
    for i in range(5):
        history += [HumanMessage(f"question {i}"), AIMessage(f"réponse {i}")]
    bot.ask("Et en janvier ?", history=history, now=NOW)
    sent = analysis_llm.prompts[0]
    assert "question 0" not in prompt_text(analysis_llm)  # trop ancien
    assert "réponse 4" in prompt_text(analysis_llm) and "réponse 4" in prompt_text(llm)
    assert len(sent) == 1 + 6 + 1  # système + 6 messages d'historique + question


def test_profil_transmis(store):
    bot, analysis_llm, llm = make_bot(store, analysis_json())
    profile = {"centres_interet": ["jazz", "théâtre"], "quartier": "11e", "avec_enfants": True}
    bot.ask("Une idée de sortie ?", profile=profile, now=NOW)
    expected = "centres interet : jazz, théâtre ; quartier : 11e ; avec enfants : oui"
    assert expected in prompt_text(analysis_llm)
    assert expected in prompt_text(llm)


def test_session_memorise_la_conversation(store):
    analysis_llm = ScriptedChatModel(responses=[analysis_json(), analysis_json()], prompts=[])
    llm = ScriptedChatModel(responses=["Première réponse.", "Deuxième réponse."], prompts=[])
    bot = CultureChatbot(store=store, llm=llm, analysis_llm=analysis_llm, top_k=3,
                         min_score=-1, max_gap=2)
    session = ChatSession(bot, {"quartier": "11e"})
    session.ask("Du jazz ?", now=NOW)
    session.ask("Et en janvier ?", now=NOW)
    assert [m.content for m in session.history] == [
        "Du jazz ?", "Première réponse.", "Et en janvier ?", "Deuxième réponse."
    ]
    assert "Première réponse." in prompt_text(analysis_llm, 1)


# --- Fonctions utilitaires ------------------------------------------------------------
@pytest.mark.parametrize(
    "now, weekend",
    [
        (datetime(2026, 12, 12, 12, tzinfo=timezone.utc), "du samedi 2026-12-12 au dimanche 2026-12-13"),
        (datetime(2026, 12, 13, 12, tzinfo=timezone.utc), "du dimanche 2026-12-13 au dimanche 2026-12-13"),
        (datetime(2026, 12, 16, 12, tzinfo=timezone.utc), "du samedi 2026-12-19 au dimanche 2026-12-20"),
        # 23h30 UTC le 31/12 = 0h30 le 1er janvier à Paris
        (datetime(2026, 12, 31, 23, 30, tzinfo=timezone.utc), "du samedi 2027-01-02 au dimanche 2027-01-03"),
    ],
)
def test_repere_week_end(now, weekend):
    assert f"- ce week-end : {weekend}" in reference_dates(now)


def test_repere_mois_prochain_en_decembre():
    text = reference_dates(datetime(2026, 12, 12, tzinfo=timezone.utc))
    assert "le mois prochain : du vendredi 2027-01-01 au dimanche 2027-01-31" in text


def test_format_today():
    assert format_today(NOW) == "samedi 12 décembre 2026"


def test_format_profile_vide():
    assert format_profile(None) == format_profile({"quartier": None}) == "non renseigné"


class TestResolvePeriod:
    def test_par_defaut_a_partir_de_maintenant(self):
        assert resolve_period(QueryAnalysis(intent="recherche_evenements"), NOW) == (NOW, None)

    def test_periode_future(self):
        analysis = QueryAnalysis(intent="recherche_evenements",
                                 date_from=date(2027, 1, 1), date_to=date(2027, 1, 31))
        start, end = resolve_period(analysis, NOW)
        assert start.date() == date(2027, 1, 1) and start.hour == 0
        assert end.date() == date(2027, 1, 31) and end.hour == 23

    def test_dates_inversees(self):
        analysis = QueryAnalysis(intent="recherche_evenements",
                                 date_from=date(2027, 1, 31), date_to=date(2027, 1, 1))
        start, end = resolve_period(analysis, NOW)
        assert start.date() == date(2027, 1, 1) and end.date() == date(2027, 1, 31)

    def test_periode_commencee_tronquee_a_maintenant(self):
        analysis = QueryAnalysis(intent="recherche_evenements",
                                 date_from=date(2026, 12, 1), date_to=date(2026, 12, 31))
        start, end = resolve_period(analysis, NOW)
        assert start == NOW and end.date() == date(2026, 12, 31)

    def test_periode_passee_sans_demande_explicite(self):
        analysis = QueryAnalysis(intent="recherche_evenements",
                                 date_from=date(2026, 6, 1), date_to=date(2026, 6, 30))
        assert resolve_period(analysis, NOW) == (NOW, None)

    def test_periode_passee_demandee(self):
        analysis = QueryAnalysis(intent="recherche_evenements", include_past=True,
                                 date_from=date(2026, 6, 1), date_to=date(2026, 6, 30))
        start, end = resolve_period(analysis, NOW)
        assert start.date() == date(2026, 6, 1) and end.date() == date(2026, 6, 30)


def _doc(title, **metadata):
    base = {"title": title, "uid": title, "first_begin": "2027-01-09T19:00:00+00:00",
            "date_range": "Samedi 9 janvier", "location_name": "Lieu", "address": None,
            "url": None, "description": None}
    return Document(page_content=title, metadata={**base, **metadata})


def test_filtre_par_score():
    results = [(_doc("a"), 0.80), (_doc("b"), 0.76), (_doc("c"), 0.73), (_doc("d"), 0.69)]
    kept = filter_by_score(results, min_score=0.70, max_gap=0.06)
    assert [d.metadata["title"] for d, _ in kept] == ["a", "b"]
    assert filter_by_score([]) == []


def test_contexte_formate():
    long_description = "mot " * 400
    context = format_context([
        (_doc("Concert", status="Annulé", conditions="Gratuit", description=long_description,
              keywords=["jazz"], age_min=6, age_max=None), 0.812),
    ])
    assert context.startswith("[1] Concert  (similarité : 0.81)")
    assert "Statut : Annulé" in context and "Tarifs et conditions : Gratuit" in context
    assert "Âge : 6 à ? ans" in context and "Mots-clés : jazz" in context
    assert context.endswith("…") and len(context) < 900


def test_detection_de_titres_inventes():
    sources = [Source("Jam • MAXENCE LEROY", "dim.", "Le Baiser Salé", None, 0.8, "1")]
    answer = "Je vous propose **Jam • Maxence Leroy** et **Un concert imaginaire**."
    assert unknown_titles(answer, sources) == ["Un concert imaginaire"]
    assert unknown_titles("Rien en gras.", sources) == []
    # Les dates mises en gras ne sont pas des titres inventés
    dates = ("Pour le **12 et 13 décembre 2026**, la semaine du **14 au 20 December**, "
             "**en janvier 2027**, **ce week-end** ou **next week**.")
    assert unknown_titles(dates, sources) == []
    # … mais un vrai titre qui contient une date reste vérifié
    assert unknown_titles("**Concert du 14 juillet au Champ-de-Mars**", sources) == [
        "Concert du 14 juillet au Champ-de-Mars"
    ]


def test_seances_de_la_periode_dans_le_contexte():
    from chatbot_rag_culture.chatbot import format_occurrences

    base = datetime(2027, 1, 2, 10, tzinfo=timezone.utc)  # samedi 2 janvier, 11h à Paris
    occurrences = [[(base + timedelta(days=7 * i)).timestamp(),
                    (base + timedelta(days=7 * i, hours=1)).timestamp()] for i in range(10)]
    text = format_occurrences(occurrences, base - timedelta(hours=1), base + timedelta(days=8))
    assert text == "samedi 2 janvier 2027 à 11h00; samedi 9 janvier 2027 à 11h00"
    assert format_occurrences(occurrences, base, None).endswith("(et 5 autres)")
    assert format_occurrences(occurrences, base + timedelta(days=100), None) is None
    assert format_occurrences([], base, None) is None

    context = format_context([(_doc("Atelier", occurrences=occurrences), 0.8)], base, None)
    assert "Séances dans la période demandée : samedi 2 janvier 2027 à 11h00; " in context
    assert "Tarifs et conditions : non communiqués" in context


# --- Période « aujourd'hui » non demandée --------------------------------------------
TODAY = date(2026, 12, 12)  # NOW en heure de Paris


def _today_only(**kwargs):
    return QueryAnalysis(intent="recherche_evenements", date_from=TODAY, date_to=TODAY, **kwargs)


@pytest.mark.parametrize("text, expected", [
    ("Où voir l'exposition William Klein ?", False),
    ("Où puis-je assister à une scène ouverte ?", False),
    ("Un concert ce soir ?", True),
    ("Que faire aujourd'hui ?", True),
    ("Des expos samedi ?", True),
    ("Le 12 décembre ?", True),
    ("Anything tonight?", True),
    ("Pendant les vacances de Noël ?", True),
])
def test_mentions_time(text, expected):
    assert mentions_time(text) is expected


def test_drop_unrequested_today_annule_la_periode_inventee():
    result = drop_unrequested_today(_today_only(), "Où voir l'exposition au Jeu de Paume ?", [], NOW)
    assert (result.date_from, result.date_to) == (None, None)


def test_drop_unrequested_today_garde_les_periodes_demandees():
    analysis = _today_only()
    assert drop_unrequested_today(analysis, "Un concert ce soir ?", [], NOW) is analysis
    # Relance : la période vient d'un message précédent de l'utilisateur
    history = [HumanMessage("Que faire aujourd'hui ?"), AIMessage("Voici…")]
    assert drop_unrequested_today(analysis, "Et pour les enfants ?", history, NOW) is analysis
    # Autre période que « aujourd'hui » : jamais modifiée
    weekend = QueryAnalysis(intent="recherche_evenements", date_from=TODAY,
                            date_to=TODAY + timedelta(days=1))
    assert drop_unrequested_today(weekend, "Où sortir ?", [], NOW) is weekend


def test_chatbot_n_applique_pas_une_periode_non_demandee(store):
    bot, _, _ = make_bot(store, analysis_json(date_from="2026-12-12", date_to="2026-12-12"))
    response = bot.ask("Où voir un concert ?", now=NOW)
    assert response.date_from == NOW and response.date_to is None


# --- Filtre strict sur l'âge des enfants ----------------------------------------------
@pytest.mark.parametrize("profile, expected", [
    (None, []),
    ({"avec_enfants": True}, []),
    ({"ages_des_enfants": "6 et 9 ans"}, [6, 9]),
    ({"ages_des_enfants": [9, 6, 6]}, [6, 9]),
    ({"ages_des_enfants": "6, 9 et 45"}, [6, 9]),  # un adulte n'est pas un enfant
])
def test_child_ages(profile, expected):
    assert child_ages(profile) == expected


def test_filter_by_age():
    def doc(name, age_min=None, age_max=None):
        return Document(name, metadata={"age_min": age_min, "age_max": age_max}), 0.8

    results = [doc("2-6", 2, 6), doc("3-5", 3, 5), doc("2-10", 2, 10), doc("6-12", 6, 12),
               doc("10+", 10, None), doc("sans âge"), doc("adultes", 18, 99)]
    kept = [d.page_content for d, _ in filter_by_age(results, [6, 9])]
    assert kept == ["2-10", "6-12", "sans âge"]
    assert filter_by_age(results, []) == results


def test_chatbot_applique_le_filtre_d_age(store):
    bot, _, _ = make_bot(store, analysis_json(), answers=["A", "B"])
    first = bot.ask("Une sortie ?", now=NOW).sources
    assert first
    excluded = first[0].uid
    for doc in store.docstore._dict.values():  # l'événement le mieux classé : 2 à 5 ans
        if doc.metadata["uid"] == excluded:
            doc.metadata.update(age_min=2, age_max=5)

    bot.analysis_llm.responses.append(analysis_json())
    second = bot.ask("Une sortie ?", profile={"ages_des_enfants": [6, 9]}, now=NOW).sources
    assert second and excluded not in {s.uid for s in second}
