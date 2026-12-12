"""Tests de l'évaluation Ragas (unitaires sans réseau + intégration avec seuils de qualité)."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from langchain_core.documents import Document

from chatbot_rag_culture.chatbot import ChatbotResponse, QueryAnalysis, Source
from chatbot_rag_culture.evaluation import (
    METRICS_WITH_REFERENCE,
    EvalCase,
    RagasChatMistral,
    build_reference,
    collect_answers,
    generate_targeted_cases,
    summarize,
    upcoming_events,
)

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def _md(uid, begin, **extra):
    md = {
        "uid": uid, "title": f"Événement {uid}", "description": "Une belle soirée.",
        "first_begin": begin.isoformat(), "first_begin_ts": begin.timestamp(),
        "date_range": "Samedi 19 décembre, 20h00", "location_name": "Le Lieu",
        "address": "1 rue de Paris, 75011 Paris", "keywords": ["jazz"], "status": "Programmé",
    }
    return {**md, **extra}


def fake_store(*metadatas):
    docs = {str(i): Document("texte", metadata=md) for i, md in enumerate(metadatas)}
    return SimpleNamespace(docstore=SimpleNamespace(_dict=docs))


def test_combine_llm_outputs_ignore_les_compteurs_imbriques():
    llm = RagasChatMistral(model="mistral-medium-latest", api_key="test")
    combined = llm._combine_llm_outputs([
        {"token_usage": {"prompt_tokens": 10, "total_tokens": 15,
                         "prompt_tokens_details": {"cached_tokens": 0}}},
        None,
        {"token_usage": {"prompt_tokens": 5, "total_tokens": 7,
                         "prompt_tokens_details": {"cached_tokens": 2}}},
    ])
    assert combined["token_usage"] == {"prompt_tokens": 15, "total_tokens": 22}
    assert combined["model_name"] == "mistral-medium-latest"


def test_build_reference():
    reference = build_reference(_md("a", NOW))
    assert reference == ("L'événement « Événement a » a lieu Samedi 19 décembre, 20h00 "
                         "(Le Lieu, 1 rue de Paris, 75011 Paris).")


def test_upcoming_events_un_par_uid_et_a_venir():
    future, past = datetime(2026, 12, 19, tzinfo=timezone.utc), datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = fake_store(
        _md("b", future), _md("b", future),  # deux chunks du même événement
        _md("a", future),
        _md("passe", past),
        _md("annule", future, status="Annulé"),
        _md("vide", future, description=""),
    )
    assert [md["uid"] for md in upcoming_events(store, NOW)] == ["a", "b"]


class FakeWriter:
    def __init__(self):
        self.prompts = []

    def bind(self, **_):
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(text='{"question": "  Un concert de jazz dans le 11e ?  "}')


def test_generate_targeted_cases():
    future = datetime(2026, 12, 19, tzinfo=timezone.utc)
    store = fake_store(*[_md(f"e{i}", future) for i in range(5)])
    writer = FakeWriter()
    cases = generate_targeted_cases(store, 3, seed=1, now=NOW, llm=writer)
    assert len(cases) == 3 and len({c.uid for c in cases}) == 3
    assert all(c.kind == "ciblée" and c.question == "Un concert de jazz dans le 11e ?" for c in cases)
    assert all(c.reference.startswith("L'événement « Événement e") for c in cases)
    assert "Titre : Événement" in writer.prompts[0]
    # Tirage reproductible
    again = generate_targeted_cases(store, 3, seed=1, now=NOW, llm=FakeWriter())
    assert [c.uid for c in again] == [c.uid for c in cases]


class FakeBot:
    def ask(self, question):
        if "Pérou" in question:
            return ChatbotResponse("Hors sujet.", analysis=QueryAnalysis(intent="hors_sujet"))
        return ChatbotResponse(
            "Je vous propose **Événement a**.",
            sources=[Source("Événement a", "19 déc.", "Le Lieu", None, 0.8, "a")],
            analysis=QueryAnalysis(intent="recherche_evenements", search_query=question),
            contexts=["[1] Événement a ..."],
        )


def test_collect_answers():
    rows = collect_answers(FakeBot(), [
        EvalCase("Du jazz ?", "réf", "ciblée", "a"),
        EvalCase("Du jazz ?", "réf", "ciblée", "z"),
        EvalCase("Capitale du Pérou ?"),
    ])
    assert rows[0]["retrieved_contexts"] == ["[1] Événement a ..."]
    assert [r["expected_found"] for r in rows] == [True, False, None]
    assert rows[2]["retrieved_contexts"] == [] and rows[2]["intent"] == "hors_sujet"


def test_summarize():
    details = pd.DataFrame({
        "kind": ["ciblée", "ciblée", "ouverte"],
        "retrieved_contexts": [["c"], ["c"], []],
        "expected_found": [True, False, None],
        "latency_s": [1.0, 2.0, 3.0],
        "faithfulness": [1.0, 0.5, math.nan],
        "answer_relevancy": [0.8, 0.6, math.nan],
        "context_recall": [1.0, 0.0, math.nan],
        "llm_context_precision_without_reference": [1.0, 0.5, math.nan],
    })
    summary = summarize(details, "juge")
    assert summary["questions"] == 3 and summary["questions_sans_contexte"] == 1
    assert summary["moyennes"]["faithfulness"] == 0.75
    assert summary["evenement_attendu_retrouve"] == 0.5
    assert summary["par_type"]["ouverte"] == {}  # aucune métrique calculée


# --- Intégration : vraie évaluation Ragas (Mistral) avec seuils minimaux -----------------
@pytest.mark.integration
def test_evaluation_ragas_seuils_de_qualite(tmp_path):
    from chatbot_rag_culture.evaluation import evaluate_chatbot
    from chatbot_rag_culture.vectorstore import INDEX_DIR

    if not (INDEX_DIR / "index.faiss").exists():
        pytest.skip("Index Faiss absent : lancez le pipeline")
    details, summary = evaluate_chatbot(targeted=4, include_open=True, output_dir=tmp_path)

    assert (tmp_path / "ragas_details.csv").exists() and (tmp_path / "ragas_summary.json").exists()
    assert set(METRICS_WITH_REFERENCE) <= set(details.columns)
    means = summary["moyennes"]
    # Seuils volontairement prudents : l'évaluation par LLM varie d'une exécution à l'autre.
    assert means["faithfulness"] >= 0.75, summary
    assert means["answer_relevancy"] >= 0.5, summary
    assert means["context_recall"] >= 0.5, summary
    assert means["llm_context_precision_without_reference"] >= 0.3, summary
