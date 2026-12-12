"""Évaluation automatique de la qualité des réponses avec Ragas.

Métriques (scores entre 0 et 1, plus c'est haut mieux c'est) :

- **faithfulness** (fidélité au contexte) : part des affirmations de la réponse qui
  sont justifiées par les événements retrouvés. Mesure les hallucinations.
- **answer_relevancy** (pertinence de la réponse) : à quel point la réponse répond à
  la question (Ragas régénère des questions à partir de la réponse et compare leurs
  embeddings à la question posée).
- **context_recall** (couverture documentaire) : part des informations de la réponse
  de référence retrouvées dans les contextes. Mesure si la recherche Faiss ramène
  bien les bons documents. Nécessite une référence.
- **llm_context_precision_without_reference** (précision du contexte) : part des
  événements retrouvés réellement utiles, en tenant compte de leur rang.

Jeu d'évaluation :

1. Questions « ciblées », générées à partir d'événements à venir tirés au hasard dans
   l'index : un modèle écrit la question qu'un habitant poserait pour trouver
   l'événement, sans citer son titre ; la référence (titre, dates, lieu) est construite
   à partir des métadonnées, donc exacte. Toutes les métriques s'appliquent.
2. Questions « ouvertes » rédigées à la main, sans réponse unique : toutes les
   métriques sauf context_recall.

Lancement :
    uv run python -m chatbot_rag_culture.evaluation --targeted 8

Les résultats (détail par question + moyennes) sont écrits dans data/processed/evaluation/.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel

from .chatbot import ANSWER_MODEL, ChatbotResponse, CultureChatbot
from .config import PROCESSED_DIR, get_mistral_api_key
from .vectorstore import MistralEmbeddings

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # pas de télémétrie

logger = logging.getLogger(__name__)

EVAL_DIR = PROCESSED_DIR / "evaluation"
# Modèle évaluateur : mistral-medium est rapide (~5 s par question pour 4 métriques).
# mistral-large est plus indépendant du générateur, mais ~15 fois plus lent.
JUDGE_MODEL = ANSWER_MODEL
GENERATOR_MODEL = "mistral-small-latest"  # écrit les questions ciblées

METRICS_WITH_REFERENCE = [
    "faithfulness", "answer_relevancy", "context_recall", "llm_context_precision_without_reference",
]
METRICS_WITHOUT_REFERENCE = [
    "faithfulness", "answer_relevancy", "llm_context_precision_without_reference",
]

OPEN_QUESTIONS = [
    "Quels concerts de jazz me conseillez-vous dans les prochaines semaines ?",
    "Je cherche une exposition de photographie à Paris.",
    "Une activité pour des enfants de 6 ans pendant les vacances de Noël ?",
    "Y a-t-il des visites guidées gratuites ce mois-ci ?",
    "Je voudrais aller voir une pièce de théâtre, des idées ?",
    "Quels ateliers créatifs pour adultes sont proposés prochainement ?",
]


class RagasChatMistral(ChatMistralAI):
    """ChatMistralAI compatible avec Ragas.

    Ragas demande plusieurs générations par appel (answer_relevancy). LangChain
    additionne alors les compteurs de jetons de Mistral, dont certains sont des
    dictionnaires imbriqués : TypeError dans ``_combine_llm_outputs``. On ne garde
    que les compteurs numériques.
    """

    def _combine_llm_outputs(self, llm_outputs: list[dict | None]) -> dict:
        usage: dict[str, float] = {}
        for output in llm_outputs:
            for key, value in ((output or {}).get("token_usage") or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    usage[key] = usage.get(key, 0) + value
        return {"token_usage": usage, "model_name": self.model}


def create_judge(model: str = JUDGE_MODEL) -> RagasChatMistral:
    # Nouvelle instance à chaque évaluation : le client HTTP asynchrone est lié à la
    # boucle d'événements de l'appel précédent (« Event loop is closed » sinon).
    return RagasChatMistral(
        model=model, temperature=0, api_key=get_mistral_api_key(), max_retries=5, timeout=120
    )


# --- Jeu d'évaluation ----------------------------------------------------------------
@dataclass
class EvalCase:
    question: str
    reference: str | None = None
    kind: str = "ouverte"  # « ciblée » (avec référence) ou « ouverte »
    uid: str | None = None  # événement attendu (questions ciblées)


def upcoming_events(store: FAISS, now: datetime) -> list[dict]:
    """Métadonnées des événements à venir de l'index (un par uid)."""
    seen, events = set(), []
    for doc in store.docstore._dict.values():
        md = doc.metadata
        if md["uid"] in seen or md["first_begin_ts"] < now.timestamp():
            continue
        if md.get("status") not in (None, "", "Programmé") or not md.get("description"):
            continue
        seen.add(md["uid"])
        events.append(md)
    events.sort(key=lambda md: md["uid"])  # ordre stable pour le tirage aléatoire
    return events


def build_reference(md: dict) -> str:
    """Réponse de référence, construite à partir des métadonnées (donc exacte)."""
    place = ", ".join(p for p in (md.get("location_name"), md.get("address")) if p)
    dates = md.get("date_range") or md["first_begin"][:10]
    reference = f"L'événement « {md['title']} » a lieu {dates}"
    if place:
        reference += f" ({place})"
    return reference + "."


class GeneratedQuestion(BaseModel):
    question: str


QUESTION_PROMPT = """Voici un événement culturel à Paris.

Titre : {title}
Dates : {dates}
Lieu : {place}
Mots-clés : {keywords}
Description : {description}

Écris la question qu'un habitant poserait à un assistant de sorties culturelles pour \
trouver cet événement : une phrase courte et naturelle (20 mots maximum), en français. \
Ne cite pas le titre exact : décris le type d'activité et un ou deux éléments \
distinctifs (thème, lieu, public ou artiste), sans recopier la description. \
Ne mentionne pas de date précise. Réponds en JSON : {{"question": "..."}}"""


def generate_targeted_cases(
    store: FAISS,
    n: int,
    seed: int = 7,
    now: datetime | None = None,
    llm: Any = None,
) -> list[EvalCase]:
    """Questions ciblées : un événement tiré au hasard -> une question naturelle."""
    now = now or datetime.now(timezone.utc)
    events = upcoming_events(store, now)
    sample = random.Random(seed).sample(events, min(n, len(events)))
    llm = llm or ChatMistralAI(
        model=GENERATOR_MODEL, temperature=0, api_key=get_mistral_api_key(), max_retries=5
    )
    writer = llm.bind(response_format={"type": "json_object"})
    cases = []
    for md in sample:
        prompt = QUESTION_PROMPT.format(
            title=md["title"],
            dates=md.get("date_range") or md["first_begin"][:10],
            place=md.get("location_name") or md.get("address") or "non précisé",
            keywords=", ".join(md.get("keywords") or []) or "aucun",
            description=(md.get("description") or "")[:800],
        )
        content = writer.invoke(prompt).text
        question = GeneratedQuestion.model_validate_json(content).question.strip()
        cases.append(EvalCase(question, build_reference(md), "ciblée", md["uid"]))
    return cases


def open_cases() -> list[EvalCase]:
    return [EvalCase(q) for q in OPEN_QUESTIONS]


# --- Exécution -------------------------------------------------------------------------
def collect_answers(bot: CultureChatbot, cases: list[EvalCase]) -> list[dict]:
    """Interroge le chatbot et garde ce dont Ragas a besoin (question, réponse, contextes)."""
    rows = []
    for case in cases:
        started = time.perf_counter()
        response: ChatbotResponse = bot.ask(case.question)
        rows.append({
            "kind": case.kind,
            "user_input": case.question,
            "response": response.answer,
            "retrieved_contexts": response.contexts,
            "reference": case.reference,
            "expected_uid": case.uid,
            "expected_found": case.uid in {s.uid for s in response.sources} if case.uid else None,
            "intent": response.analysis.intent if response.analysis else None,
            "latency_s": round(time.perf_counter() - started, 2),
        })
    return rows


def ragas_scores(rows: list[dict], metric_names: list[str], judge_model: str = JUDGE_MODEL) -> pd.DataFrame:
    """Calcule les métriques Ragas (un seul appel à evaluate, en parallèle)."""
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithoutReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    available = {
        "faithfulness": Faithfulness,
        "answer_relevancy": ResponseRelevancy,
        "context_recall": LLMContextRecall,
        "llm_context_precision_without_reference": LLMContextPrecisionWithoutReference,
    }
    fields = ["user_input", "response", "retrieved_contexts"]
    if "context_recall" in metric_names:
        fields.append("reference")
    dataset = EvaluationDataset.from_list([{k: row[k] for k in fields} for row in rows])
    result = evaluate(
        dataset,
        metrics=[available[name]() for name in metric_names],
        llm=create_judge(judge_model),
        embeddings=MistralEmbeddings(),
        run_config=RunConfig(max_workers=4, timeout=180, max_retries=5),
        show_progress=False,
        raise_exceptions=False,  # une métrique en échec -> NaN, sans tout arrêter
    )
    return result.to_pandas()[metric_names]


def evaluate_chatbot(
    bot: CultureChatbot | None = None,
    targeted: int = 8,
    include_open: bool = True,
    seed: int = 7,
    judge_model: str = JUDGE_MODEL,
    output_dir: Path | None = EVAL_DIR,
) -> tuple[pd.DataFrame, dict]:
    """Évalue le chatbot. Renvoie (détail par question, résumé des moyennes)."""
    bot = bot or CultureChatbot()
    groups = []
    if targeted:
        groups.append((generate_targeted_cases(bot.store, targeted, seed), METRICS_WITH_REFERENCE))
    if include_open:
        groups.append((open_cases(), METRICS_WITHOUT_REFERENCE))

    frames = []
    for cases, metric_names in groups:
        rows = collect_answers(bot, cases)
        # Sans événement retrouvé (hors sujet, aucun résultat), Ragas n'a rien à juger.
        scored = [r for r in rows if r["retrieved_contexts"]]
        frame = pd.DataFrame(rows)
        if scored:
            scores = ragas_scores(scored, metric_names, judge_model)
            scores.index = [i for i, r in enumerate(rows) if r["retrieved_contexts"]]
            frame = frame.join(scores)
        frames.append(frame)

    details = pd.concat(frames, ignore_index=True)
    summary = summarize(details, judge_model)
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        details.to_csv(output_dir / "ragas_details.csv", index=False, encoding="utf-8")
        (output_dir / "ragas_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return details, summary


def summarize(details: pd.DataFrame, judge_model: str = JUDGE_MODEL) -> dict:
    metrics = [m for m in METRICS_WITH_REFERENCE if m in details]
    summary: dict[str, Any] = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modele_evaluateur": judge_model,
        "questions": len(details),
        "questions_sans_contexte": int((details["retrieved_contexts"].str.len() == 0).sum()),
        "latence_moyenne_s": round(float(details["latency_s"].mean()), 2),
        "moyennes": {m: round(float(details[m].mean()), 3) for m in metrics},
        "par_type": {
            kind: {m: round(float(group[m].mean()), 3) for m in metrics if group[m].notna().any()}
            for kind, group in details.groupby("kind")
        },
    }
    targeted = details[details["kind"] == "ciblée"]
    if len(targeted):
        summary["evenement_attendu_retrouve"] = round(float(targeted["expected_found"].mean()), 3)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation Ragas du chatbot")
    parser.add_argument("--targeted", type=int, default=8, help="Nombre de questions ciblées")
    parser.add_argument("--no-open", action="store_true", help="Sans les questions ouvertes")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--judge", default=JUDGE_MODEL, help="Modèle Mistral évaluateur")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    details, summary = evaluate_chatbot(
        targeted=args.targeted, include_open=not args.no_open, seed=args.seed,
        judge_model=args.judge,
    )
    columns = ["kind", "user_input", *[m for m in METRICS_WITH_REFERENCE if m in details]]
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(details[columns].round(2).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nRésultats enregistrés dans {EVAL_DIR}")


if __name__ == "__main__":
    main()
