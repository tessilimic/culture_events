"""API REST du chatbot (FastAPI).

Lancement :
    uv run uvicorn chatbot_rag_culture.api:app --port 8000

Endpoints :
    GET  /                 interface web minimale (question, réponse, sources, administration)
    GET  /health           état du service et de la base vectorielle
    POST /ask              question -> réponse augmentée + sources
    POST /rebuild          reconstruit la base vectorielle (protégé par clé d'administration)
    GET  /rebuild/status   avancement de la dernière reconstruction
    GET  /docs             documentation interactive (OpenAPI)

Performances : le chatbot (index Faiss en mémoire, clients Mistral, chaîne LangChain)
est construit une seule fois au démarrage et réutilisé par toutes les requêtes. Les
réponses identiques sont mises en cache quelques minutes. Après une reconstruction,
le nouvel index remplace l'ancien à chaud, sans redémarrer le serveur.

Sécurité : /rebuild exige l'en-tête ``X-API-Key`` égal à la variable d'environnement
``ADMIN_API_KEY`` (comparaison à temps constant). Sans cette variable, l'endpoint est
désactivé. /ask est limité en nombre d'appels par adresse IP (crédits Mistral).
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .chatbot import ChatbotResponse, CultureChatbot

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000
MAX_HISTORY = 20
CACHE_TTL_S = 600  # 10 minutes : les réponses dépendent de la date du jour
CACHE_SIZE = 256
DEFAULT_RATE_LIMIT = 30  # questions par minute et par adresse IP


# --- Schémas d'entrée / sortie ------------------------------------------------------

class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    centres_interet: list[Annotated[str, StringConstraints(max_length=50)]] | None = Field(
        default=None, max_length=10
    )
    quartier: Annotated[str, StringConstraints(max_length=50)] | None = None
    avec_enfants: bool = False
    ages_des_enfants: list[Annotated[int, Field(ge=0, le=17)]] | None = Field(
        default=None, max_length=10
    )
    budget: Annotated[str, StringConstraints(max_length=50)] | None = None


class AskRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{
            "question": "Quels concerts de jazz ce week-end ?",
            "profile": {"quartier": "11e", "budget": "moins de 20 €",
                        "avec_enfants": True, "ages_des_enfants": [6, 9]},
        }]},
    )

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
    ]
    history: list[Message] = Field(default_factory=list, max_length=MAX_HISTORY)
    profile: Profile | None = None


class SourceOut(BaseModel):
    title: str
    dates: str
    location: str
    url: str | None
    score: float
    uid: str


class AskResponse(BaseModel):
    answer: str
    intent: str | None
    language: str | None
    date_from: datetime | None
    date_to: datetime | None
    sources: list[SourceOut]
    cached: bool
    duration_ms: int


class RebuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_data: bool = Field(
        default=False,
        description="True : recollecte Open Agenda + vectorisation des nouveaux textes + index. "
        "False : reconstruit seulement l'index à partir des fichiers déjà traités.",
    )


class RebuildStatus(BaseModel):
    state: Literal["idle", "running", "succeeded", "failed"] = "idle"
    refresh_data: bool | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    report: dict[str, Any] | None = None
    error: str | None = None


# --- Outils : cache et limitation de débit -----------------------------------------
class TTLCache:
    """Petit cache LRU avec expiration, partagé entre les threads du serveur."""

    def __init__(self, ttl: float = CACHE_TTL_S, size: int = CACHE_SIZE):
        self.ttl, self.size = ttl, size
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            if time.monotonic() - item[0] > self.ttl:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return item[1]

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class RateLimiter:
    """Fenêtre glissante d'une minute par client (0 = pas de limite)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            calls = self._calls[client]
            while calls and now - calls[0] > 60:
                calls.popleft()
            if len(calls) >= self.per_minute:
                return False
            calls.append(now)
            return True


# --- Reconstruction de la base -------------------------------------------------------
def default_rebuild(refresh_data: bool) -> tuple[Any, dict]:
    """Reconstruit l'index sur disque puis le recharge. Renvoie (store, rapport)."""
    from .vectorstore import build_from_processed, load_vectorstore

    if refresh_data:
        from .pipeline import run

        report = run()  # collecte + nettoyage + vecteurs (cache) + index vérifié
    else:
        report = build_from_processed()  # index seul, à partir des vecteurs existants
    return load_vectorstore(), report


@dataclass
class ServiceState:
    bot: CultureChatbot | None = None
    load_error: str | None = None
    rebuild: RebuildStatus = field(default_factory=RebuildStatus)
    rebuild_lock: threading.Lock = field(default_factory=threading.Lock)
    cache: TTLCache = field(default_factory=TTLCache)


# --- Application ---------------------------------------------------------------------
def create_app(
    bot_factory: Callable[[], CultureChatbot] = CultureChatbot,
    rebuild_fn: Callable[[bool], tuple[Any, dict]] = default_rebuild,
    admin_api_key: str | None = None,
    rate_limit: int | None = None,
) -> FastAPI:
    """Construit l'application (paramétrable pour les tests).

    admin_api_key / rate_limit : par défaut, variables d'environnement ADMIN_API_KEY
    et ASK_RATE_LIMIT (questions par minute et par IP, 0 pour désactiver).
    """
    admin_key = admin_api_key if admin_api_key is not None else os.getenv("ADMIN_API_KEY", "")
    if rate_limit is None:
        rate_limit = int(os.getenv("ASK_RATE_LIMIT") or DEFAULT_RATE_LIMIT)
    state = ServiceState()
    limiter = RateLimiter(rate_limit)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Chargement unique : index Faiss + clients Mistral + chaîne LangChain.
        try:
            started = time.perf_counter()
            state.bot = bot_factory()
            logger.info("Chatbot prêt en %.1f s", time.perf_counter() - started)
        except Exception as error:  # le service démarre quand même (mode dégradé)
            state.load_error = f"{type(error).__name__}: {error}"
            logger.exception("Chatbot indisponible : %s", error)
        yield

    app = FastAPI(
        title="Chatbot culture Paris",
        description="Recommandations d'événements culturels à Paris (RAG : Faiss + Mistral).",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = state

    # Erreurs de validation : message lisible en plus du détail standard de FastAPI.
    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        details = [
            {"champ": ".".join(str(p) for p in e["loc"][1:]) or "corps", "erreur": e["msg"]}
            for e in error.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": "Requête invalide.", "erreurs": details},
        )

    # -- Sécurité de /rebuild --
    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_admin(key: str | None = Depends(api_key_header)) -> None:
        if not admin_key:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "Reconstruction désactivée : définissez ADMIN_API_KEY côté serveur.",
            )
        if not key or not secrets.compare_digest(key.encode(), admin_key.encode()):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "Clé d'administration absente ou invalide.",
                headers={"WWW-Authenticate": "X-API-Key"},
            )

    # -- Endpoints --
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> str:
        return INDEX_HTML

    @app.get("/health")
    def health() -> dict:
        bot = state.bot
        return {
            "status": "ok" if bot else "degraded",
            "index_loaded": bot is not None,
            "vectors": int(bot.store.index.ntotal) if bot else 0,
            "error": None if bot else "Base vectorielle non chargée.",
            "rebuild": state.rebuild.state,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        # Fonction synchrone : FastAPI l'exécute dans un thread, le serveur reste réactif.
        started = time.perf_counter()
        client = request.client.host if request.client else "inconnu"
        if not limiter.allow(client):
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Trop de questions : réessayez dans une minute.",
                headers={"Retry-After": "60"},
            )
        bot = state.bot
        if bot is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Base vectorielle non chargée : lancez le pipeline ou POST /rebuild.",
            )

        day = datetime.now(timezone.utc).date().isoformat()
        key = json.dumps(
            [body.question.lower(), body.model_dump(exclude={"question"}), day],
            ensure_ascii=False, sort_keys=True,
        )
        cached = state.cache.get(key)
        if cached is not None:
            return cached.model_copy(update={
                "cached": True, "duration_ms": int((time.perf_counter() - started) * 1000),
            })

        history: list[BaseMessage] = [
            HumanMessage(m.content) if m.role == "user" else AIMessage(m.content)
            for m in body.history
        ]
        profile = body.profile.model_dump() if body.profile else None
        try:
            response = bot.ask(body.question, history=history, profile=profile)
        except Exception as error:
            # Détail technique dans les logs, message générique pour le client.
            logger.exception("Échec de la génération : %s", error)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "Le service de génération (Mistral) est momentanément indisponible. "
                "Réessayez dans quelques instants.",
            ) from error

        result = to_response(response, int((time.perf_counter() - started) * 1000))
        state.cache.set(key, result)
        return result

    def run_rebuild(refresh_data: bool) -> None:
        """Tâche de fond : reconstruit, puis remplace l'index à chaud."""
        try:
            store, report = rebuild_fn(refresh_data)
            if state.bot is None:  # démarrage en mode dégradé : on crée le chatbot
                state.bot = bot_factory()
            else:
                state.bot.store = store  # les requêtes en cours finissent sur l'ancien
            state.load_error = None
            state.cache.clear()
            state.rebuild.report = report
            state.rebuild.state = "succeeded"
            logger.info("Base vectorielle reconstruite : %s", report)
        except Exception as error:
            logger.exception("Échec de la reconstruction : %s", error)
            state.rebuild.error = f"{type(error).__name__}: {error}"
            state.rebuild.state = "failed"
        finally:
            state.rebuild.finished_at = datetime.now(timezone.utc)
            state.rebuild_lock.release()

    @app.post(
        "/rebuild",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=RebuildStatus,
        dependencies=[Depends(require_admin)],
    )
    def rebuild(background: BackgroundTasks, body: RebuildRequest | None = None) -> RebuildStatus:
        body = body or RebuildRequest()
        if not state.rebuild_lock.acquire(blocking=False):
            raise HTTPException(status.HTTP_409_CONFLICT, "Une reconstruction est déjà en cours.")
        state.rebuild = RebuildStatus(
            state="running", refresh_data=body.refresh_data,
            started_at=datetime.now(timezone.utc),
        )
        background.add_task(run_rebuild, body.refresh_data)
        return state.rebuild

    @app.get("/rebuild/status", response_model=RebuildStatus)
    def rebuild_status() -> RebuildStatus:
        return state.rebuild

    return app


def to_response(response: ChatbotResponse, duration_ms: int) -> AskResponse:
    analysis = response.analysis
    return AskResponse(
        answer=response.answer,
        intent=analysis.intent if analysis else None,
        language=analysis.language if analysis else None,
        date_from=response.date_from,
        date_to=response.date_to,
        sources=[SourceOut(**vars(s)) for s in response.sources],
        cached=False,
        duration_ms=duration_ms,
    )


# --- Interface web minimale ------------------------------------------------------------
# Les données reçues sont insérées avec textContent (jamais innerHTML) : pas d'injection.
INDEX_HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chatbot culture Paris</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 780px; margin: 2rem auto; padding: 0 1rem;
         color: #1f2328; line-height: 1.5; }
  h1 { font-size: 1.5rem; margin-bottom: .2rem; }
  .muted { color: #656d76; font-size: .9rem; }
  textarea, input { width: 100%; box-sizing: border-box; font: inherit; padding: .5rem;
                    border: 1px solid #d0d7de; border-radius: 6px; }
  button { font: inherit; padding: .5rem 1rem; margin-top: .5rem; border: 0; border-radius: 6px;
           background: #0969da; color: white; cursor: pointer; }
  button:disabled { background: #8c959f; cursor: wait; }
  .answer { white-space: pre-wrap; background: #f6f8fa; padding: 1rem; border-radius: 6px; }
  .error { color: #cf222e; }
  li { margin-bottom: .3rem; }
  details { margin-top: 2.5rem; border-top: 1px solid #d0d7de; padding-top: 1rem; }
  label { display: block; margin-top: .6rem; }
</style>
</head>
<body>
<h1>Sorties culturelles à Paris</h1>
<p class="muted">Posez une question : concerts, expositions, sorties en famille…</p>

<form id="ask-form">
  <textarea id="question" rows="3" maxlength="2000"
    placeholder="Ex. : Quelles expositions gratuites ce week-end ?"></textarea>
  <button id="ask-button" type="submit">Envoyer</button>
  <button id="reset-button" type="button">Nouvelle conversation</button>
</form>

<div id="result" hidden>
  <h2>Réponse</h2>
  <div id="answer" class="answer"></div>
  <p id="meta" class="muted"></p>
  <h3>Sources</h3>
  <ol id="sources"></ol>
</div>
<p id="ask-error" class="error"></p>

<details>
  <summary>Administration : mettre à jour la base vectorielle</summary>
  <label>Clé d'administration
    <input id="admin-key" type="password" autocomplete="off"></label>
  <label><input id="refresh" type="checkbox" style="width:auto">
    Recollecter les données Open Agenda (sinon : index seul)</label>
  <button id="rebuild-button" type="button">Reconstruire</button>
  <p id="rebuild-status" class="muted"></p>
</details>

<script>
const $ = (id) => document.getElementById(id);
let history = [];

function renderMarkdownBold(element, text) {
  // **texte** -> <strong>, sans jamais interpréter de HTML.
  element.replaceChildren();
  text.split(/(\\*\\*[^*]+\\*\\*)/).forEach((part) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      element.append(strong);
    } else {
      element.append(document.createTextNode(part));
    }
  });
}

async function errorMessage(response) {
  try {
    const body = await response.json();
    if (body.erreurs) return body.detail + " " + body.erreurs.map((e) => e.erreur).join(" ; ");
    return body.detail || response.statusText;
  } catch { return response.statusText; }
}

$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  $("ask-error").textContent = "";
  if (!question) { $("ask-error").textContent = "Saisissez une question."; return; }
  $("ask-button").disabled = true;
  $("ask-button").textContent = "Recherche…";
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: history.slice(-6) }),
    });
    if (!response.ok) throw new Error(await errorMessage(response));
    const data = await response.json();
    renderMarkdownBold($("answer"), data.answer);
    $("meta").textContent = `${(data.duration_ms / 1000).toFixed(1)} s`
      + (data.cached ? " (cache)" : "") + (data.intent ? ` · ${data.intent}` : "");
    $("sources").replaceChildren(...data.sources.map((s) => {
      const li = document.createElement("li");
      const link = document.createElement(s.url ? "a" : "span");
      link.textContent = s.title;
      if (s.url && /^https?:\\/\\//.test(s.url)) { link.href = s.url; link.target = "_blank"; link.rel = "noopener"; }
      li.append(link, document.createTextNode(` — ${s.dates} — ${s.location} (score ${s.score.toFixed(2)})`));
      return li;
    }));
    $("result").hidden = false;
    history.push({ role: "user", content: question }, { role: "assistant", content: data.answer });
    $("question").value = "";
  } catch (error) {
    $("ask-error").textContent = error.message;
  } finally {
    $("ask-button").disabled = false;
    $("ask-button").textContent = "Envoyer";
  }
});

$("reset-button").addEventListener("click", () => {
  history = [];
  $("result").hidden = true;
  $("question").value = "";
});

async function pollStatus() {
  const data = await (await fetch("/rebuild/status")).json();
  const labels = { idle: "aucune", running: "en cours…", succeeded: "terminée", failed: "échec" };
  let text = `Reconstruction : ${labels[data.state]}`;
  if (data.report && data.report.vecteurs_indexes) text += ` (${data.report.vecteurs_indexes} vecteurs)`;
  if (data.error) text += ` — ${data.error}`;
  $("rebuild-status").textContent = text;
  if (data.state === "running") setTimeout(pollStatus, 3000);
  else $("rebuild-button").disabled = false;
}

$("rebuild-button").addEventListener("click", async () => {
  $("rebuild-button").disabled = true;
  const response = await fetch("/rebuild", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-API-Key": $("admin-key").value },
    body: JSON.stringify({ refresh_data: $("refresh").checked }),
  });
  if (!response.ok) {
    $("rebuild-status").textContent = await errorMessage(response);
    $("rebuild-button").disabled = false;
    return;
  }
  pollStatus();
});
</script>
</body>
</html>
"""

app = create_app()
