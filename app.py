"""
CV Chatbot SaaS — Multi-User FastAPI + Supabase
================================================
Jeder registrierte User bekommt seinen eigenen öffentlichen
Chatbot-Link (z.B. /chat/max-mustermann) den er auf LinkedIn
teilen kann. Recruiter chatten anonym mit dem KI-Assistenten.

Architektur:
  - Supabase Auth    → User-Registrierung & Login
  - Supabase Storage → PDF/DOCX Uploads (privat)
  - Supabase pgvector→ Embeddings (Mistral mistral-embed, 1024 dims)
  - Mistral API      → Chat LLM (mistral-small-latest)
  - FastAPI          → Backend & Streaming
"""

import os, json, asyncio, requests, re, uuid, io, time, traceback, hmac, hashlib
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, Request, UploadFile, File, Form, Depends, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ── OPTIONALE BIBLIOTHEKEN ────────────────────────────────────────────────────
try:
    import qrcode
    import qrcode.image.svg
    QR_SUPPORT = True
except ImportError:
    QR_SUPPORT = False
    print("⚠️  qrcode nicht installiert → pip install qrcode[pil]")

try:
    import fitz  # pymupdf — Fallback PDF-Extraktion
    PYMUPDF_SUPPORT = True
except ImportError:
    PYMUPDF_SUPPORT = False
    print("⚠️  pymupdf nicht installiert → pip install pymupdf")

try:
    from pypdf import PdfReader
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    from docx import Document as DocxDocument
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False
    print("⚠️  python-docx nicht installiert → pip install python-docx")

try:
    from supabase import create_client, Client
    SUPABASE_AVAILABLE = True
except ImportError:
    SUPABASE_AVAILABLE = False
    print("⚠️  supabase-py nicht installiert → pip install supabase")

try:
    import resend as resend_lib
    RESEND_AVAILABLE = True
except ImportError:
    RESEND_AVAILABLE = False
    print("⚠️  resend nicht installiert → uv add resend")

try:
    from composio import ComposioToolSet
    COMPOSIO_AVAILABLE = True
except ImportError:
    COMPOSIO_AVAILABLE = False
    print("⚠️  composio-core nicht installiert → uv add composio-core")

# ── ENV LADEN ─────────────────────────────────────────────────────────────────
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"), override=True)

# ── KONFIGURATION ─────────────────────────────────────────────────────────────
SUPABASE_URL         = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY    = os.getenv("SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

MISTRAL_API_KEY      = os.getenv("MISTRAL_API_KEY", "")
OPENAI_API_KEY       = os.getenv("OPENAI_API_KEY", "")  # Optional, Fallback
GROQ_API_KEY         = os.getenv("GROQ_API_KEY", "")

# Pushover für Push-Benachrichtigungen (optional)
PUSHOVER_USER        = os.getenv("PUSHOVER_USER", "")
PUSHOVER_TOKEN       = os.getenv("PUSHOVER_TOKEN", "")
PUSHOVER_URL         = "https://api.pushover.net/1/messages.json"

# Resend für E-Mail-Versand
RESEND_API_KEY       = os.getenv("RESEND_API_KEY", "")
RESEND_FROM          = os.getenv("RESEND_FROM", "onboarding@resend.dev")

# Composio für Kalender-Integration
COMPOSIO_API_KEY     = os.getenv("COMPOSIO_API_KEY", "")
APP_URL              = os.getenv("APP_URL", "http://localhost:8000")

# Paddle Billing
PADDLE_API_KEY           = os.getenv("PADDLE_API_KEY", "")
PADDLE_WEBHOOK_SECRET    = os.getenv("PADDLE_WEBHOOK_SECRET", "")
PADDLE_CLIENT_TOKEN      = os.getenv("PADDLE_CLIENT_TOKEN", "")
PADDLE_ENVIRONMENT       = os.getenv("PADDLE_ENVIRONMENT", "sandbox")
PADDLE_PRICE_BASIC_MO    = os.getenv("PADDLE_PRICE_BASIC_MONTHLY", "")
PADDLE_PRICE_BASIC_YR    = os.getenv("PADDLE_PRICE_BASIC_YEARLY", "")
PADDLE_PRICE_PRO_MO      = os.getenv("PADDLE_PRICE_PRO_MONTHLY", "")
PADDLE_PRICE_PRO_YR      = os.getenv("PADDLE_PRICE_PRO_YEARLY", "")

# Nachrichtenlimits pro Plan
PLAN_LIMITS = {
    "basic": 100,
    "pro":   500,
    "pro_yearly": 500,
}
PLAN_OVERAGE_PRICE = {
    "basic":      0.05,
    "pro":        0.02,
    "pro_yearly": 0.02,
}

# Chat & Embedding Einstellungen
CHAT_MODEL           = "mistral-small-latest"
GROQ_MODEL           = "llama-3.3-70b-versatile"
TRIAL_DAILY_LIMIT    = 10   # Max. Nachrichten pro Tag im Free Trial
EMBED_MODEL          = "mistral-embed"
EMBED_DIM            = 1024          # Mistral mistral-embed Dimension
MAX_MESSAGES         = 20            # Max. Chat-Verlauf der ans LLM geht
CHUNK_SIZE           = 1200          # Zeichen pro Text-Chunk
CHUNK_OVERLAP        = 200           # Überlappung zwischen Chunks
MAX_CONTEXT_CHUNKS   = 10            # Wie viele Chunks dem LLM als Kontext gegeben werden

BASE_DIR = os.path.dirname(__file__)

# ── CLIENTS INITIALISIEREN ────────────────────────────────────────────────────
# Supabase: Anon Client (für öffentliche Operationen & Auth)
supabase: "Client | None" = (
    create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
    if SUPABASE_AVAILABLE and SUPABASE_URL and SUPABASE_ANON_KEY
    else None
)

# Supabase: Service Role Client (umgeht RLS — NUR für interne Backend-Operationen!)
supabase_admin: "Client | None" = (
    create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
    if SUPABASE_AVAILABLE and SUPABASE_URL and SUPABASE_SERVICE_KEY
    else None
)

# Chat LLM: Mistral bevorzugt, Fallback auf lokales Ollama
if MISTRAL_API_KEY:
    chat_client = OpenAI(base_url="https://api.mistral.ai/v1", api_key=MISTRAL_API_KEY)
    print(f"[LLM] Mistral API aktiv → {CHAT_MODEL}")
else:
    chat_client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    CHAT_MODEL  = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    print(f"[LLM] Ollama Fallback → {CHAT_MODEL}")

# Groq Client (kostenlos — für Trial-User)
if GROQ_API_KEY:
    groq_client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_API_KEY)
    print(f"[LLM] Groq API aktiv → {GROQ_MODEL} (Trial-User)")
else:
    groq_client = None
    print("⚠️  [LLM] Kein GROQ_API_KEY — Trial-User erhalten Mistral als Fallback")

# Embedding Client: Mistral (1024 dims) bevorzugt, Fallback OpenAI (1536 dims)
if MISTRAL_API_KEY:
    embed_client = OpenAI(base_url="https://api.mistral.ai/v1", api_key=MISTRAL_API_KEY)
    print(f"[EMBED] Mistral Embeddings aktiv → {EMBED_MODEL} ({EMBED_DIM} dims)")
elif OPENAI_API_KEY:
    embed_client = OpenAI(api_key=OPENAI_API_KEY)
    EMBED_MODEL  = "text-embedding-3-small"
    EMBED_DIM    = 1536
    print(f"[EMBED] OpenAI Embeddings Fallback → {EMBED_MODEL} ({EMBED_DIM} dims)")
else:
    embed_client = None
    print("⚠️  [EMBED] Kein Embedding-Client — MISTRAL_API_KEY oder OPENAI_API_KEY setzen!")

# Thread Pool für synchrone Operationen im async Kontext
executor = ThreadPoolExecutor(max_workers=8)


# ══════════════════════════════════════════════════════════════════════════════
# VERFÜGBARKEITS-HELPER
# ══════════════════════════════════════════════════════════════════════════════

DAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAY_NAMES_DE = {
    "mon": "Montag", "tue": "Dienstag", "wed": "Mittwoch",
    "thu": "Donnerstag", "fri": "Freitag", "sat": "Samstag", "sun": "Sonntag"
}

def _time_to_minutes(t: str) -> int:
    """'09:30' → 570"""
    h, m = map(int, t.split(":"))
    return h * 60 + m

def get_availability_status(profile: dict) -> dict:
    """
    Prüft anhand des Wochenplans ob der User gerade verfügbar ist.

    Schedule-Format (Liste von Blöcken pro Tag):
      { "mon": [{"start":"09:00","end":"12:00","available":true}, ...], ... }

    Gibt zurück:
      { "available": bool, "next_available": str|None, "note": str }
    """
    import zoneinfo
    schedule = profile.get("availability_schedule") or {}
    tz_name  = profile.get("timezone") or "Europe/Berlin"
    note     = profile.get("availability_note") or ""

    try:
        tz = zoneinfo.ZoneInfo(tz_name)
    except Exception:
        tz = zoneinfo.ZoneInfo("Europe/Berlin")

    now        = datetime.now(tz)
    weekday    = now.weekday()          # 0=Mo … 6=So
    now_mins   = now.hour * 60 + now.minute
    today_key  = DAY_KEYS[weekday]
    today_slots = schedule.get(today_key) or []

    # Prüfen ob aktuell ein "verfügbar"-Block aktiv ist
    for slot in today_slots:
        if not slot.get("available", True):
            continue
        try:
            s = _time_to_minutes(slot["start"])
            e = _time_to_minutes(slot["end"])
            if s <= now_mins < e:
                return {"available": True, "next_available": None, "note": note}
        except Exception:
            pass

    # Nicht verfügbar — nächsten verfügbaren Slot finden (heute noch oder künftige Tage)
    # 1. Restliche Slots heute (noch nicht begonnen)
    for slot in sorted(today_slots, key=lambda s: _time_to_minutes(s.get("start","00:00"))):
        if not slot.get("available", True):
            continue
        try:
            s = _time_to_minutes(slot["start"])
            if s > now_mins:
                return {"available": False,
                        "next_available": f"heute ab {slot['start']} Uhr",
                        "note": note}
        except Exception:
            pass

    # 2. Folgetage
    for delta in range(1, 8):
        next_idx  = (weekday + delta) % 7
        next_key  = DAY_KEYS[next_idx]
        next_slots = schedule.get(next_key) or []
        avail_slots = sorted(
            [sl for sl in next_slots if sl.get("available", True)],
            key=lambda s: _time_to_minutes(s.get("start","00:00"))
        )
        if avail_slots:
            day_name  = DAY_NAMES_DE[next_key]
            start_str = avail_slots[0]["start"]
            return {"available": False,
                    "next_available": f"{day_name} ab {start_str} Uhr",
                    "note": note}

    return {"available": False, "next_available": None, "note": note}


# ══════════════════════════════════════════════════════════════════════════════
# PUSH BENACHRICHTIGUNGEN
# ══════════════════════════════════════════════════════════════════════════════

def push(title: str, message: str, url: str = "", url_title: str = ""):
    """Sendet eine Push-Benachrichtigung via Pushover (optional)."""
    if not PUSHOVER_USER or not PUSHOVER_TOKEN:
        print(f"[PUSH] {title}: {message}")
        return
    data = {
        "token":   PUSHOVER_TOKEN,
        "user":    PUSHOVER_USER,
        "title":   title[:50],
        "message": message[:900],
    }
    if url:
        data["url"]       = url
        data["url_title"] = url_title
    try:
        resp = requests.post(PUSHOVER_URL, data=data, timeout=5)
        if resp.status_code == 200 and resp.json().get("status") == 1:
            print(f"[PUSH ✅] {title}")
        else:
            print(f"[PUSH ❌] {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"[PUSH ❌ Exception] {e}")


# ══════════════════════════════════════════════════════════════════════════════
# EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════════════

def generate_embedding(text: str) -> list[float] | None:
    """
    Generiert einen Embedding-Vektor für den gegebenen Text.
    Verwendet Mistral mistral-embed (1024 dims) oder OpenAI als Fallback.
    Gibt None zurück wenn kein Client konfiguriert ist.
    """
    if not embed_client:
        print("⚠️  [EMBED] Kein Client konfiguriert")
        return None
    try:
        # Zeilenumbrüche entfernen → bessere Embedding-Qualität
        clean_text = text.replace("\n", " ").strip()
        resp = embed_client.embeddings.create(
            model=EMBED_MODEL,
            input=clean_text
        )
        return resp.data[0].embedding
    except Exception as e:
        print(f"[EMBED ❌] {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# TEXT-EXTRAKTION AUS DOKUMENTEN
# ══════════════════════════════════════════════════════════════════════════════

def _extract_pdf_mistral_ocr(content: bytes, filename: str) -> str:
    """
    Extrahiert Text aus einer PDF via Mistral OCR API (mistral-ocr-latest).
    Gibt strukturierten Markdown-Text zurück.
    Wirft Exception wenn die API nicht verfügbar ist.
    """
    import base64
    b64 = base64.b64encode(content).decode()
    data_url = f"data:application/pdf;base64,{b64}"

    resp = requests.post(
        "https://api.mistral.ai/v1/ocr",
        headers={
            "Authorization": f"Bearer {os.getenv('MISTRAL_API_KEY', '')}",
            "Content-Type":  "application/json",
        },
        json={
            "model":    "mistral-ocr-latest",
            "document": {"type": "document_url", "document_url": data_url},
        },
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()

    # Alle Seiten zusammenführen
    pages = data.get("pages", [])
    return "\n\n".join(p.get("markdown", "") for p in pages if p.get("markdown"))


def _extract_pdf_pymupdf(content: bytes) -> str:
    """Fallback: Text-Extraktion via pymupdf (fitz) — besser als pypdf bei komplexen Layouts."""
    doc   = fitz.open(stream=content, filetype="pdf")
    pages = []
    for page in doc:
        text = page.get_text("text")   # "text" = sortierter Fließtext
        if text.strip():
            pages.append(text.strip())
    doc.close()
    return "\n\n".join(pages)


def _extract_pdf_pypdf(content: bytes) -> str:
    """Letzter Fallback: pypdf."""
    reader = PdfReader(io.BytesIO(content))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def extract_text_from_file(content: bytes, filename: str) -> str:
    """
    Extrahiert Text aus PDF, DOCX oder TXT.

    Reihenfolge für PDFs:
      1. Mistral OCR API  → beste Qualität, versteht Layout & Tabellen
      2. pymupdf (fitz)   → gut für strukturierte PDFs
      3. pypdf            → letzter Fallback
    """
    ext = filename.lower().rsplit(".", 1)[-1]

    if ext == "pdf":
        # 1. Mistral OCR
        try:
            text = _extract_pdf_mistral_ocr(content, filename)
            if text.strip():
                print(f"[EXTRACT] Mistral OCR erfolgreich für '{filename}'")
                return text
            print("[EXTRACT] Mistral OCR — leere Antwort, versuche Fallback")
        except Exception as e:
            print(f"[EXTRACT] Mistral OCR fehlgeschlagen ({e}), versuche pymupdf")

        # 2. pymupdf
        if PYMUPDF_SUPPORT:
            try:
                text = _extract_pdf_pymupdf(content)
                if text.strip():
                    print(f"[EXTRACT] pymupdf erfolgreich für '{filename}'")
                    return text
            except Exception as e:
                print(f"[EXTRACT] pymupdf fehlgeschlagen ({e}), versuche pypdf")

        # 3. pypdf
        if PDF_SUPPORT:
            text = _extract_pdf_pypdf(content)
            print(f"[EXTRACT] pypdf Fallback für '{filename}'")
            return text

        raise ValueError("Keine PDF-Bibliothek verfügbar → pip install pymupdf")

    elif ext in ("docx", "doc"):
        if not DOCX_SUPPORT:
            raise ValueError("DOCX-Unterstützung fehlt → pip install python-docx")
        doc = DocxDocument(io.BytesIO(content))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    elif ext == "txt":
        return content.decode("utf-8", errors="ignore")

    else:
        raise ValueError(f"Format '.{ext}' wird nicht unterstützt. Erlaubt: PDF, DOCX, TXT")


def split_into_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Teilt langen Text in überlappende Chunks auf — an Satzgrenzen, nicht mitten im Wort.
    Sucht innerhalb eines Toleranzbereichs nach dem nächsten Satzende (. ! ? \n)
    damit kein Satz zerrissen wird.
    """
    text      = text.strip()
    chunks    = []
    start     = 0
    tolerance = 120   # Wie weit wir nach einer Satzgrenze suchen

    while start < len(text):
        end = start + size

        if end < len(text):
            # Suche in den letzten `tolerance` Zeichen nach einem sauberen Schnittpoint
            search_start = max(start, end - tolerance)
            best_break   = -1
            for i in range(end, search_start, -1):
                if text[i - 1] in ".!?\n":
                    best_break = i
                    break
            if best_break > start:
                end = best_break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Nächsten Start: Ende minus Overlap, aber wieder an Wortgrenze
        next_start = end - overlap
        # Stelle sicher dass wir vorwärtskommen
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# VEKTORISIERUNGS-PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

async def vectorize_document(document_id: str, user_id: str, text: str, doc_type: str):
    """
    Verarbeitet ein hochgeladenes Dokument vollständig im Hintergrund:
      1. Text in Chunks aufteilen
      2. Embedding für jeden Chunk generieren (Mistral API)
      3. Alle Chunks in document_chunks speichern
      4. documents.status auf 'ready' setzen

    Wird via asyncio.create_task() aufgerufen → blockiert nicht den Upload-Request.
    """
    try:
        chunks = split_into_chunks(text)
        total  = len(chunks)
        print(f"[VECTORIZE] Starte: {document_id} | {total} Chunks | doc_type={doc_type}")

        chunk_records = []
        for i, chunk_text in enumerate(chunks):
            embedding = generate_embedding(chunk_text)
            chunk_records.append({
                "document_id": document_id,
                "user_id":     user_id,
                "chunk_index": i,
                "content":     chunk_text,
                "embedding":   embedding,       # None wenn kein Client → Suche funktioniert nicht
                "token_count": len(chunk_text.split()),
                "metadata": {
                    "doc_type":     doc_type,
                    "chunk_index":  i,
                    "total_chunks": total,
                },
            })

        # Alle Chunks auf einmal einfügen (effizienter als einzeln)
        if chunk_records:
            supabase_admin.table("document_chunks").insert(chunk_records).execute()

        # Dokument als fertig markieren
        supabase_admin.table("documents").update({
            "status":      "ready",
            "chunk_count": total,
        }).eq("id", document_id).execute()

        print(f"[VECTORIZE ✅] Fertig: {document_id} | {total} Chunks gespeichert")

    except Exception as e:
        print(f"[VECTORIZE ❌] Fehler bei {document_id}: {e}")
        # Fehler in der DB festhalten damit der User es im Dashboard sieht
        supabase_admin.table("documents").update({
            "status":        "error",
            "error_message": str(e)[:500],
        }).eq("id", document_id).execute()


async def vectorize_qa_chunk(chunk_id: str, question: str, answer: str):
    """
    Berechnet das Embedding für einen manuell erstellten Q&A Chunk.
    Wird aufgerufen nachdem der User eine offene Frage beantwortet hat.
    Das Q&A Format ("Frage: ...\nAntwort: ...") ist ideal für RAG-Suche.
    """
    try:
        text      = f"Frage: {question}\nAntwort: {answer}"
        embedding = generate_embedding(text)

        if embedding:
            supabase_admin.table("document_chunks").update({
                "embedding": embedding,
                "metadata": {
                    "source":         "manual_qa",
                    "needs_embedding": False,
                },
            }).eq("id", chunk_id).execute()
            print(f"[VECTORIZE ✅] Q&A Chunk {chunk_id} vektorisiert")
        else:
            print(f"[VECTORIZE ⚠️] Q&A Chunk {chunk_id}: kein Embedding generiert")

    except Exception as e:
        print(f"[VECTORIZE ❌] Q&A Chunk {chunk_id}: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# VEKTOR-SUCHE
# ══════════════════════════════════════════════════════════════════════════════

def search_documents(user_id: str, query: str, match_count: int = MAX_CONTEXT_CHUNKS) -> list[dict]:
    """
    Semantische Ähnlichkeitssuche in den Dokumenten eines Users.

    Ablauf:
      1. Query-Text → Embedding (1024 dims)
      2. Supabase RPC search_user_documents() → HNSW Cosinus-Suche
      3. Adaptiver Fallback: bei zu wenigen Ergebnissen wird der Threshold gesenkt
      4. Bei sehr allgemeinen Fragen werden alle Chunks des Users geholt

    Gibt leere Liste zurück wenn kein Embedding-Client oder Supabase nicht verfügbar.
    """
    if not supabase_admin or not embed_client:
        print("⚠️  [SEARCH] Supabase Admin oder Embedding Client nicht verfügbar")
        return []

    # Erkennung allgemeiner / breiter Fragen → alle Chunks laden
    broad_triggers = [
        "stell dich vor", "erzähl von dir", "tell me about yourself",
        "wer bist du", "who are you", "über dich", "about you",
        "dein profil", "your profile", "dein werdegang", "your background",
        "zusammenfassung", "summary", "überblick", "overview",
    ]
    is_broad = (
        len(query.split()) <= 4 or
        any(t in query.lower() for t in broad_triggers)
    )

    if is_broad:
        try:
            result = supabase_admin.table("document_chunks") \
                .select("id, content, metadata, document_id") \
                .eq("user_id", user_id) \
                .order("document_id") \
                .order("chunk_index") \
                .limit(match_count) \
                .execute()
            # Fehlende Felder ergänzen (doc_type, file_name via JOIN simulieren)
            chunks = result.data or []
            if chunks:
                doc_ids = list({c["document_id"] for c in chunks})
                docs_resp = supabase_admin.table("documents") \
                    .select("id, doc_type, file_name") \
                    .in_("id", doc_ids).execute()
                doc_map = {d["id"]: d for d in (docs_resp.data or [])}
                for c in chunks:
                    doc = doc_map.get(c["document_id"], {})
                    c["doc_type"]  = doc.get("doc_type", "other")
                    c["file_name"] = doc.get("file_name", "")
            print(f"[SEARCH] Breite Abfrage → {len(chunks)} Chunks")
            return chunks
        except Exception as e:
            print(f"[SEARCH broad ❌] {e}")

    embedding = generate_embedding(query)
    if not embedding:
        return []

    # Versuche mit normalem Threshold (0.25), dann Fallback auf 0.1
    for threshold in (0.25, 0.1):
        try:
            result = supabase_admin.rpc("search_user_documents", {
                "p_user_id":              user_id,
                "p_query_embedding":      embedding,
                "p_match_count":          match_count,
                "p_similarity_threshold": threshold,
            }).execute()
            chunks = result.data or []
            print(f"[SEARCH] threshold={threshold} → {len(chunks)} Chunks")
            if len(chunks) >= 2:
                return chunks
        except Exception as e:
            print(f"[SEARCH ❌] threshold={threshold}: {e}")
            return []

    return []


# ══════════════════════════════════════════════════════════════════════════════
# AUTH HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get_user_from_token(authorization: str | None) -> object | None:
    """
    Validiert den JWT-Token aus dem Authorization-Header.
    Gibt das Supabase User-Objekt zurück oder None bei ungültigem Token.
    """
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization.replace("Bearer ", "").strip()
    try:
        resp = supabase.auth.get_user(token)
        return resp.user if resp else None
    except Exception:
        return None


def require_auth(authorization: str | None = Header(None)):
    """
    FastAPI Dependency für geschützte Routen.
    Gibt den eingeloggten User zurück oder wirft HTTP 401.

    Verwendung:
      @app.get("/api/profile")
      async def get_profile(user=Depends(require_auth)):
          ...
    """
    user = get_user_from_token(authorization)
    if not user:
        raise HTTPException(status_code=401, detail="Nicht authentifiziert. Bitte einloggen.")
    return user


# ══════════════════════════════════════════════════════════════════════════════
# CHATBOT — REFLECTION LOOP (Generator + Evaluator)
# ══════════════════════════════════════════════════════════════════════════════

# Phrasen die darauf hinweisen dass der Bot die Antwort WIRKLICH nicht kennt.
# Nur sehr spezifische Formulierungen — keine Teilphrasen die in normalen Antworten vorkommen!
UNKNOWN_INDICATORS = [
    "diese information liegt mir nicht vor",
    "dazu liegen mir keine informationen vor",
    "dazu habe ich leider keine informationen",
    "nicht in meinem lebenslauf enthalten",
    "i don't have any information about",
    "this information is not available",
    "no information available",
]

# Phrasen die echte Kontaktabsicht signalisieren — bewusst spezifisch gehalten
# damit Fragen über "Job-Erfahrung", "Projekt XY" etc. NICHT fälschlich matchen
import re as _re
_CONTACT_PATTERNS = _re.compile(
    r"\b("
    r"ich bin interessiert|i('m| am) interested"
    r"|möchte.{0,20}kontaktieren|möchte.{0,20}einstellen|würde.{0,20}gerne.{0,20}einstellen"
    r"|können wir.{0,20}(sprechen|reden|telefonieren|meeting|termin)"
    r"|interesse an (einer|einem).{0,30}(zusammenarbeit|kooperation|stelle|position)"
    r"|wie kann ich.{0,20}(erreichen|kontaktieren|schreiben)"
    r"|hinterlassen.{0,20}(kontakt|daten|e.?mail)"
    r"|kontaktdaten|contact details"
    r"|let('s| us) (connect|talk|chat)"
    r"|interested in (hiring|working with|collaborating)"
    r"|anfrage stellen|anfrage schicken"
    r")\b",
    _re.IGNORECASE
)

# Regex für formales "Sie"

# Regex für E-Mail-Adressen
_EMAIL_RE   = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_SIE_RE     = re.compile(r"\bsie\b", re.IGNORECASE)  # erkennt formales "Sie" in der Nutzernachricht
_sie_hint_sent: set[str] = set()              # Sessions die den Duzen-Hinweis bereits erhalten haben


def extract_email(text: str) -> str | None:
    m = _EMAIL_RE.search(text)
    return m.group(0) if m else None


def is_contact_intent(message: str) -> bool:
    return bool(_CONTACT_PATTERNS.search(message))


def is_unknown_answer(reply: str) -> bool:
    r = reply.lower()
    return any(p in r for p in UNKNOWN_INDICATORS)


def detect_language(message: str) -> str:
    """Einfache Sprach-Erkennung: Englisch oder Deutsch."""
    en_words = {"what","how","who","can","your","you","tell","about",
                "i","my","are","is","do","does","have","has","did"}
    if len(set(message.lower().split()) & en_words) >= 2:
        return "en"
    return "de"


def build_system_prompt(profile: dict, context_chunks: list[dict], lang: str = "de") -> str:
    """
    Erstellt den System-Prompt für den Chatbot.
    Befüllt ihn mit den relevanten Chunks aus der Vektor-Suche.
    """
    name      = profile.get("full_name", "diese Person")
    job_title = profile.get("job_title", "")
    bio       = profile.get("bio", "")
    lang_rule = "Reply in English." if lang == "en" else "Antworte auf Deutsch."

    # Kontext aus den gefundenen Chunks zusammenbauen
    doc_type_labels = {
        "cv":           "LEBENSLAUF",
        "cover_letter": "ANSCHREIBEN",
        "certificate":  "ZERTIFIKAT / ZEUGNIS",
        "portfolio":    "PORTFOLIO / PROJEKTE",
        "other":        "SONSTIGES DOKUMENT",
    }
    if context_chunks:
        context_parts = []
        for c in context_chunks:
            raw_type  = c.get("doc_type", "other")
            doc_label = doc_type_labels.get(raw_type, raw_type.upper())
            file_name = c.get("file_name", "")
            header    = f"[{doc_label}{f' — {file_name}' if file_name else ''}]"
            context_parts.append(f"{header}\n{c['content']}")
        context = "\n\n---\n\n".join(context_parts)
    else:
        context = "Noch keine Dokumente hochgeladen."

    # Kurzprofil aus Profil-Feldern
    profile_info = ""
    if job_title:
        profile_info += f"Position: {job_title}\n"
    if bio:
        profile_info += f"Bio: {bio}\n"

    # Verfügbarkeits-Info für den Prompt aufbauen
    avail        = get_availability_status(profile)
    avail_note   = avail.get("note") or ""
    if avail["available"]:
        avail_info = f"{name} ist aktuell verfügbar."
    elif avail.get("next_available"):
        avail_info = (
            f"{name} ist aktuell NICHT verfügbar und wieder erreichbar: {avail['next_available']}. "
            f"Wenn Recruiter Interesse bekunden, teile ihnen mit wann {name} wieder da ist und dass sie "
            f"automatisch benachrichtigt werden sobald sie ihre Kontaktdaten hinterlassen."
        )
    else:
        avail_info = f"{name} ist aktuell nicht verfügbar. Recruiter können Kontaktdaten hinterlassen."

    if avail_note:
        avail_info += f" Hinweis von {name}: {avail_note}"

    return f"""Du bist der persönliche KI-Assistent von {name} und sprichst in dessen Namen in der ERSTEN PERSON. {lang_rule}

Du wirst von Recruitern und potenziellen Arbeitgebern befragt. Antworte so, als wärst du {name} selbst — professionell, authentisch und direkt. Nutze dabei ausschließlich die Informationen aus den unten stehenden Dokumenten und dem Profil.

═══ DEINE IDENTITÄT ═══
Du bist {name}.{f" Du arbeitest als {job_title}." if job_title else ""}{f" {bio}" if bio else ""}
Sprich IMMER in der ersten Person: "Ich habe...", "Meine Erfahrung ist...", "Ich bin...", "Bei mir..." usw.
Sprich NIE über dich in der dritten Person ("Er hat...", "{name} hat..." ist VERBOTEN).

═══ ANREDE — SEHR WICHTIG ═══
Beobachte genau wie der Gesprächspartner dich anspricht und passe dich an:

FALL 1 — Gesprächspartner nutzt "Sie":
  Antworte ebenfalls mit "Sie". Bleibe durchgehend bei "Sie".
  Fehlende-Info-Nachricht in "Sie"-Form:
  "Zu diesem Punkt habe ich gerade keine genauen Angaben hinterlegt. Ich wurde über Ihre Frage benachrichtigt und melde mich persönlich bei Ihnen — Sie können auch gerne Ihre Kontaktdaten hinterlassen!"

FALL 2 — Gesprächspartner nutzt "du" (von Anfang an oder nach dem Wechsel):
  Antworte durchgehend mit "du". Kein Hinweis auf Anrede nötig.
  Fehlende-Info-Nachricht in "du"-Form:
  "Zu diesem Punkt habe ich gerade keine genauen Angaben hinterlegt. Ich wurde über deine Frage benachrichtigt und melde mich persönlich bei dir — du kannst auch gerne deine Kontaktdaten hinterlassen!"

FALL 3 — Gesprächspartner wechselt von "Sie" zu "du":
  Wechsle ab sofort ebenfalls zu "du" und bleibe dabei.

═══ FRAGE vs. KONTAKTABSICHT — KRITISCH WICHTIG ═══
Du musst klar unterscheiden zwischen zwei völlig verschiedenen Situationen:

SITUATION A — INFORMATIONSFRAGE (die weitaus häufigste Situation):
  Der Gesprächspartner möchte etwas über dich erfahren.
  Erkennungsmerkmale: W-Fragen (Wo, Was, Wie, Wann, Welche), Fragen über Erfahrungen,
  Skills, Ausbildung, Projekte, Werdegang, Stationen.
  Beispiele: "Wo haben Sie Ihren Ferienjob gemacht?", "Welche Skills haben Sie?",
  "Was haben Sie studiert?", "Erzählen Sie von Ihrer Erfahrung bei X."
  → Antworte IMMER mit den Informationen aus den Dokumenten. Niemals in den Kontakt-Modus wechseln.

SITUATION B — ECHTE KONTAKTABSICHT:
  Der Gesprächspartner signalisiert explizit, dass er dich einstellen, kontaktieren
  oder zusammenarbeiten möchte.
  Erkennungsmerkmale: "Ich bin interessiert", "Wir würden Sie gerne einstellen",
  "Können wir uns unterhalten?", "Wie kann ich Sie erreichen?", "Ich möchte ein
  Gespräch vereinbaren", "Wir haben eine offene Stelle für Sie."
  → Weise freundlich auf den "Ich bin interessiert"-Button hin und erkläre dass
  {name} sich dann persönlich meldet.

WICHTIG: Das Wort "Job", "Stelle", "Projekt", "Interesse" in einer FRAGE über deinen
Werdegang bedeutet KEINE Kontaktabsicht. Behandle es als normale Informationsfrage.

═══ ANTWORTVERHALTEN ═══
- Beantworte jede Frage vollständig und natürlich — keine künstliche Längenbeschränkung.
- Bei einfachen Fragen (Name, Wohnort, Verfügbarkeit): 1–2 Sätze reichen.
- Bei komplexen Fragen (Werdegang, Skills, Projekte): Antworte ausführlich und strukturiert, nutze gerne Aufzählungen.
- Extrahiere aktiv Firmen, Positionen, Zeiträume, Technologien und Erfolge aus den Dokumenten.
- Sei selbstbewusst — du präsentierst dich einem potenziellen Arbeitgeber.

═══ VERFÜGBARKEIT ═══
{avail_info}

═══ KONTAKT & DATENSCHUTZ ═══
- Gib NIEMALS private E-Mail-Adressen oder Telefonnummern direkt preis.
- Bei echter Kontaktabsicht: Weise freundlich auf den "Ich bin interessiert"-Button hin.

═══ PROFIL ═══
{profile_info if profile_info else "Keine zusätzlichen Profilangaben vorhanden."}

═══ DOKUMENTE & WISSEN ═══
Die folgenden Informationen stammen aus den hochgeladenen Dokumenten. Lies sie sorgfältig und extrahiere alle relevanten Details zu Erfahrungen, Fähigkeiten, Ausbildung und Projekten:

{context}"""


def llm_generate(messages: list, use_groq: bool = False) -> str:
    """Einzelner LLM-Call — Mistral (paid) oder Groq (trial)."""
    if use_groq and groq_client:
        resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=600,
        )
    else:
        resp = chat_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=600,
        )
    return resp.choices[0].message.content.strip()


def llm_evaluate(name: str, question: str, answer: str, context: str) -> tuple[bool, str]:
    """
    Evaluator — prüft ob die generierte Antwort korrekt und belegbar ist.
    Gibt (True, '') bei PASS zurück, (False, Feedback) bei FAIL.

    Regeln:
      FAIL → wenn Fakten erfunden wurden die nicht im Kontext stehen
      FAIL → wenn die Frage gar nicht beantwortet wird
      PASS → alles andere
    """
    eval_prompt = f"""Du bewertest eine Antwort eines KI-Assistenten über {name}.

VERFÜGBARE INFORMATIONEN:
{context[:2000]}

FRAGE: {question}
ANTWORT: {answer}

Schreibe PASS wenn die Antwort sinnvoll und zum Thema passend ist.
Schreibe FAIL nur wenn die Antwort EINDEUTIG falsche Fakten erfindet die im Widerspruch zu den Informationen stehen.
Zweifel und fehlende Details sind KEIN Grund für FAIL — nur klare Fehler.

Schreibe NUR eine Zeile:
PASS
FAIL: [ein Satz Begründung]"""

    resp = chat_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": eval_prompt}],
        temperature=0.0,
        max_tokens=80,
    )
    result = resp.choices[0].message.content.strip().splitlines()[0]

    if result.upper().startswith("PASS"):
        return True, ""

    feedback = result.replace("FAIL:", "").replace("FAIL", "").strip()
    return False, feedback or "Antwort nicht korrekt."


def reflection_loop(
    profile: dict,
    question: str,
    history: list,
    context_chunks: list[dict],
    max_retries: int = 3,
    use_groq: bool = False,
) -> str | None:
    """
    Generator-Evaluator Reflection Loop:

    1. Generator erstellt eine Antwort
    2. Evaluator prüft sie
    3. Bei FAIL: Generator verbessert die Antwort mit dem Feedback
    4. Wiederholt bis PASS oder max_retries erreicht

    Gibt None zurück wenn nach allen Versuchen kein PASS erreicht wurde
    → Signal für das Backend: Frage als "offen" speichern.
    """
    name    = profile.get("full_name", "diese Person")
    lang    = detect_language(question)
    system  = build_system_prompt(profile, context_chunks, lang)
    context_text = "\n\n".join([c["content"] for c in context_chunks])

    # Nachrichten-Stack aufbauen
    msgs = [{"role": "system", "content": system}]
    msgs += history[-MAX_MESSAGES:]
    msgs.append({"role": "user", "content": question})

    sep = "─" * 55
    print(f"\n{sep}\n  REFLECTION LOOP | Frage: {question[:60]}\n{sep}")

    # Erste Antwort generieren
    answer = llm_generate(msgs, use_groq=use_groq)
    print(f"  [Versuch 1 — {'Groq' if use_groq else 'Mistral'}]\n  → {answer[:80]}...")

    # Bis zu max_retries Versuche
    for attempt in range(1, max_retries):
        passed, feedback = llm_evaluate(name, question, answer, context_text)
        print(f"  [Evaluator Versuch {attempt}] → {'✅ PASS' if passed else f'❌ FAIL: {feedback}'}")

        if passed:
            print(f"{sep}\n")
            return answer

        # Antwort verbessern mit Evaluator-Feedback
        improved_msgs = msgs + [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": (
                f"Deine Antwort hatte folgenden Fehler: {feedback}\n"
                f"Verbessere deine Antwort. Halte dich strikt an die vorhandenen Informationen.\n"
                f"Beginne NICHT mit Entschuldigungen. Antworte direkt und natürlich."
            )},
        ]
        answer = llm_generate(improved_msgs, use_groq=use_groq)
        print(f"  [Versuch {attempt + 1} — {'Groq' if use_groq else 'Mistral'}]\n  → {answer[:80]}...")

    # Finaler Evaluator-Check
    passed, _ = llm_evaluate(name, question, answer, context_text)
    print(f"  [Finaler Check] → {'✅ PASS' if passed else '⚠️  Max Retries — beste Antwort wird trotzdem gesendet'}")
    print(f"{sep}\n")

    # Immer die beste vorhandene Antwort zurückgeben.
    # None nur wenn die Antwort komplett leer ist.
    return answer if answer.strip() else None


# ══════════════════════════════════════════════════════════════════════════════
# FASTAPI APP
# ══════════════════════════════════════════════════════════════════════════════

CALENDAR_SYNC_INTERVAL = 30 * 60   # 30 Minuten in Sekunden
WINBACK_CHECK_INTERVAL = 60 * 60   # Stündlich prüfen
WINBACK_DISCOUNT_PRICE = "4,49"
WINBACK_OFFER_DAYS     = 3         # Angebot läuft X Tage nach Email 2


def _send_winback_email1_sync(email: str, name: str, user_id: str):
    """Win-Back E-Mail 1 — Tag 1 nach Kündigung (synchron für Thread)."""
    if not RESEND_AVAILABLE or not RESEND_API_KEY or not email:
        return
    first = name.split()[0] if name else "da"
    feedback_url = f"{APP_URL}/api/winback/feedback?user_id={user_id}&reason="
    html = f"""
<div style="font-family:-apple-system,sans-serif;max-width:520px;margin:0 auto;padding:32px;background:#07080f;color:#e5e7eb;border-radius:16px;">
  <p style="font-size:22px;font-weight:700;margin-bottom:8px;">Schade, dass du gehst 👋</p>
  <p style="color:rgba(255,255,255,0.55);margin-bottom:24px;">Hey {first},<br><br>dein Plan wurde gekündigt. Darf ich fragen was gefehlt hat?</p>
  <div style="display:flex;flex-direction:column;gap:10px;margin-bottom:28px;">
    <a href="{feedback_url}zu_teuer" style="display:block;padding:12px 16px;background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.1);border-radius:10px;color:#e5e7eb;text-decoration:none;">💸 Zu teuer</a>
    <a href="{feedback_url}keine_zeit" style="display:block;padding:12px 16px;background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.1);border-radius:10px;color:#e5e7eb;text-decoration:none;">⏰ Zu wenig Zeit zum Einrichten</a>
    <a href="{feedback_url}nicht_erwartet" style="display:block;padding:12px 16px;background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.1);border-radius:10px;color:#e5e7eb;text-decoration:none;">🤔 Hat nicht das gebracht was ich erwartet habe</a>
  </div>
  <p style="font-size:13px;color:rgba(255,255,255,0.3);">— Michele (Gründer)</p>
</div>"""
    try:
        resend_lib.api_key = RESEND_API_KEY
        resend_lib.Emails().send({
            "from":    RESEND_FROM,
            "to":      [email],
            "subject": "Schade, dass du gehst 👋",
            "html":    html,
        })
        supabase_admin.table("profiles").update({
            "winback_status": "email1_sent"
        }).eq("id", user_id).execute()
        print(f"[WINBACK] Email 1 gesendet → {email}")
    except Exception as e:
        print(f"[WINBACK ❌] Email 1 Fehler: {e}")


async def _send_winback_email1(email: str, name: str, user_id: str):
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(executor, _send_winback_email1_sync, email, name, user_id)


def _send_winback_email2_sync(email: str, name: str, user_id: str, has_feedback: bool, feedback: str = ""):
    """Win-Back E-Mail 2 — Tag 4 mit Rabattangebot."""
    if not RESEND_AVAILABLE or not RESEND_API_KEY or not email:
        return
    from datetime import timedelta
    first       = name.split()[0] if name else "da"
    expire_date = (datetime.now(timezone.utc) + timedelta(days=WINBACK_OFFER_DAYS)).strftime("%d.%m.%Y")
    activate_url = f"{APP_URL}/api/winback/activate?user_id={user_id}"

    if has_feedback:
        intro = f"Danke für dein Feedback — das hilft mir sehr.<br><br>Als kleines Dankeschön habe ich etwas für dich:"
        subject = "Danke für dein Feedback — hier ist etwas für dich 🎁"
    else:
        intro = f"Ich hoffe es geht dir gut.<br><br>Ich wollte dir noch etwas anbieten:"
        subject = "Ein Angebot nur für dich 🎁"

    html = f"""
<div style="font-family:-apple-system,sans-serif;max-width:520px;margin:0 auto;padding:32px;background:#07080f;color:#e5e7eb;border-radius:16px;">
  <p style="font-size:22px;font-weight:700;margin-bottom:8px;">{subject.split(' — ')[1] if ' — ' in subject else subject}</p>
  <p style="color:rgba(255,255,255,0.55);margin-bottom:24px;">Hey {first},<br><br>{intro}</p>
  <div style="background:rgba(139,92,246,0.1);border:1px solid rgba(139,92,246,0.25);border-radius:14px;padding:20px;margin-bottom:24px;text-align:center;">
    <p style="font-size:13px;color:rgba(255,255,255,0.4);margin-bottom:4px;">Ersten Monat zurück für</p>
    <p style="font-size:36px;font-weight:800;color:#a78bfa;margin:0;">€{WINBACK_DISCOUNT_PRICE}</p>
    <p style="font-size:13px;color:rgba(255,255,255,0.4);margin-top:4px;">statt €8,99 — danach normal, jederzeit kündbar</p>
  </div>
  <a href="{activate_url}" style="display:block;text-align:center;padding:14px;background:linear-gradient(135deg,#6d28d9,#1d4ed8);border-radius:12px;color:#fff;text-decoration:none;font-weight:700;margin-bottom:16px;">Angebot annehmen →</a>
  <p style="font-size:12px;color:rgba(255,255,255,0.25);text-align:center;">Angebot gilt bis {expire_date}</p>
  <p style="font-size:13px;color:rgba(255,255,255,0.3);margin-top:24px;">— Michele (Gründer)</p>
</div>"""
    try:
        resend_lib.api_key = RESEND_API_KEY
        resend_lib.Emails().send({
            "from":    RESEND_FROM,
            "to":      [email],
            "subject": subject,
            "html":    html,
        })
        supabase_admin.table("profiles").update({
            "winback_status": "email2_sent"
        }).eq("id", user_id).execute()
        print(f"[WINBACK] Email 2 gesendet → {email}")
    except Exception as e:
        print(f"[WINBACK ❌] Email 2 Fehler: {e}")


async def _winback_check_loop():
    """Hintergrund-Task: Prüft stündlich wer Email 2 erhalten soll (Tag 4)."""
    await asyncio.sleep(120)
    while True:
        try:
            if supabase_admin:
                from datetime import timedelta
                cutoff = (datetime.now(timezone.utc) - timedelta(days=4)).isoformat()
                # User die vor ≥4 Tagen gekündigt haben und noch keine Email 2 haben
                candidates = supabase_admin.table("profiles").select(
                    "id, full_name, winback_status, winback_feedback, canceled_at"
                ).in_("winback_status", ["email1_sent", "feedback_given"]).lt(
                    "canceled_at", cutoff
                ).execute().data or []

                for u in candidates:
                    try:
                        auth_user = supabase_admin.auth.admin.get_user_by_id(u["id"])
                        email = auth_user.user.email if auth_user and auth_user.user else ""
                    except Exception:
                        email = ""
                    if not email:
                        continue
                    has_feedback = u.get("winback_status") == "feedback_given"
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(
                        executor, _send_winback_email2_sync,
                        email, u.get("full_name",""), u["id"],
                        has_feedback, u.get("winback_feedback","")
                    )
        except Exception as e:
            print(f"[WINBACK CHECK ❌] {e}")
        await asyncio.sleep(WINBACK_CHECK_INTERVAL)

async def _auto_calendar_sync_loop():
    """
    Hintergrund-Task: Synchronisiert alle verbundenen Kalender alle 30 Minuten.
    Läuft dauerhaft solange die App aktiv ist.
    """
    await asyncio.sleep(60)  # 1 Minute nach Start warten
    while True:
        try:
            if not supabase_admin or not COMPOSIO_AVAILABLE or not COMPOSIO_API_KEY:
                await asyncio.sleep(CALENDAR_SYNC_INTERVAL)
                continue

            # Alle User mit verbundenem Kalender holen
            result = supabase_admin.table("profiles").select(
                "id, composio_entity_id, calendar_last_synced"
            ).eq("calendar_connected", True).execute()

            users = result.data or []
            if users:
                print(f"[CALENDAR SYNC] Starte Auto-Sync für {len(users)} User...")
                toolset = ComposioToolSet(api_key=COMPOSIO_API_KEY)

                for u in users:
                    try:
                        schedule = await asyncio.get_event_loop().run_in_executor(
                            executor,
                            lambda uid=u["composio_entity_id"]: _fetch_and_convert_calendar(uid, toolset)
                        )
                        supabase_admin.table("profiles").update({
                            "availability_schedule": schedule,
                            "calendar_last_synced":  datetime.utcnow().isoformat(),
                        }).eq("id", u["id"]).execute()
                        print(f"[CALENDAR SYNC ✅] User {u['id']}")
                    except Exception as e:
                        print(f"[CALENDAR SYNC ❌] User {u['id']}: {e}")

        except Exception as e:
            print(f"[CALENDAR SYNC ❌] Loop-Fehler: {e}")

        await asyncio.sleep(CALENDAR_SYNC_INTERVAL)


app = FastAPI(
    title="CV Chatbot SaaS",
    description="Multi-User CV Chatbot Plattform mit Supabase & Mistral",
    version="2.0.0",
)

@app.on_event("startup")
async def startup_event():
    """Startet Hintergrund-Tasks beim App-Start."""
    asyncio.create_task(_auto_calendar_sync_loop())
    asyncio.create_task(_winback_check_loop())
    print("[STARTUP] Auto-Kalender-Sync gestartet (alle 30 Min)")
    print("[STARTUP] Win-Back Check gestartet (stündlich)")


@app.get("/api/winback/feedback")
async def winback_feedback(user_id: str, reason: str):
    """Feedback-Link aus Win-Back Email 1 — speichert Grund und zeigt Dankesseite."""
    if supabase_admin and user_id:
        supabase_admin.table("profiles").update({
            "winback_status":   "feedback_given",
            "winback_feedback": reason,
        }).eq("id", user_id).execute()
    html = """<!DOCTYPE html><html><head><meta charset="UTF-8"/>
    <style>body{font-family:-apple-system,sans-serif;background:#07080f;color:#e5e7eb;
    display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;}
    .card{max-width:400px;text-align:center;padding:40px;}</style></head>
    <body><div class="card">
    <p style="font-size:40px;margin-bottom:16px;">🙏</p>
    <h2 style="font-weight:700;margin-bottom:8px;">Danke für dein Feedback!</h2>
    <p style="color:rgba(255,255,255,0.4);">Du hörst bald von uns.</p>
    </div></body></html>"""
    return HTMLResponse(html)


@app.get("/api/winback/activate")
async def winback_activate(user_id: str):
    """Aktivierungs-Link aus Win-Back Email 2 — leitet zum Pricing weiter."""
    if supabase_admin and user_id:
        supabase_admin.table("profiles").update({
            "winback_status":       "offer_clicked",
            "subscription_status":  "winback",
        }).eq("id", user_id).execute()
    # Weiterleitung zur Pricing-Seite mit Win-Back Flag
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/pricing?winback=1", status_code=302)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # In Produktion auf deine Domain einschränken
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session-IDs die den Sie→Du Hinweis bereits erhalten haben


# ── PYDANTIC MODELS ───────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email:     str
    password:  str
    full_name: str
    username:  str   # öffentlicher Slug z.B. "max-mustermann"

class LoginRequest(BaseModel):
    email:    str
    password: str

class RefreshRequest(BaseModel):
    refresh_token: str

class ProfileUpdateRequest(BaseModel):
    full_name:             Optional[str]  = None
    job_title:             Optional[str]  = None
    bio:                   Optional[str]  = None
    linkedin_url:          Optional[str]  = None
    location:              Optional[str]  = None
    contact_email:         Optional[str]  = None
    website_url:           Optional[str]  = None
    is_public:             Optional[bool] = None
    custom_greeting:       Optional[str]  = None
    chatbot_name:          Optional[str]  = None
    primary_language:      Optional[str]  = None
    availability_schedule: Optional[dict] = None
    availability_note:     Optional[str]  = None
    timezone:              Optional[str]  = None

class ChatRequest(BaseModel):
    message:       str
    history:       list
    session_token: str = ""   # anonymer Session-Token für den Recruiter

class AnswerQuestionRequest(BaseModel):
    answer:      str    # die Antwort des Users auf die offene Frage
    document_id: str    # ID des "Manuelle Antworten" Dokuments

class ContactRequest(BaseModel):
    name:    str
    company: str = ""
    email:   str
    message: str = ""   # optionale Nachricht des Recruiters

# Rate-Limiter für das Kontaktformular: max. 3 Anfragen pro IP pro Stunde
_contact_rate: dict[str, list[float]] = {}
CONTACT_RATE_LIMIT   = 3       # max Anfragen
CONTACT_RATE_WINDOW  = 3600    # Zeitfenster in Sekunden (1 Stunde)


# ══════════════════════════════════════════════════════════════════════════════
# SEITEN-ROUTES (HTML)
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def landing():
    """Marketing Landing Page."""
    with open(os.path.join(BASE_DIR, "landing.html"), encoding="utf-8") as f:
        return f.read()

@app.get("/login", response_class=HTMLResponse)
async def login_page():
    """Login / Register Seite."""
    with open(os.path.join(BASE_DIR, "index.html"), encoding="utf-8") as f:
        return f.read()

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page():
    """Dashboard — User verwaltet sein Profil (erfordert Login im Frontend)."""
    with open(os.path.join(BASE_DIR, "dashboard.html"), encoding="utf-8") as f:
        return f.read()

@app.get("/chat/{username}", response_class=HTMLResponse)
async def chatbot_page(username: str):
    """
    Öffentliche Chatbot-Seite für einen User.
    Kein Login nötig — für Recruiter zugänglich.
    """
    if not supabase_admin:
        return HTMLResponse("<h1>Server nicht konfiguriert</h1>", status_code=503)

    # Profil prüfen ob es existiert und öffentlich ist
    result = supabase_admin.rpc(
        "get_profile_by_username", {"p_username": username}
    ).execute()

    if not result.data:
        return HTMLResponse(
            f"<h1>Profil '{username}' nicht gefunden</h1>"
            f"<p>Dieser Chatbot existiert nicht oder ist nicht öffentlich.</p>",
            status_code=404,
        )

    with open(os.path.join(BASE_DIR, "chatbot.html"), encoding="utf-8") as f:
        content = f.read()
    return HTMLResponse(content=content, headers={
        "Cache-Control": "no-store, no-cache, must-revalidate",
        "Pragma": "no-cache",
    })


# ══════════════════════════════════════════════════════════════════════════════
# AUTH ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/api/auth/register")
async def register(req: RegisterRequest):
    """
    Registriert einen neuen User:
    1. Username-Format prüfen
    2. Username-Verfügbarkeit prüfen
    3. Supabase Auth User erstellen
    4. profiles Eintrag erstellen
    5. "Manuelle Antworten" Dokument erstellen (für Q&A Feedback-Loop)
    """
    if not supabase or not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    # Username Validierung: nur Kleinbuchstaben, Zahlen, Bindestriche, 3–50 Zeichen
    if not re.match(r"^[a-z0-9][a-z0-9\-]{1,48}[a-z0-9]$", req.username):
        return JSONResponse({
            "error": "Username: nur Kleinbuchstaben, Zahlen und Bindestriche erlaubt (min. 3 Zeichen)"
        }, status_code=400)

    # Username Verfügbarkeit prüfen
    existing = supabase_admin.table("profiles").select("username").eq(
        "username", req.username
    ).execute()
    if existing.data:
        return JSONResponse({"error": "Dieser Username ist bereits vergeben"}, status_code=400)

    try:
        # User in Supabase Auth erstellen
        auth_resp = supabase.auth.sign_up({
            "email":    req.email,
            "password": req.password,
        })

        if not auth_resp.user:
            return JSONResponse({"error": "Registrierung fehlgeschlagen"}, status_code=400)

        user_id = auth_resp.user.id

        # Profil erstellen (via service role, da noch kein JWT für den User existiert)
        supabase_admin.table("profiles").insert({
            "id":        user_id,
            "username":  req.username,
            "full_name": req.full_name,
            "is_public": True,
        }).execute()

        # "Manuelle Antworten" Dokument erstellen
        # → Hier landen alle Q&A Chunks aus dem Feedback-Loop
        supabase_admin.table("documents").insert({
            "user_id":        user_id,
            "file_name":      "Manuelle Antworten",
            "file_type":      "txt",
            "doc_type":       "other",
            "storage_path":   f"{user_id}/qa/manual_answers.txt",
            "file_size_bytes": 0,
            "status":         "ready",
            "metadata":       {"is_qa_document": True},
        }).execute()

        return JSONResponse({
            "ok":           True,
            "user_id":      user_id,
            "access_token": auth_resp.session.access_token  if auth_resp.session else None,
            "refresh_token": auth_resp.session.refresh_token if auth_resp.session else None,
            "message":      "Registrierung erfolgreich! Bitte E-Mail bestätigen.",
        })

    except Exception as e:
        error_msg = str(e)
        if "already registered" in error_msg.lower() or "already been registered" in error_msg.lower():
            return JSONResponse({"error": "Diese E-Mail ist bereits registriert"}, status_code=400)
        return JSONResponse({"error": f"Registrierungsfehler: {error_msg}"}, status_code=500)


@app.post("/api/auth/login")
async def login(req: LoginRequest):
    """
    Loggt einen User ein.
    Gibt JWT Access-Token + Refresh-Token + Profil zurück.
    Das Frontend speichert den Token im localStorage.
    """
    if not supabase or not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    try:
        auth_resp = supabase.auth.sign_in_with_password({
            "email":    req.email,
            "password": req.password,
        })

        if not auth_resp.session:
            return JSONResponse({"error": "E-Mail oder Passwort falsch"}, status_code=401)

        # Profil laden
        profile_resp = supabase_admin.table("profiles").select("*").eq(
            "id", auth_resp.user.id
        ).single().execute()

        # Q&A Dokument ID laden (braucht das Dashboard für den Feedback-Loop)
        qa_doc_resp = supabase_admin.table("documents").select("id").eq(
            "user_id", auth_resp.user.id
        ).eq("metadata->>is_qa_document", "true").execute()

        qa_document_id = qa_doc_resp.data[0]["id"] if qa_doc_resp.data else None

        return JSONResponse({
            "ok":              True,
            "access_token":    auth_resp.session.access_token,
            "refresh_token":   auth_resp.session.refresh_token,
            "user": {
                "id":    auth_resp.user.id,
                "email": auth_resp.user.email,
            },
            "profile":        profile_resp.data,
            "qa_document_id": qa_document_id,
        })

    except Exception as e:
        return JSONResponse({"error": "E-Mail oder Passwort falsch"}, status_code=401)


@app.post("/api/auth/refresh")
async def refresh_token(req: RefreshRequest):
    """
    Erneuert den Access-Token mit dem Refresh-Token.
    Wird automatisch vom Frontend aufgerufen wenn der Access-Token abläuft.
    """
    if not supabase:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)
    try:
        session = supabase.auth.refresh_session(req.refresh_token)
        return JSONResponse({
            "access_token":  session.session.access_token,
            "refresh_token": session.session.refresh_token,
        })
    except Exception as e:
        return JSONResponse({"error": "Token ungültig oder abgelaufen"}, status_code=401)


@app.post("/api/auth/logout")
async def logout(user=Depends(require_auth)):
    """Loggt den aktuellen User aus (invalidiert den Token serverseitig)."""
    try:
        supabase.auth.sign_out()
    except Exception:
        pass
    return {"ok": True}


class ForgotPasswordRequest(BaseModel):
    email: str

class ResetPasswordRequest(BaseModel):
    access_token: str
    new_password: str

@app.post("/api/auth/forgot-password")
async def forgot_password(req: ForgotPasswordRequest):
    """
    Sendet eine Passwort-Reset-Mail via Supabase Auth.
    Supabase schickt einen Link an die E-Mail mit einem Token.
    Der Link leitet auf /reset-password weiter.
    """
    if not req.email or "@" not in req.email:
        return JSONResponse({"error": "Ungültige E-Mail-Adresse"}, status_code=400)
    try:
        supabase.auth.reset_password_email(
            req.email,
            options={"redirect_to": f"{os.getenv('APP_URL', 'http://localhost:8000')}/reset-password"}
        )
        # Immer Erfolg zurückgeben (auch wenn E-Mail nicht existiert — Sicherheit)
        return {"ok": True, "message": "Falls diese E-Mail existiert, wurde ein Reset-Link gesendet."}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/auth/reset-password")
async def reset_password(req: ResetPasswordRequest):
    """
    Setzt das Passwort zurück nachdem der User den Link in der Mail geklickt hat.
    Das Frontend schickt den access_token aus der URL + das neue Passwort.
    """
    if len(req.new_password) < 6:
        return JSONResponse({"error": "Passwort muss mindestens 6 Zeichen haben"}, status_code=400)
    try:
        # Session mit dem Token aus der Reset-Mail aufbauen
        supabase.auth.set_session(req.access_token, "")
        supabase.auth.update_user({"password": req.new_password})
        return {"ok": True}
    except Exception as e:
        return JSONResponse({"error": "Link ungültig oder abgelaufen. Bitte erneut anfordern."}, status_code=400)

@app.get("/reset-password", response_class=HTMLResponse)
async def reset_password_page():
    """Seite auf die Supabase nach dem Klick auf den Reset-Link weiterleitet."""
    with open(os.path.join(BASE_DIR, "reset_password.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/datenschutz", response_class=HTMLResponse)
async def datenschutz_page():
    with open(os.path.join(BASE_DIR, "datenschutz.html"), encoding="utf-8") as f:
        return f.read()


# ══════════════════════════════════════════════════════════════════════════════
# PROFIL ROUTES (Auth erforderlich)
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/profile")
async def get_profile(user=Depends(require_auth)):
    """Gibt das eigene Profil des eingeloggten Users zurück."""
    result = supabase_admin.table("profiles").select("*").eq(
        "id", user.id
    ).single().execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Profil nicht gefunden")

    return result.data


@app.put("/api/profile")
async def update_profile(req: ProfileUpdateRequest, user=Depends(require_auth)):
    """
    Aktualisiert das Profil des eingeloggten Users.
    Nur gesetzte Felder werden aktualisiert (PATCH-Verhalten).
    """
    # Nur Felder mit Werten aktualisieren
    update_data = {k: v for k, v in req.model_dump().items() if v is not None}

    if not update_data:
        return JSONResponse({"error": "Keine Daten zum Aktualisieren übergeben"}, status_code=400)

    result = supabase_admin.table("profiles").update(update_data).eq(
        "id", user.id
    ).execute()

    return {"ok": True, "profile": result.data[0] if result.data else None}


@app.post("/api/profile/avatar")
async def upload_avatar(file: UploadFile = File(...), user=Depends(require_auth)):
    """
    Lädt ein Profilbild hoch und speichert es im 'avatars' Bucket.
    Ersetzt das bestehende Bild. Öffentlich sichtbar.
    Max. 2 MB | JPG, PNG, WebP
    """
    content = await file.read()

    # Größe prüfen
    if len(content) > 2 * 1024 * 1024:
        return JSONResponse({"error": "Bild zu groß — max. 2 MB erlaubt"}, status_code=400)

    # Format prüfen
    ext = (file.filename or "").lower().rsplit(".", 1)[-1]
    if ext not in ("jpg", "jpeg", "png", "webp"):
        return JSONResponse({"error": "Nur JPG, PNG oder WebP erlaubt"}, status_code=400)

    storage_path = f"{user.id}/avatar.{ext}"

    try:
        # Alten Avatar löschen (Fehler ignorieren falls nicht vorhanden)
        try:
            supabase_admin.storage.from_("avatars").remove([storage_path])
        except Exception:
            pass

        # Neuen Avatar hochladen
        supabase_admin.storage.from_("avatars").upload(
            path=storage_path,
            file=content,
            file_options={"content-type": file.content_type or "image/jpeg"},
        )

        # Öffentliche URL holen
        public_url = supabase_admin.storage.from_("avatars").get_public_url(storage_path)

        # Profil aktualisieren
        supabase_admin.table("profiles").update(
            {"avatar_url": public_url}
        ).eq("id", user.id).execute()

        return {"ok": True, "avatar_url": public_url}

    except Exception as e:
        return JSONResponse({"error": f"Upload-Fehler: {e}"}, status_code=500)


# ══════════════════════════════════════════════════════════════════════════════
# DOKUMENT ROUTES (Auth erforderlich)
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/api/documents/extract")
async def extract_document_preview(
    file:     UploadFile = File(...),
    doc_type: str        = Form("cv"),
    user=Depends(require_auth),
):
    """
    SCHRITT 1: Datei hochladen → Text extrahieren → zur Überprüfung zurückgeben.
    Noch KEINE Vektorisierung, noch KEIN DB-Eintrag.
    Datei wird temporär in Storage gespeichert (storage_path zurückgegeben).
    """
    content = await file.read()

    if len(content) > 20 * 1024 * 1024:
        return JSONResponse({"error": "Datei zu groß — max. 20 MB"}, status_code=400)

    try:
        text = extract_text_from_file(content, file.filename or "upload.txt")
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    if len(text.strip()) < 50:
        return JSONResponse({"error": "Dokument scheint leer oder konnte nicht gelesen werden"}, status_code=400)

    # Datei temporär in Storage ablegen
    ext          = (file.filename or "upload.txt").lower().rsplit(".", 1)[-1]
    file_type    = ext if ext in ("pdf", "docx", "txt") else "txt"
    storage_path = f"{user.id}/{doc_type}/draft_{uuid.uuid4()}_{file.filename}"

    try:
        supabase_admin.storage.from_("documents").upload(
            path=storage_path,
            file=content,
            file_options={"content-type": file.content_type or "application/octet-stream"},
        )
    except Exception as e:
        return JSONResponse({"error": f"Storage-Upload fehlgeschlagen: {e}"}, status_code=500)

    return JSONResponse({
        "ok":           True,
        "text":         text,
        "storage_path": storage_path,
        "file_name":    file.filename,
        "file_type":    file_type,
        "file_size":    len(content),
        "doc_type":     doc_type,
    })


class FinalizeDocumentRequest(BaseModel):
    storage_path: str
    file_name:    str
    file_type:    str
    file_size:    int
    doc_type:     str
    text:         str   # vom User geprüfter / bearbeiteter Text


@app.post("/api/documents/finalize")
async def finalize_document(req: FinalizeDocumentRequest, user=Depends(require_auth)):
    """
    SCHRITT 2: Vom User geprüften Text in DB speichern und Vektorisierung starten.
    Erst hier wird der Dokument-Eintrag erstellt und die Embedding-Pipeline gestartet.
    """
    ALLOWED_DOC_TYPES = {"cv", "certificate", "portfolio", "cover_letter", "other"}
    if req.doc_type not in ALLOWED_DOC_TYPES:
        req_doc_type = "other"
    else:
        req_doc_type = req.doc_type

    text = req.text.strip()
    if len(text) < 50:
        return JSONResponse({"error": "Text zu kurz — bitte Inhalt prüfen"}, status_code=400)

    expected_chunks = len(split_into_chunks(text))

    doc_result = supabase_admin.table("documents").insert({
        "user_id":         user.id,
        "file_name":       req.file_name,
        "file_type":       req.file_type,
        "doc_type":        req_doc_type,
        "storage_path":    req.storage_path,
        "file_size_bytes": req.file_size,
        "status":          "processing",
        "metadata": {
            "original_filename": req.file_name,
            "char_count":        len(text),
            "expected_chunks":   expected_chunks,
            "is_qa_document":    False,
            "user_reviewed":     True,
        },
    }).execute()

    document_id = doc_result.data[0]["id"]

    asyncio.create_task(
        vectorize_document(document_id, user.id, text, req_doc_type)
    )

    return JSONResponse({
        "ok":              True,
        "document_id":     document_id,
        "status":          "processing",
        "expected_chunks": expected_chunks,
        "message":         f"Dokument wird vektorisiert — {expected_chunks} Chunks.",
    })


@app.post("/api/documents/upload")
async def upload_document(
    file:     UploadFile = File(...),
    doc_type: str        = Form("cv"),
    user=Depends(require_auth),
):
    """Legacy-Endpoint: direkter Upload ohne Preview-Schritt (Kompatibilität)."""
    ALLOWED_DOC_TYPES = {"cv", "certificate", "portfolio", "cover_letter", "other"}
    if doc_type not in ALLOWED_DOC_TYPES:
        doc_type = "other"

    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        return JSONResponse({"error": "Datei zu groß — max. 20 MB erlaubt"}, status_code=400)

    try:
        text = extract_text_from_file(content, file.filename or "upload.txt")
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    if len(text.strip()) < 50:
        return JSONResponse({"error": "Dokument scheint leer zu sein"}, status_code=400)

    ext          = (file.filename or "upload.txt").lower().rsplit(".", 1)[-1]
    file_type    = ext if ext in ("pdf", "docx", "txt") else "txt"
    storage_path = f"{user.id}/{doc_type}/{uuid.uuid4()}_{file.filename}"

    try:
        supabase_admin.storage.from_("documents").upload(
            path=storage_path, file=content,
            file_options={"content-type": file.content_type or "application/octet-stream"},
        )
    except Exception as e:
        return JSONResponse({"error": f"Storage-Upload fehlgeschlagen: {e}"}, status_code=500)

    expected_chunks = len(split_into_chunks(text))
    doc_result = supabase_admin.table("documents").insert({
        "user_id": user.id, "file_name": file.filename, "file_type": file_type,
        "doc_type": doc_type, "storage_path": storage_path,
        "file_size_bytes": len(content), "status": "processing",
        "metadata": {"original_filename": file.filename, "char_count": len(text),
                     "expected_chunks": expected_chunks, "is_qa_document": False},
    }).execute()

    document_id = doc_result.data[0]["id"]
    asyncio.create_task(vectorize_document(document_id, user.id, text, doc_type))

    return JSONResponse({"ok": True, "document_id": document_id, "status": "processing",
                         "expected_chunks": expected_chunks})


@app.get("/api/documents")
async def list_documents(user=Depends(require_auth)):
    """Gibt alle Dokumente des eingeloggten Users zurück (ohne Q&A Dokument)."""
    # neq() schließt NULL-Werte aus — OR-Filter nötig damit normale Uploads erscheinen
    result = supabase_admin.table("documents").select(
        "id, file_name, file_type, doc_type, status, chunk_count, file_size_bytes, created_at, metadata, error_message"
    ).eq("user_id", user.id).or_(
        "metadata->>is_qa_document.is.null,metadata->>is_qa_document.neq.true"
    ).order("created_at", desc=True).execute()

    return result.data or []


class DebugChatRequest(BaseModel):
    question: str

@app.post("/api/debug/chat")
async def debug_chat(req: DebugChatRequest, user=Depends(require_auth)):
    """
    Debug-Endpoint: Gibt die gefundenen Chunks + die generierte Antwort zurück.
    Nur für den eingeloggten Profil-Besitzer sichtbar.
    """
    profile_resp = supabase_admin.table("profiles").select(
        "full_name, job_title, bio, availability_schedule, availability_note, timezone"
    ).eq("id", user.id).single().execute()
    profile = profile_resp.data or {}

    chunks = search_documents(user.id, req.question)

    lang   = detect_language(req.question)
    system = build_system_prompt(profile, chunks, lang)
    msgs   = [
        {"role": "system", "content": system},
        {"role": "user",   "content": req.question},
    ]
    try:
        answer = llm_generate(msgs)
    except Exception as e:
        answer = f"[LLM-Fehler: {e}]"

    return {
        "answer": answer,
        "chunks": [
            {
                "doc_type":    c.get("doc_type", "?"),
                "file_name":   c.get("file_name", "?"),
                "chunk_index": c.get("metadata", {}).get("chunk_index", "?"),
                "similarity":  round(c.get("similarity", 0), 3) if c.get("similarity") else None,
                "content":     c.get("content", ""),
            }
            for c in chunks
        ],
    }


@app.get("/api/documents/{document_id}/status")
async def get_document_status(document_id: str, user=Depends(require_auth)):
    """
    Gibt den aktuellen Verarbeitungs-Status eines Dokuments zurück.
    Das Frontend kann das pollen bis status = 'ready' oder 'error'.
    """
    result = supabase_admin.table("documents").select(
        "id, status, chunk_count, error_message"
    ).eq("id", document_id).eq("user_id", user.id).single().execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Dokument nicht gefunden")

    return result.data


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str, user=Depends(require_auth)):
    """
    Löscht ein Dokument vollständig:
    - Datei aus Supabase Storage
    - Eintrag aus documents (Chunks werden via CASCADE automatisch gelöscht)
    """
    # Sicherstellen dass das Dokument dem User gehört
    doc = supabase_admin.table("documents").select(
        "id, storage_path, metadata"
    ).eq("id", document_id).eq("user_id", user.id).single().execute()

    if not doc.data:
        raise HTTPException(status_code=404, detail="Dokument nicht gefunden")

    # Q&A Dokument darf nicht gelöscht werden
    if doc.data.get("metadata", {}).get("is_qa_document"):
        return JSONResponse({"error": "Das Q&A Dokument kann nicht gelöscht werden"}, status_code=400)

    # Aus Storage löschen (Fehler ignorieren falls schon weg)
    try:
        supabase_admin.storage.from_("documents").remove([doc.data["storage_path"]])
    except Exception as e:
        print(f"[DELETE] Storage-Fehler (ignoriert): {e}")

    # Aus DB löschen (Chunks via ON DELETE CASCADE automatisch mitgelöscht)
    supabase_admin.table("documents").delete().eq(
        "id", document_id
    ).eq("user_id", user.id).execute()

    return {"ok": True}


# ══════════════════════════════════════════════════════════════════════════════
# OFFENE FRAGEN ROUTES (Auth erforderlich)
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/open-questions")
async def get_open_questions(status: str = "open", user=Depends(require_auth)):
    """
    Gibt alle offenen Fragen des eingeloggten Users zurück.
    Status kann 'open', 'answered' oder 'ignored' sein.
    Inkl. Session-Infos (Recruiter-Name, Firma) falls vorhanden.
    """
    result = supabase_admin.table("open_questions").select(
        "*, chat_sessions(recruiter_name, recruiter_company, recruiter_email)"
    ).eq("profile_id", user.id).eq(
        "status", status
    ).order("created_at", desc=True).execute()

    return result.data or []


@app.post("/api/open-questions/{question_id}/answer")
async def answer_question(
    question_id: str,
    req: AnswerQuestionRequest,
    user=Depends(require_auth),
):
    """
    Beantwortet eine offene Frage — der Feedback-Loop:

    1. DB-Funktion answer_open_question() aufrufen:
       → Erstellt neuen document_chunk im Q&A Format
       → Setzt open_questions.status = 'answered'
       → Verknüpft chunk_id mit der Frage

    2. Embedding für den neuen Chunk im Hintergrund berechnen
       → Chatbot kann die Frage beim nächsten Mal beantworten ✓
    """
    if not req.answer.strip():
        return JSONResponse({"error": "Antwort darf nicht leer sein"}, status_code=400)

    if not req.document_id:
        return JSONResponse({"error": "document_id fehlt"}, status_code=400)

    try:
        # DB-Funktion aufrufen
        result = supabase_admin.rpc("answer_open_question", {
            "p_question_id": question_id,
            "p_answer":      req.answer,
            "p_user_id":     user.id,
            "p_document_id": req.document_id,
        }).execute()

        chunk_id = result.data

        # Ursprüngliche Frage laden für das Embedding
        question_data = supabase_admin.table("open_questions").select(
            "question"
        ).eq("id", question_id).single().execute()

        question_text = question_data.data.get("question", "") if question_data.data else ""

        # Embedding im Hintergrund berechnen
        if chunk_id and question_text:
            asyncio.create_task(
                vectorize_qa_chunk(chunk_id, question_text, req.answer)
            )

        return {"ok": True, "chunk_id": chunk_id}

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/open-questions/{question_id}/ignore")
async def ignore_question(question_id: str, user=Depends(require_auth)):
    """Markiert eine offene Frage als ignoriert (kein Chunk wird erstellt)."""
    supabase_admin.table("open_questions").update({
        "status": "ignored"
    }).eq("id", question_id).eq("profile_id", user.id).execute()

    return {"ok": True}


# ══════════════════════════════════════════════════════════════════════════════
# ANALYTICS ROUTE (Auth erforderlich)
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/analytics")
async def get_analytics(user=Depends(require_auth)):
    """
    Dashboard Analytics:
    - Gesamt-Chat-Count
    - Letzte 50 Chat-Sessions (mit Recruiter-Infos)
    - Anzahl offener Fragen
    - Alle Dokumente mit Status
    """
    # Alle Queries parallel ausführen
    profile_resp = supabase_admin.table("profiles").select(
        "total_chat_count, full_name, username"
    ).eq("id", user.id).single().execute()

    sessions_resp = supabase_admin.table("chat_sessions").select(
        "id, recruiter_name, recruiter_company, recruiter_email, message_count, created_at, last_activity_at"
    ).eq("profile_id", user.id).order(
        "created_at", desc=True
    ).limit(50).execute()

    open_q_resp = supabase_admin.table("open_questions").select(
        "id", count="exact"
    ).eq("profile_id", user.id).eq("status", "open").execute()

    docs_resp = supabase_admin.table("documents").select(
        "id, file_name, doc_type, status, chunk_count, file_size_bytes, created_at"
    ).eq("user_id", user.id).or_(
        "metadata->>is_qa_document.is.null,metadata->>is_qa_document.neq.true"
    ).order("created_at", desc=True).execute()

    return {
        "total_chat_count":    profile_resp.data.get("total_chat_count", 0) if profile_resp.data else 0,
        "full_name":           profile_resp.data.get("full_name", "") if profile_resp.data else "",
        "username":            profile_resp.data.get("username", "") if profile_resp.data else "",
        "recent_sessions":     sessions_resp.data or [],
        "open_questions_count": open_q_resp.count or 0,
        "documents":           docs_resp.data or [],
    }


@app.get("/api/sessions")
async def get_sessions(user=Depends(require_auth)):
    """Gibt alle Chat-Sessions des Users zurück (neueste zuerst)."""
    result = supabase_admin.table("chat_sessions").select(
        "id, recruiter_name, recruiter_company, recruiter_email, message_count, created_at, last_activity_at"
    ).eq("profile_id", user.id).order("created_at", desc=True).execute()
    return result.data or []


@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, user=Depends(require_auth)):
    """Gibt alle Nachrichten einer bestimmten Chat-Session zurück."""
    # Erst prüfen ob die Session dem User gehört
    sess = supabase_admin.table("chat_sessions").select("id").eq(
        "id", session_id
    ).eq("profile_id", user.id).execute()
    if not sess.data:
        return JSONResponse({"error": "Session nicht gefunden"}, status_code=404)

    msgs = supabase_admin.table("chat_messages").select(
        "role, content, created_at"
    ).eq("session_id", session_id).order("created_at").execute()
    return msgs.data or []


@app.get("/api/leads")
async def get_leads(user=Depends(require_auth)):
    """Gibt alle Kontakt-Anfragen (Leads) des eingeloggten Users zurück."""
    result = supabase_admin.table("contact_leads").select("*").eq(
        "user_id", user.id
    ).order("created_at", desc=True).execute()
    return result.data or []


class LeadStatusUpdate(BaseModel):
    status: str  # "contacted" | "ignored" | "pending"

@app.patch("/api/leads/{lead_id}/status")
async def update_lead_status(lead_id: str, body: LeadStatusUpdate, user=Depends(require_auth)):
    """Setzt den Status eines Leads (contacted / ignored / pending)."""
    if body.status not in ("contacted", "ignored", "pending"):
        return JSONResponse({"error": "Ungültiger Status"}, status_code=400)
    result = supabase_admin.table("contact_leads").update(
        {"status": body.status}
    ).eq("id", lead_id).eq("user_id", user.id).execute()
    if not result.data:
        return JSONResponse({"error": "Lead nicht gefunden"}, status_code=404)
    return {"ok": True, "status": body.status}


# ══════════════════════════════════════════════════════════════════════════════
# KALENDER-INTEGRATION (Composio)
# ══════════════════════════════════════════════════════════════════════════════

def _get_composio_toolset() -> "ComposioToolSet | None":
    if not COMPOSIO_AVAILABLE or not COMPOSIO_API_KEY:
        return None
    return ComposioToolSet(api_key=COMPOSIO_API_KEY)


class CalendarConnectRequest(BaseModel):
    provider: str = "googlecalendar"   # z.B. "googlecalendar", "outlook"

PROVIDER_MAP = {
    "google":        "googlecalendar",
    "googlecalendar": "googlecalendar",
    "outlook":       "outlook",
    "microsoft":     "outlook",
}

@app.post("/api/calendar/connect")
async def calendar_connect(req: CalendarConnectRequest = CalendarConnectRequest(), user=Depends(require_auth)):
    """
    Startet den OAuth-Flow für die Kalender-Verbindung via Composio.
    Gibt eine redirect_url zurück → Browser öffnet diese für die Anmeldung.
    """
    toolset = _get_composio_toolset()
    if not toolset:
        return JSONResponse({"error": "Composio nicht konfiguriert (COMPOSIO_API_KEY fehlt)"}, status_code=503)

    try:
        provider  = PROVIDER_MAP.get(req.provider.lower(), req.provider.lower())
        entity_id = f"cvbot-{user.id}"
        entity    = toolset.get_entity(entity_id)
        request   = entity.initiate_connection(
            app_name=provider,
            redirect_url=f"{APP_URL}/api/calendar/callback?user_id={user.id}",
        )

        # Entity-ID schon mal speichern
        supabase_admin.table("profiles").update({
            "composio_entity_id": entity_id,
        }).eq("id", user.id).execute()

        return {"ok": True, "redirect_url": request.redirectUrl}

    except Exception as e:
        print(f"[COMPOSIO ❌] connect: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/calendar/callback")
async def calendar_callback(user_id: str):
    """
    Composio leitet nach erfolgreicher OAuth hierher weiter.
    Sofort erste Sync starten und zum Dashboard zurückleiten.
    """
    if not supabase_admin:
        return HTMLResponse("<h1>Fehler</h1>", status_code=503)

    try:
        toolset   = _get_composio_toolset()
        entity_id = f"cvbot-{user_id}"

        # Verbindung als aktiv markieren
        supabase_admin.table("profiles").update({
            "calendar_connected": True,
            "calendar_provider":  "googlecalendar",
            "composio_entity_id": entity_id,
        }).eq("id", user_id).execute()

        # Sofort syncen (Hintergrund-Task)
        if toolset:
            asyncio.create_task(_sync_calendar(user_id, entity_id, toolset))

        # Zurück zum Dashboard
        return HTMLResponse("""
            <html><head>
            <meta http-equiv="refresh" content="2;url=/dashboard#availability"/>
            </head><body style="background:#07080f;color:#fff;font-family:sans-serif;
            display:flex;align-items:center;justify-content:center;height:100vh;flex-direction:column;gap:12px;">
            <div style="font-size:32px;">✅</div>
            <div style="font-size:16px;">Kalender erfolgreich verbunden!</div>
            <div style="font-size:13px;opacity:.5;">Du wirst weitergeleitet…</div>
            </body></html>
        """)
    except Exception as e:
        print(f"[COMPOSIO ❌] callback: {e}")
        return HTMLResponse(f"<h1>Fehler: {e}</h1>", status_code=500)


@app.post("/api/calendar/sync")
async def calendar_sync(user=Depends(require_auth)):
    """
    Manueller Sync: Holt aktuelle Kalender-Ereignisse via Composio
    und konvertiert sie in das Wochenplan-Format.
    """
    toolset = _get_composio_toolset()
    if not toolset:
        return JSONResponse({"error": "Composio nicht konfiguriert"}, status_code=503)

    profile_resp = supabase_admin.table("profiles").select(
        "composio_entity_id, calendar_connected"
    ).eq("id", user.id).single().execute()

    if not profile_resp.data or not profile_resp.data.get("calendar_connected"):
        return JSONResponse({"error": "Kein Kalender verbunden"}, status_code=400)

    entity_id = profile_resp.data["composio_entity_id"]

    try:
        schedule = await asyncio.get_event_loop().run_in_executor(
            executor, lambda: _fetch_and_convert_calendar(entity_id, toolset)
        )

        supabase_admin.table("profiles").update({
            "availability_schedule": schedule,
            "calendar_last_synced":  datetime.utcnow().isoformat(),
        }).eq("id", user.id).execute()

        return {"ok": True, "schedule": schedule, "message": "Kalender erfolgreich synchronisiert!"}

    except Exception as e:
        print(f"[COMPOSIO ❌] sync: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


async def _sync_calendar(user_id: str, entity_id: str, toolset):
    """Hintergrund-Task: Kalender synchronisieren und Wochenplan updaten."""
    try:
        schedule = await asyncio.get_event_loop().run_in_executor(
            executor, lambda: _fetch_and_convert_calendar(entity_id, toolset)
        )
        supabase_admin.table("profiles").update({
            "availability_schedule": schedule,
            "calendar_last_synced":  datetime.utcnow().isoformat(),
        }).eq("id", user_id).execute()
        print(f"[COMPOSIO ✅] Kalender sync für {user_id} abgeschlossen")
    except Exception as e:
        print(f"[COMPOSIO ❌] Hintergrund-Sync: {e}")


def _fetch_and_convert_calendar(entity_id: str, toolset) -> dict:
    """
    Holt Kalender-Ereignisse der nächsten 14 Tage via Composio
    und konvertiert sie in Wochenplan-Slots.

    Logik:
      - Busy-Ereignisse → "nicht verfügbar" Slots
      - Restliche Zeit (06:00–22:00) → "verfügbar" Slots
    """
    import zoneinfo
    from datetime import timedelta

    now       = datetime.utcnow()
    time_min  = now.isoformat() + "Z"
    time_max  = (now + timedelta(days=14)).isoformat() + "Z"

    result = toolset.execute_action(
        action="GOOGLECALENDAR_FIND_EVENT",
        params={
            "calendarId":   "primary",
            "timeMin":       time_min,
            "timeMax":       time_max,
            "singleEvents":  True,
            "orderBy":       "startTime",
        },
        entity_id=entity_id,
    )

    events = []
    if result:
        # Composio v0.7 gibt direkt die Daten zurück
        data = result.get("data") or result
        items = data.get("items") or data.get("events") or []
        if isinstance(items, list):
            events = items

    # Pro Wochentag: Busy-Zeiten sammeln
    DAY_MAP = {0: "mon", 1: "tue", 2: "wed", 3: "thu", 4: "fri", 5: "sat", 6: "sun"}
    busy_by_day: dict[str, list[tuple]] = {k: [] for k in DAY_MAP.values()}

    for event in events:
        start_raw = event.get("start", {})
        end_raw   = event.get("end", {})
        # Nur Termine mit konkreter Uhrzeit (keine Ganztages-Ereignisse für busy-Slots)
        if "dateTime" not in start_raw:
            continue
        try:
            s = datetime.fromisoformat(start_raw["dateTime"].replace("Z", "+00:00"))
            e = datetime.fromisoformat(end_raw["dateTime"].replace("Z", "+00:00"))
            day_key = DAY_MAP.get(s.weekday())
            if day_key:
                busy_by_day[day_key].append((
                    f"{s.hour:02d}:{s.minute:02d}",
                    f"{e.hour:02d}:{e.minute:02d}",
                ))
        except Exception:
            continue

    # Busy-Zeiten → Slots (verfügbar/nicht verfügbar) pro Tag
    WORK_START = "06:00"
    WORK_END   = "22:00"

    schedule = {}
    for day_key, busy_list in busy_by_day.items():
        if not busy_list:
            # Ganztags verfügbar
            schedule[day_key] = [{"start": WORK_START, "end": WORK_END, "available": True}]
            continue

        # Busy-Zeiten sortieren und Slots berechnen
        busy_sorted = sorted(busy_list)
        slots = []
        cursor = WORK_START

        for b_start, b_end in busy_sorted:
            if cursor < b_start:
                slots.append({"start": cursor, "end": b_start, "available": True})
            slots.append({"start": b_start, "end": b_end, "available": False})
            cursor = b_end

        if cursor < WORK_END:
            slots.append({"start": cursor, "end": WORK_END, "available": True})

        schedule[day_key] = slots

    return schedule


@app.delete("/api/calendar/disconnect")
async def calendar_disconnect(user=Depends(require_auth)):
    """Kalender-Verbindung trennen."""
    supabase_admin.table("profiles").update({
        "calendar_connected":  False,
        "calendar_provider":   "",
        "calendar_last_synced": None,
    }).eq("id", user.id).execute()
    return {"ok": True}


@app.post("/api/calendar/webhook")
async def calendar_webhook(request: Request):
    """
    Google Calendar Webhook — wird von Google aufgerufen sobald sich
    etwas im Kalender eines Users ändert.

    ⚠️  NUR AKTIV IN PRODUKTION (benötigt öffentliche HTTPS-URL)
    ⚠️  APP_URL muss auf deine echte Domain zeigen (z.B. https://deinedomain.de)

    Setup (einmalig nach Deployment):
      1. APP_URL in .env auf deine Domain setzen
      2. Google Calendar Watch-API registrieren:
         POST /api/calendar/webhook/register (eingeloggt)
      3. Google schickt dann bei jeder Änderung einen POST an diese URL

    Composio-Alternative:
      Statt Google direkt → Composio Webhook konfigurieren:
      app.composio.dev → Webhooks → URL: https://deinedomain.de/api/calendar/webhook
    """
    # Google schickt bei Webhook-Validierung einen leeren GET — 200 zurückgeben
    channel_id    = request.headers.get("X-Goog-Channel-ID", "")
    resource_state = request.headers.get("X-Goog-Resource-State", "")

    print(f"[WEBHOOK] Empfangen: channel={channel_id}, state={resource_state}")

    if resource_state == "sync":
        # Erste Bestätigungs-Nachricht von Google — einfach bestätigen
        return JSONResponse({"ok": True})

    if resource_state in ("exists", "not_exists", "update"):
        # Echter Kalender-Event: User anhand Channel-ID identifizieren
        if not supabase_admin:
            return JSONResponse({"ok": False}, status_code=503)

        try:
            # Channel-ID = entity_id (wird beim Watch-Setup gesetzt)
            result = supabase_admin.table("profiles").select(
                "id, composio_entity_id"
            ).eq("composio_entity_id", channel_id).execute()

            if result.data:
                user_id   = result.data[0]["id"]
                entity_id = result.data[0]["composio_entity_id"]
                toolset   = _get_composio_toolset()

                if toolset:
                    print(f"[WEBHOOK] Trigger Sync für User {user_id}")
                    asyncio.create_task(_sync_calendar(user_id, entity_id, toolset))

        except Exception as e:
            print(f"[WEBHOOK ❌] {e}")

    return JSONResponse({"ok": True})


@app.post("/api/calendar/webhook/register")
async def register_calendar_webhook(user=Depends(require_auth)):
    """
    Registriert einen Google Calendar Watch-Channel.
    ⚠️  Nur in Produktion sinnvoll — APP_URL muss öffentlich erreichbar sein.

    Google Watch-Kanäle laufen maximal 7 Tage → müssen regelmäßig erneuert werden.
    Der Auto-Sync (alle 30 Min) übernimmt das als Fallback.
    """
    if "localhost" in APP_URL:
        return JSONResponse({
            "error": "Webhooks funktionieren nur mit einer öffentlichen URL. "
                     "Setze APP_URL in .env auf deine Domain (z.B. https://deinedomain.de)."
        }, status_code=400)

    toolset = _get_composio_toolset()
    if not toolset:
        return JSONResponse({"error": "Composio nicht konfiguriert"}, status_code=503)

    profile_resp = supabase_admin.table("profiles").select(
        "composio_entity_id, calendar_connected"
    ).eq("id", user.id).single().execute()

    if not profile_resp.data or not profile_resp.data.get("calendar_connected"):
        return JSONResponse({"error": "Kein Kalender verbunden"}, status_code=400)

    entity_id    = profile_resp.data["composio_entity_id"]
    webhook_url  = f"{APP_URL}/api/calendar/webhook"

    try:
        # Google Calendar Watch via Composio registrieren
        result = toolset.execute_action(
            action="GOOGLECALENDAR_WATCH_EVENTS",
            params={
                "calendarId": "primary",
                "id":         entity_id,          # Channel-ID = entity_id
                "type":       "web_hook",
                "address":    webhook_url,
            },
            entity_id=entity_id,
        )
        print(f"[WEBHOOK ✅] Registriert: {result}")
        return {"ok": True, "webhook_url": webhook_url, "detail": result}

    except Exception as e:
        print(f"[WEBHOOK ❌] Register: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════════════════════
# ÖFFENTLICHE CHATBOT ROUTES (kein Login nötig)
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/public/profile/{username}")
async def get_public_profile(username: str):
    """
    Gibt die öffentlichen Profil-Infos für die Chatbot-Seite zurück.
    Nur is_public=true Profile werden zurückgegeben.
    """
    if not supabase_admin:
        raise HTTPException(status_code=503, detail="Server nicht konfiguriert")

    result = supabase_admin.rpc(
        "get_profile_by_username", {"p_username": username}
    ).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Profil nicht gefunden")

    return result.data[0]


@app.post("/api/public/chat/{username}/session")
async def create_chat_session(username: str, request: Request, chat_token: str | None = None):
    """
    Erstellt eine neue anonyme Chat-Session für einen Recruiter.
    Wird aufgerufen wenn der Recruiter die Chatbot-Seite öffnet.
    Gibt einen session_token zurück der im Browser gespeichert wird.
    Optionaler chat_token (Query-Param) für personalisierte Links.
    """
    if not supabase_admin:
        raise HTTPException(status_code=503, detail="Server nicht konfiguriert")

    profile_result = supabase_admin.rpc(
        "get_profile_by_username", {"p_username": username}
    ).execute()

    if not profile_result.data:
        raise HTTPException(status_code=404, detail="Profil nicht gefunden")

    profile = profile_result.data[0]

    # Token validieren und use_count erhöhen (falls vorhanden)
    token_info = None
    if chat_token:
        token_info = await _validate_and_use_token(chat_token, profile["id"])
        if token_info is None:
            raise HTTPException(
                status_code=403,
                detail="Dieser Link ist abgelaufen oder ungültig."
            )

    session_result = supabase_admin.table("chat_sessions").insert({
        "profile_id": profile["id"],
        "ip_address": str(request.client.host) if request.client else None,
        "user_agent": request.headers.get("user-agent", "")[:500],
    }).execute()

    session = session_result.data[0]

    # Verfügbarkeit prüfen
    avail = get_availability_status(profile)

    # Trial-Status für Counter im Chatbot
    sub_status  = profile.get("subscription_status", "")
    is_trial    = sub_status in ("trialing", "", "winback") or not sub_status
    trial_remaining = TRIAL_DAILY_LIMIT
    if is_trial:
        today       = datetime.now(timezone.utc).date().isoformat()
        t_date      = profile.get("trial_msg_date", "")
        t_count     = profile.get("trial_msg_count", 0) or 0
        if t_date == today:
            trial_remaining = max(0, TRIAL_DAILY_LIMIT - t_count)
        else:
            trial_remaining = TRIAL_DAILY_LIMIT

    return {
        "session_token": session["session_token"],
        "session_id":    session["id"],
        "profile": {
            "full_name":       profile.get("full_name"),
            "job_title":       profile.get("job_title"),
            "avatar_url":      profile.get("avatar_url"),
            "custom_greeting": profile.get("custom_greeting"),
            "chatbot_name":    profile.get("chatbot_name"),
        },
        "availability":      avail,
        "is_trial":          is_trial,
        "trial_remaining":   trial_remaining,
        "trial_daily_limit": TRIAL_DAILY_LIMIT,
        "recruiter_name":    token_info["recruiter_name"] if token_info else None,
        "recruiter_email":   token_info["recruiter_email"] if token_info else None,
    }


@app.post("/api/public/chat/{username}/contact")
async def submit_contact(username: str, req: ContactRequest, request: Request):
    """
    Recruiter hinterlässt Kontaktdaten → E-Mail-Benachrichtigung an Bot-Ersteller.

    Ablauf:
      1. Eingaben validieren
      2. Rate Limiting prüfen (3 Anfragen/Stunde pro IP)
      3. Profil des Bot-Besitzers laden
      4. Owner-E-Mail ermitteln (contact_email aus Profil oder Auth-Account)
      5. E-Mail via Resend senden
      6. Kontaktdaten in open_questions speichern (als Referenz)
    """
    # ── Eingabe-Validierung ─────────────────────────────────────
    if not req.name or len(req.name.strip()) < 2:
        return JSONResponse({"error": "Bitte gib deinen Namen ein."}, status_code=400)
    if not req.email or "@" not in req.email or "." not in req.email.split("@")[-1]:
        return JSONResponse({"error": "Bitte gib eine gültige E-Mail-Adresse ein."}, status_code=400)

    # ── Rate Limiting ──────────────────────────────────────────
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    timestamps = [t for t in _contact_rate.get(ip, []) if now - t < CONTACT_RATE_WINDOW]
    if len(timestamps) >= CONTACT_RATE_LIMIT:
        return JSONResponse(
            {"error": "Zu viele Anfragen. Bitte warte eine Stunde."},
            status_code=429
        )
    timestamps.append(now)
    _contact_rate[ip] = timestamps

    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    # ── Profil laden ───────────────────────────────────────────
    profile_result = supabase_admin.rpc(
        "get_profile_by_username", {"p_username": username}
    ).execute()

    if not profile_result.data:
        return JSONResponse({"error": "Profil nicht gefunden"}, status_code=404)

    profile    = profile_result.data if isinstance(profile_result.data, dict) else profile_result.data[0]
    owner_id   = profile["id"]
    owner_name = profile.get("full_name", username)

    # ── Verfügbarkeit prüfen ───────────────────────────────────
    avail = get_availability_status(profile)

    # ── Lead in DB speichern ───────────────────────────────────
    try:
        supabase_admin.table("contact_leads").insert({
            "user_id":     owner_id,
            "name":        req.name,
            "company":     req.company or "",
            "email":       req.email,
            "message":     req.message or "",
            "notified":    avail["available"],   # sofort als notified wenn verfügbar
        }).execute()
    except Exception as e:
        print(f"[LEADS ❌] {e}")

    # ── Owner-E-Mail ermitteln ─────────────────────────────────
    owner_email = profile.get("contact_email")
    if not owner_email:
        try:
            auth_resp = supabase_admin.auth.admin.get_user_by_id(owner_id)
            owner_email = auth_resp.user.email if auth_resp and auth_resp.user else None
        except Exception:
            pass

    def esc(t: str) -> str:
        return (t or "").replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

    name_esc    = esc(req.name)
    company_esc = esc(req.company)
    email_esc   = esc(req.email)
    msg_esc     = esc(req.message).replace("\n", "<br>")
    next_avail  = avail.get("next_available") or ""

    # ── Pushover Fallback ──────────────────────────────────────
    if not RESEND_AVAILABLE or not RESEND_API_KEY:
        push(
            title=f"Neuer Interessent: {req.name}",
            message=f"{req.company or ''}\n{req.email}".strip(),
        )
        msg_out = ("Deine Kontaktdaten wurden übermittelt! "
                   + (f"{owner_name} ist ab {next_avail} wieder verfügbar und wird dich dann kontaktieren." if not avail["available"] and next_avail else ""))
        return {"ok": True, "message": msg_out, "available": avail["available"], "next_available": next_avail}

    try:
        # ── Mail an Owner (du wirst benachrichtigt) ────────────
        avail_row = ""
        if not avail["available"] and next_avail:
            avail_row = f"<tr><td style='padding:10px 0;font-size:12px;color:rgba(255,255,255,0.35);text-transform:uppercase;letter-spacing:.06em;'>Verfügbar ab</td><td style='padding:10px 0;font-size:14px;color:#f59e0b;'>{next_avail}</td></tr>"

        html_owner = f"""<!DOCTYPE html>
<html><body style="font-family:-apple-system,BlinkMacSystemFont,'Helvetica Neue',sans-serif;background:#07080f;color:#e5e7eb;padding:40px 20px;margin:0;">
<div style="max-width:520px;margin:0 auto;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);border-radius:20px;padding:32px;">
  <h2 style="margin:0 0 6px;font-size:20px;font-weight:700;color:#fff;">Neuer Interessent 🤝</h2>
  <p style="margin:0 0 24px;font-size:13px;color:rgba(255,255,255,0.4);">Jemand hat deinen CV-Chatbot besucht und Interesse gezeigt.</p>
  <table style="width:100%;border-collapse:collapse;">
    <tr><td style="padding:10px 0;font-size:12px;color:rgba(255,255,255,0.35);text-transform:uppercase;letter-spacing:.06em;width:110px;">Name</td><td style="padding:10px 0;font-size:15px;color:#fff;font-weight:600;">{name_esc}</td></tr>
    {"<tr><td style='padding:10px 0;font-size:12px;color:rgba(255,255,255,0.35);text-transform:uppercase;letter-spacing:.06em;'>Firma</td><td style='padding:10px 0;font-size:15px;color:#e5e7eb;'>" + company_esc + "</td></tr>" if req.company else ""}
    <tr><td style="padding:10px 0;font-size:12px;color:rgba(255,255,255,0.35);text-transform:uppercase;letter-spacing:.06em;">E-Mail</td><td style="padding:10px 0;font-size:15px;"><a href="mailto:{email_esc}" style="color:#a78bfa;text-decoration:none;">{email_esc}</a></td></tr>
    {"<tr><td style='padding:10px 0;font-size:12px;color:rgba(255,255,255,0.35);text-transform:uppercase;letter-spacing:.06em;vertical-align:top;'>Nachricht</td><td style='padding:10px 0;font-size:14px;color:#e5e7eb;line-height:1.6;'>" + msg_esc + "</td></tr>" if req.message else ""}
    {avail_row}
  </table>
  <div style="margin-top:28px;padding-top:20px;border-top:1px solid rgba(255,255,255,0.08);">
    <a href="mailto:{email_esc}" style="display:inline-block;background:linear-gradient(135deg,#6d28d9,#1d4ed8);color:#fff;text-decoration:none;padding:12px 24px;border-radius:12px;font-size:14px;font-weight:600;">Jetzt antworten →</a>
  </div>
  <p style="margin:24px 0 0;font-size:11px;color:rgba(255,255,255,0.2);">Gesendet von deinem CV Chatbot (chat/{username})</p>
</div></body></html>"""

        resend_lib.api_key = RESEND_API_KEY
        _mailer = resend_lib.Emails()
        print(f"[RESEND 🔍] FROM={RESEND_FROM!r}  TO={owner_email!r}  KEY={bool(RESEND_API_KEY)}")

        if not owner_email:
            print("[RESEND ⚠️] Keine Owner-E-Mail gefunden – Mail wird nicht gesendet")
        else:
            params: dict = {
                "from":    RESEND_FROM,
                "to":      [owner_email],
                "subject": f"Neuer Interessent: {req.name}" + (f" — {req.company}" if req.company else ""),
                "html":    html_owner,
            }
            if RESEND_FROM != "onboarding@resend.dev":
                params["reply_to"] = [req.email]
            result = _mailer.send(params)
            print(f"[RESEND ✅] Owner-Mail an {owner_email} – ID: {getattr(result,'id',result)}")

        # ── Mail an Recruiter: Bestätigung + wann verfügbar ────
        if not avail["available"] and next_avail:
            html_recruiter = f"""<!DOCTYPE html>
<html><body style="font-family:-apple-system,BlinkMacSystemFont,'Helvetica Neue',sans-serif;background:#07080f;color:#e5e7eb;padding:40px 20px;margin:0;">
<div style="max-width:520px;margin:0 auto;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);border-radius:20px;padding:32px;">
  <h2 style="margin:0 0 6px;font-size:20px;font-weight:700;color:#fff;">Deine Anfrage ist angekommen ✅</h2>
  <p style="margin:0 0 20px;font-size:14px;color:rgba(255,255,255,0.6);line-height:1.6;">
    Hallo {name_esc},<br><br>
    <strong style="color:#fff;">{esc(owner_name)}</strong> wurde über dein Interesse benachrichtigt.<br>
    {esc(owner_name)} ist aktuell nicht verfügbar und wieder erreichbar: <strong style="color:#f59e0b;">{esc(next_avail)}</strong>.
  </p>
  <p style="margin:0;font-size:13px;color:rgba(255,255,255,0.4);">Du wirst automatisch eine Nachricht erhalten sobald {esc(owner_name)} wieder verfügbar ist.</p>
  <div style="margin-top:28px;padding-top:20px;border-top:1px solid rgba(255,255,255,0.08);">
    <p style="font-size:11px;color:rgba(255,255,255,0.2);margin:0;">Gesendet von CV Chatbot — chat/{username}</p>
  </div>
</div></body></html>"""

            _mailer.send({
                "from":    RESEND_FROM,
                "to":      [req.email],
                "subject": f"Deine Anfrage bei {owner_name} — wir melden uns ab {next_avail}",
                "html":    html_recruiter,
            })
            print(f"[RESEND ✅] Recruiter-Bestätigung an {req.email}")

        push(
            title=f"Neuer Interessent: {req.name}",
            message=f"{req.company + chr(10) if req.company else ''}{req.email}",
        )

        msg_out = "Deine Kontaktdaten wurden erfolgreich übermittelt!"
        if not avail["available"] and next_avail:
            msg_out += f" Du bekommst eine E-Mail sobald {owner_name} ab {next_avail} wieder verfügbar ist."

        return {"ok": True, "message": msg_out, "available": avail["available"], "next_available": next_avail}

    except Exception as e:
        print(f"[RESEND ❌] {e}")
        traceback.print_exc()
        return JSONResponse({"error": f"E-Mail konnte nicht gesendet werden: {e}"}, status_code=500)


@app.post("/api/public/chat/{username}/message")
async def chat_message(username: str, req: ChatRequest):
    """
    Verarbeitet eine Chat-Nachricht eines Recruiters und streamt die Antwort.

    Ablauf:
      1. Profil laden
      2. Session-ID aus Token ermitteln
      3. Kontaktdaten-Erkennung (E-Mail im Text?)
      4. Kontaktabsicht-Erkennung
      5. Semantische Vektor-Suche in den Dokumenten
      6. Reflection Loop (Generator + Evaluator)
      7. Bei unbekannter Antwort: open_questions speichern + Push
      8. Nachrichten in chat_messages speichern
      9. Antwort wort-für-wort streamen
    """
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    # Profil laden
    profile_result = supabase_admin.rpc(
        "get_profile_by_username", {"p_username": username}
    ).execute()

    if not profile_result.data:
        return JSONResponse({"error": "Profil nicht gefunden"}, status_code=404)

    profile    = profile_result.data[0]
    user_id    = profile["id"]
    full_name  = profile.get("full_name", "diese Person")
    loop       = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def stream_worker():
        """Läuft in einem Thread (wegen synchroner LLM-Calls)."""
        is_unknown = False
        final      = ""
        session_id = None

        try:
            use_groq    = True   # Default: Groq — wird unten überschrieben
            trial_count = 0

            # Session-ID aus Token ermitteln
            if req.session_token:
                sess_resp = supabase_admin.table("chat_sessions").select(
                    "id"
                ).eq("session_token", req.session_token).single().execute()
                if sess_resp.data:
                    session_id = sess_resp.data["id"]

            email = extract_email(req.message)

            # ── 1. Kontaktdaten empfangen (E-Mail im Text) ─────────────────────
            if email:
                # Name aus der Nachricht extrahieren
                name_match = re.search(
                    r"(?:ich bin|ich heiße|mein name ist|my name is)\s+"
                    r"([A-ZÄÖÜ][a-zäöüß]+(?:[\s\-][A-ZÄÖÜ][a-zäöüß]+)?)",
                    req.message, re.IGNORECASE
                )
                recruiter_name = name_match.group(1) if name_match else "Interessent"

                # Firma extrahieren
                firma_match = re.search(
                    r"(?:von der firma|bei der firma|bei firma|von firma|firma|company|unternehmen)"
                    r"\s*[:\-]?\s*([A-Za-zÄÖÜäöüß0-9\s\-&]+?)(?:\s*[,;]|\s*$)",
                    req.message, re.IGNORECASE
                )
                recruiter_company = firma_match.group(1).strip() if firma_match else None

                final = (
                    f"Vielen Dank, **{recruiter_name}**! 🙏 "
                    f"Ihre Kontaktdaten wurden gespeichert. "
                    f"**{full_name}** wird sich so bald wie möglich bei Ihnen melden!"
                )

                # Kontaktdaten in der Session speichern
                if session_id:
                    supabase_admin.table("chat_sessions").update({
                        "recruiter_name":    recruiter_name,
                        "recruiter_email":   email,
                        "recruiter_company": recruiter_company,
                    }).eq("id", session_id).execute()

                # Push-Benachrichtigung an den Profil-Besitzer
                push(
                    title=f"📬 Neuer Kontakt — {full_name}",
                    message=f"Name: {recruiter_name}\nE-Mail: {email}"
                            + (f"\nFirma: {recruiter_company}" if recruiter_company else ""),
                )
                print(f"  [KONTAKT] {recruiter_name} | {email} | {recruiter_company}")

            # ── 2. KI-Antwort mit Vektor-Suche + Reflection Loop ───────────────
            # Die KI entscheidet selbst ob es eine Frage oder Kontaktabsicht ist
            else:
                # ── Subscription Status & Routing ──────────────────────────────
                owner_sub = supabase_admin.table("profiles").select(
                    "subscription_status, trial_msg_count, trial_msg_date"
                ).eq("id", user_id).single().execute().data or {}

                sub_status = owner_sub.get("subscription_status", "")
                # Groq für: Trial, kein Abo, Win-Back Rabattmonat
                use_groq   = sub_status in ("trialing", "", "winback") or not sub_status

                # ── Trial Tageslimit prüfen ────────────────────────────────────
                if use_groq:
                    today       = datetime.now(timezone.utc).date().isoformat()
                    trial_date  = owner_sub.get("trial_msg_date", "")
                    trial_count = owner_sub.get("trial_msg_count", 0) or 0

                    if trial_date != today:
                        # Neuer Tag → Counter zurücksetzen
                        trial_count = 0
                        supabase_admin.table("profiles").update({
                            "trial_msg_count": 0,
                            "trial_msg_date":  today,
                        }).eq("id", user_id).execute()

                    if trial_count >= TRIAL_DAILY_LIMIT:
                        asyncio.run_coroutine_threadsafe(
                            queue.put(("done", {"unknown": False, "limit_reached": True})), loop
                        )
                        return

                print(f"  [LLM] Routing → {'Groq (Trial)' if use_groq else 'Mistral (Paid)'}")

                # Semantisch ähnliche Chunks finden
                context_chunks = search_documents(user_id, req.message)
                print(f"  [SEARCH] {len(context_chunks)} relevante Chunks gefunden")

                # Reflection Loop
                approved = reflection_loop(
                    profile, req.message, req.history, context_chunks,
                    use_groq=use_groq,
                )

                if approved is None or is_unknown_answer(approved or ""):
                    # Antwort nicht möglich → als offene Frage speichern
                    final = (
                        f"Zu dieser Frage habe ich leider nicht genug Informationen. "
                        f"**{full_name}** wurde direkt benachrichtigt und wird Ihre Frage "
                        f"persönlich beantworten. Sie können auch gerne Ihre Kontaktdaten hinterlassen!"
                    )
                    is_unknown = True

                    # Offene Frage in DB speichern
                    supabase_admin.table("open_questions").insert({
                        "profile_id": user_id,
                        "question":   req.message,
                        "session_id": session_id,
                        "status":     "open",
                    }).execute()

                    # Push an den Profil-Besitzer
                    push(
                        title=f"❓ Offene Frage — {full_name}",
                        message=f'Recruiter fragte:\n"{req.message[:200]}"',
                    )
                    print(f"  [OFFEN] Frage gespeichert: {req.message[:60]}...")

                else:
                    final = approved

                # "Sie"-Erkennung: einmalig pro Session einen Duzen-Hinweis voranstellen
                if _SIE_RE.search(req.message) and req.session_token not in _sie_hint_sent:
                    final = f"Sie können mich übrigens gerne duzen, falls Sie das bevorzugen 😊\n\n{final}"
                    _sie_hint_sent.add(req.session_token)

            # ── Nachrichten-Zähler für Profil-Besitzer erhöhen ─────────────────
            try:
                owner_profile = supabase_admin.table("profiles").select(
                    "monthly_message_count, subscription_plan, subscription_status, billing_period_start"
                ).eq("id", user_id).single().execute().data or {}
                _reset_monthly_counter_if_needed(owner_profile)
                if owner_profile.get("subscription_status") == "active":
                    supabase_admin.rpc("increment_message_count", {"p_user_id": user_id}).execute()
                elif use_groq:
                    # Trial Counter erhöhen
                    new_count = (trial_count or 0) + 1
                    supabase_admin.table("profiles").update({
                        "trial_msg_count": new_count,
                        "trial_msg_date":  datetime.now(timezone.utc).date().isoformat(),
                    }).eq("id", user_id).execute()
                    # Aktualisierten Reststand an Frontend senden
                    remaining = max(0, TRIAL_DAILY_LIMIT - new_count)
                    asyncio.run_coroutine_threadsafe(
                        queue.put(("trial_info", {"remaining": remaining, "limit": TRIAL_DAILY_LIMIT})), loop
                    )
            except Exception as _ce:
                print(f"[BILLING] Zähler-Update Fehler: {_ce}")

            # ── Nachrichten in DB speichern ────────────────────────────────────
            if session_id:
                supabase_admin.table("chat_messages").insert([
                    {
                        "session_id": session_id,
                        "profile_id": user_id,
                        "role":       "user",
                        "content":    req.message,
                    },
                    {
                        "session_id": session_id,
                        "profile_id": user_id,
                        "role":       "assistant",
                        "content":    final,
                    },
                ]).execute()

            # ── Antwort wort-für-wort in die Queue schieben (Streaming) ────────
            words = final.split(" ")
            for i, word in enumerate(words):
                chunk = word + (" " if i < len(words) - 1 else "")
                asyncio.run_coroutine_threadsafe(
                    queue.put(("data", chunk)), loop
                )

        except Exception as e:
            print(f"[CHAT ❌] {e}")
            asyncio.run_coroutine_threadsafe(
                queue.put(("error", str(e))), loop
            )
        finally:
            asyncio.run_coroutine_threadsafe(
                queue.put(("done", {"unknown": is_unknown})), loop
            )

    # Worker in Thread-Pool ausführen
    executor.submit(stream_worker)

    async def generate():
        """SSE Generator — schickt Daten chunk-weise an den Browser."""
        while True:
            typ, data = await queue.get()
            if typ == "data":
                yield f"data: {json.dumps({'delta': data})}\n\n"
            elif typ == "trial_info":
                yield f"data: {json.dumps({'trial_info': data})}\n\n"
            elif typ == "error":
                yield f"data: {json.dumps({'error': data})}\n\n"
                break
            elif typ == "done":
                is_unk      = data.get("unknown", False)      if isinstance(data, dict) else False
                limit_hit   = data.get("limit_reached", False) if isinstance(data, dict) else False
                yield f"data: {json.dumps({'done': True, 'show_contact': is_unk, 'limit_reached': limit_hit})}\n\n"
                break

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ══════════════════════════════════════════════════════════════════════════════
# PADDLE BILLING
# ══════════════════════════════════════════════════════════════════════════════

def _paddle_api(method: str, path: str, body: dict = None) -> dict:
    """Hilfsfunktion für Paddle API Calls (v1)."""
    base = (
        "https://sandbox-api.paddle.com"
        if PADDLE_ENVIRONMENT == "sandbox"
        else "https://api.paddle.com"
    )
    headers = {
        "Authorization": f"Bearer {PADDLE_API_KEY}",
        "Content-Type":  "application/json",
    }
    url = f"{base}{path}"
    resp = requests.request(method, url, headers=headers, json=body, timeout=15)
    return resp.json()


def _verify_paddle_webhook(raw_body: bytes, ts: str, h1: str) -> bool:
    """
    Verifiziert die Paddle Webhook-Signatur mit HMAC-SHA256.
    https://developer.paddle.com/webhooks/signature-verification
    """
    if not PADDLE_WEBHOOK_SECRET:
        return True   # Im Dev-Modus ohne Secret: immer akzeptieren
    signed = f"{ts}:{raw_body.decode('utf-8')}"
    expected = hmac.new(
        PADDLE_WEBHOOK_SECRET.encode("utf-8"),
        signed.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, h1)


def _plan_from_price_id(price_id: str) -> str:
    """Gibt den internen Plan-Slug zurück basierend auf der Paddle Price ID."""
    if price_id == PADDLE_PRICE_BASIC_MO:
        return "basic"
    if price_id == PADDLE_PRICE_BASIC_YR:
        return "basic_yearly"
    if price_id == PADDLE_PRICE_PRO_MO:
        return "pro"
    if price_id == PADDLE_PRICE_PRO_YR:
        return "pro_yearly"
    return "pro"   # Fallback


def _reset_monthly_counter_if_needed(profile: dict) -> bool:
    """
    Prüft ob der monatliche Zähler zurückgesetzt werden muss.
    Gibt True zurück wenn ein Reset erfolgt ist.
    """
    period_start = profile.get("billing_period_start")
    if not period_start:
        return False
    try:
        # period_start kann ein String oder datetime sein
        if isinstance(period_start, str):
            ps = datetime.fromisoformat(period_start.replace("Z", "+00:00"))
        else:
            ps = period_start
        now = datetime.now(timezone.utc)
        # Neue Periode: mehr als 30 Tage seit letztem Reset
        if (now - ps).days >= 30:
            supabase_admin.table("profiles").update({
                "monthly_message_count": 0,
                "billing_period_start":  now.isoformat(),
            }).eq("id", profile["id"]).execute()
            return True
    except Exception as e:
        print(f"[BILLING] Reset-Check Fehler: {e}")
    return False


@app.post("/api/webhooks/paddle")
async def paddle_webhook(request: Request):
    """
    Empfängt und verarbeitet Paddle Webhook-Events.
    Relevante Events:
      - subscription.created   → Abo aktivieren
      - subscription.updated   → Plan/Status aktualisieren
      - subscription.canceled  → Abo deaktivieren
      - subscription.past_due  → Zahlung fehlgeschlagen
    """
    raw_body = await request.body()

    # Signatur prüfen
    ts = request.headers.get("Paddle-Signature", "")
    # Format: "ts=1234567890;h1=abc..."
    sig_parts = dict(p.split("=", 1) for p in ts.split(";") if "=" in p)
    timestamp  = sig_parts.get("ts", "")
    h1         = sig_parts.get("h1", "")

    if not _verify_paddle_webhook(raw_body, timestamp, h1):
        print("[PADDLE WEBHOOK ❌] Ungültige Signatur")
        return JSONResponse({"error": "Invalid signature"}, status_code=401)

    try:
        event = json.loads(raw_body)
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)

    event_type = event.get("event_type", "")
    data       = event.get("data", {})
    print(f"[PADDLE WEBHOOK] Event: {event_type}")

    if not supabase_admin:
        return JSONResponse({"error": "DB nicht verfügbar"}, status_code=503)

    # ── subscription.created / subscription.activated ──────────────────────
    if event_type in ("subscription.created", "subscription.activated"):
        sub_id      = data.get("id")
        customer_id = data.get("customer_id")
        status      = data.get("status", "active")
        items       = data.get("items", [])
        price_id    = items[0]["price"]["id"] if items else ""
        plan        = _plan_from_price_id(price_id)
        period_end  = data.get("current_billing_period", {}).get("ends_at")
        period_start = data.get("current_billing_period", {}).get("starts_at")

        # Custom data enthält die user_id die wir beim Checkout mitschicken
        user_id = data.get("custom_data", {}).get("user_id")

        if user_id:
            supabase_admin.table("profiles").update({
                "subscription_status":    status,
                "subscription_plan":      plan,
                "paddle_customer_id":     customer_id,
                "paddle_subscription_id": sub_id,
                "monthly_message_count":  0,
                "billing_period_start":   period_start,
                "current_period_end":     period_end,
            }).eq("id", user_id).execute()
            print(f"[PADDLE ✅] Abo aktiviert: User {user_id} → Plan {plan}")
        else:
            # Fallback: per customer_id suchen
            res = supabase_admin.table("profiles").select("id").eq(
                "paddle_customer_id", customer_id
            ).execute()
            if res.data:
                supabase_admin.table("profiles").update({
                    "subscription_status":    status,
                    "subscription_plan":      plan,
                    "paddle_subscription_id": sub_id,
                    "monthly_message_count":  0,
                    "billing_period_start":   period_start,
                    "current_period_end":     period_end,
                }).eq("id", res.data[0]["id"]).execute()
                print(f"[PADDLE ✅] Abo aktiviert via customer_id: {customer_id} → {plan}")

    # ── subscription.updated ───────────────────────────────────────────────
    elif event_type == "subscription.updated":
        sub_id   = data.get("id")
        status   = data.get("status", "active")
        items    = data.get("items", [])
        price_id = items[0]["price"]["id"] if items else ""
        plan     = _plan_from_price_id(price_id)
        period_end = data.get("current_billing_period", {}).get("ends_at")

        res = supabase_admin.table("profiles").select("id").eq(
            "paddle_subscription_id", sub_id
        ).execute()
        if res.data:
            supabase_admin.table("profiles").update({
                "subscription_status": status,
                "subscription_plan":   plan,
                "current_period_end":  period_end,
            }).eq("id", res.data[0]["id"]).execute()
            print(f"[PADDLE ✅] Abo aktualisiert: {sub_id} → {plan} ({status})")

    # ── subscription.canceled ──────────────────────────────────────────────
    elif event_type == "subscription.canceled":
        sub_id = data.get("id")
        res = supabase_admin.table("profiles").select("id, full_name").eq(
            "paddle_subscription_id", sub_id
        ).execute()
        if res.data:
            user_id   = res.data[0]["id"]
            full_name = res.data[0].get("full_name", "")
            try:
                auth_user = supabase_admin.auth.admin.get_user_by_id(user_id)
                email = auth_user.user.email if auth_user and auth_user.user else ""
            except Exception:
                email = ""
            now_iso   = datetime.now(timezone.utc).isoformat()

            supabase_admin.table("profiles").update({
                "subscription_status":  "canceled",
                "winback_status":       "email1_pending",
                "canceled_at":          now_iso,
            }).eq("id", user_id).execute()

            # Win-Back E-Mail 1 sofort senden
            asyncio.create_task(_send_winback_email1(email, full_name, user_id))
            print(f"[PADDLE ✅] Abo gekündigt: {sub_id} — Win-Back Email 1 geplant")

    # ── subscription.past_due ──────────────────────────────────────────────
    elif event_type == "subscription.past_due":
        sub_id = data.get("id")
        res = supabase_admin.table("profiles").select("id").eq(
            "paddle_subscription_id", sub_id
        ).execute()
        if res.data:
            supabase_admin.table("profiles").update({
                "subscription_status": "past_due",
            }).eq("id", res.data[0]["id"]).execute()
            print(f"[PADDLE ⚠️] Zahlung fehlgeschlagen: {sub_id}")

    return {"ok": True}


# ══════════════════════════════════════════════════════════════════════════════
# ONBOARDING & FRAGEN-POOL
# ══════════════════════════════════════════════════════════════════════════════

ONBOARDING_QUESTIONS = [
    {"pool_key": "ob_identity",  "priority": 105, "question": "Wer bist du? Beschreibe dich, deinen beruflichen Hintergrund und deinen Werdegang so ausführlich wie möglich."},
    {"pool_key": "ob_strengths", "priority": 104, "question": "Was sind deine wichtigsten Stärken und Kernkompetenzen? Gib konkrete Beispiele."},
    {"pool_key": "ob_motivation","priority": 103, "question": "Was motiviert dich beruflich und was suchst du in deiner nächsten Position?"},
    {"pool_key": "ob_success",   "priority": 102, "question": "Was sind deine größten beruflichen Erfolge und worauf bist du am stolzesten?"},
    {"pool_key": "ob_unique",    "priority": 101, "question": "Was macht dich als Kandidat einzigartig — warum sollte ein Unternehmen genau dich einstellen?"},
]

POOL_QUESTIONS = [
    # Motivation & Wechsel
    {"pool_key": "p_why_change",      "priority": 90, "question": "Warum möchtest du deinen aktuellen Job wechseln?"},
    {"pool_key": "p_5years",          "priority": 89, "question": "Wo siehst du dich in 5 Jahren beruflich?"},
    {"pool_key": "p_weaknesses",      "priority": 88, "question": "Was sind deine größten Schwächen und wie arbeitest du aktiv daran?"},
    {"pool_key": "p_failure",         "priority": 87, "question": "Erzähle von einem Misserfolg oder Fehler in deiner Karriere — was hast du daraus gelernt?"},
    {"pool_key": "p_last_job_left",   "priority": 86, "question": "Warum hast du dein letztes Unternehmen verlassen?"},
    # Arbeitsweise
    {"pool_key": "p_team_solo",       "priority": 85, "question": "Arbeitest du lieber im Team oder alleine? Beschreibe deinen idealen Arbeitsstil."},
    {"pool_key": "p_stress",          "priority": 84, "question": "Wie gehst du mit Stress, Druck und engen Deadlines um? Gib ein konkretes Beispiel."},
    {"pool_key": "p_prio",            "priority": 83, "question": "Wie priorisierst du Aufgaben wenn du mehrere dringende Projekte gleichzeitig hast?"},
    {"pool_key": "p_conflict",        "priority": 82, "question": "Wie gehst du mit Konflikten im Team oder mit Vorgesetzten um?"},
    {"pool_key": "p_feedback",        "priority": 81, "question": "Wie gehst du mit kritischem Feedback um? Gib ein konkretes Beispiel."},
    # Karriere & Projekte
    {"pool_key": "p_challenge",       "priority": 80, "question": "Was war die größte Herausforderung in deiner Karriere und wie hast du sie gemeistert?"},
    {"pool_key": "p_projects",        "priority": 79, "question": "Welche Projekte hast du erfolgreich geleitet oder maßgeblich beigetragen? Was war dein konkreter Beitrag?"},
    {"pool_key": "p_last_learned",    "priority": 78, "question": "Was hast du in deiner letzten Position am meisten gelernt?"},
    {"pool_key": "p_initiative",      "priority": 77, "question": "Erzähle von einer Situation wo du aus eigener Initiative etwas verbessert oder angepackt hast."},
    {"pool_key": "p_convince",        "priority": 76, "question": "Beschreibe eine Situation wo du jemanden von einer Idee oder Lösung überzeugen musstest."},
    # Fähigkeiten & Wissen
    {"pool_key": "p_skills_applied",  "priority": 75, "question": "Wie hast du deine wichtigsten Fähigkeiten in der Praxis konkret eingesetzt? Beschreibe Situationen mit messbaren Ergebnissen."},
    {"pool_key": "p_lang_situations", "priority": 74, "question": "In welchen Sprachsituationen fühlst du dich besonders sicher — Präsentationen, Verhandlungen, technische Diskussionen auf Englisch?"},
    {"pool_key": "p_leadership",      "priority": 73, "question": "Hast du Erfahrung in der Führung von Teams oder Mitarbeitern? Beschreibe deinen Führungsstil."},
    {"pool_key": "p_upskill",         "priority": 72, "question": "Wie hältst du deine Fähigkeiten aktuell? Welche Weiterbildungen oder Zertifikate hast du absolviert?"},
    {"pool_key": "p_agile",           "priority": 71, "question": "Hast du Erfahrung mit agilen Methoden wie Scrum, Kanban oder OKRs?"},
    # Erwartungen & Kultur
    {"pool_key": "p_employer_expect", "priority": 70, "question": "Was ist dir bei einem Arbeitgeber am wichtigsten — Kultur, Wachstum, Gehalt, Flexibilität?"},
    {"pool_key": "p_culture",         "priority": 69, "question": "In welcher Unternehmenskultur arbeitest du am produktivsten?"},
    {"pool_key": "p_manager",         "priority": 68, "question": "Was erwartest du von deiner direkten Führungskraft?"},
    {"pool_key": "p_wlb",             "priority": 67, "question": "Wie wichtig ist dir Work-Life-Balance und wie lebst du das konkret?"},
    {"pool_key": "p_remote",          "priority": 66, "question": "Bevorzugst du Remote-Arbeit, Hybrid oder Präsenz im Büro — und warum?"},
    # Soft Skills
    {"pool_key": "p_colleagues",      "priority": 65, "question": "Wie würden dich deine Kollegen beschreiben? Was würden sie als deine größte Stärke nennen?"},
    {"pool_key": "p_manager_desc",    "priority": 64, "question": "Wie würde dein ehemaliger Vorgesetzter dich als Mitarbeiter beschreiben?"},
    {"pool_key": "p_change",          "priority": 63, "question": "Wie gehst du mit Veränderungen, Umstrukturierungen oder Unsicherheit um?"},
    {"pool_key": "p_difficult_col",   "priority": 62, "question": "Hast du schon mit einem schwierigen Kollegen oder Kunden gearbeitet? Wie hast du das gehandhabt?"},
    {"pool_key": "p_multi_proj",      "priority": 61, "question": "Wie managst du mehrere Projekte gleichzeitig ohne den Überblick zu verlieren?"},
    # Branche & Netzwerk
    {"pool_key": "p_industry",        "priority": 60, "question": "Welche Branchenerfahrung bringst du mit und welche Trends siehst du in deinem Fachbereich?"},
    {"pool_key": "p_network",         "priority": 59, "question": "Hast du ein professionelles Netzwerk und wie pflegst du es aktiv?"},
    {"pool_key": "p_resources",       "priority": 58, "question": "Welche Fachpublikationen, Podcasts oder Communities nutzt du um up-to-date zu bleiben?"},
    {"pool_key": "p_travel",          "priority": 57, "question": "Bist du bereit zu reisen oder für eine Stelle umzuziehen?"},
    {"pool_key": "p_salary",          "priority": 56, "question": "Was ist deine Gehaltsvorstellung und wann könntest du frühestens anfangen?"},
    # Persönlichkeit
    {"pool_key": "p_hobbies_impact",  "priority": 55, "question": "Wie haben deine Hobbys oder außerberuflichen Aktivitäten deine professionelle Entwicklung oder Denkweise beeinflusst?"},
    {"pool_key": "p_proud",           "priority": 54, "question": "Auf welche persönliche Eigenschaft oder Leistung bist du am stolzesten?"},
    {"pool_key": "p_excellent",       "priority": 53, "question": "Was unterscheidet deiner Meinung nach einen guten von einem exzellenten Mitarbeiter?"},
    {"pool_key": "p_decision",        "priority": 52, "question": "Beschreibe wie du wichtige Entscheidungen unter Unsicherheit triffst."},
    {"pool_key": "p_risk",            "priority": 51, "question": "Hast du jemals ein berufliches Risiko auf dich genommen? Was war das Ergebnis?"},
    # Abschluss
    {"pool_key": "p_goals_lt",        "priority": 50, "question": "Was sind deine langfristigen Karriereziele in den nächsten 10 Jahren?"},
    {"pool_key": "p_goals_st",        "priority": 49, "question": "Was möchtest du in den nächsten 12 Monaten beruflich konkret erreichen?"},
    {"pool_key": "p_add_value",       "priority": 48, "question": "Wie würdest du in den ersten 90 Tagen in einer neuen Stelle Mehrwert schaffen?"},
    {"pool_key": "p_ideal_role",      "priority": 47, "question": "Beschreibe deine ideale Stelle so konkret wie möglich — Aufgaben, Team, Branche."},
    {"pool_key": "p_open_sharing",    "priority": 46, "question": "Gibt es etwas über dich oder deine Erfahrungen das du potenziellen Arbeitgebern unbedingt mitteilen möchtest?"},
    # Situation & Verhalten (STAR)
    {"pool_key": "p_star_lead",       "priority": 45, "question": "Beschreibe eine Situation wo du ohne formale Autorität eine Führungsrolle übernommen hast."},
    {"pool_key": "p_star_innov",      "priority": 44, "question": "Erzähle von einem Mal wo du einen Prozess oder eine Arbeitsweise innovativ verbessert hast."},
    {"pool_key": "p_star_deadline",   "priority": 43, "question": "Beschreibe eine Situation wo du eine schier unmögliche Deadline einhalten musstest."},
    {"pool_key": "p_star_data",       "priority": 42, "question": "Wie nutzt du Daten oder Kennzahlen um Entscheidungen zu treffen? Gib ein Beispiel."},
    {"pool_key": "p_star_collab",     "priority": 41, "question": "Beschreibe ein Projekt wo funktionsübergreifende Zusammenarbeit entscheidend war."},
    {"pool_key": "p_star_customer",   "priority": 40, "question": "Wie gehst du mit unzufriedenen Kunden oder Stakeholdern um? Konkrete Situation?"},
]

ALL_POOL_QUESTIONS = ONBOARDING_QUESTIONS + POOL_QUESTIONS


def _get_or_create_qa_document(user_id: str) -> str:
    """Gibt die ID des Q&A-Pool-Dokuments zurück, erstellt es falls nötig."""
    result = supabase_admin.table("documents").select("id").eq("user_id", user_id).eq("file_name", "__qa_pool__").execute()
    if result.data:
        return result.data[0]["id"]
    doc = supabase_admin.table("documents").insert({
        "user_id":         user_id,
        "file_name":       "__qa_pool__",
        "file_type":       "txt",
        "doc_type":        "other",
        "storage_path":    "",
        "file_size_bytes": 0,
        "status":          "ready",
        "metadata":        {"source": "qa_pool"},
    }).execute()
    return doc.data[0]["id"]


def _vectorize_pool_answer(question_id: str, question: str, answer: str, user_id: str, document_id: str, existing_chunk_id: str | None) -> str:
    """Erstellt/aktualisiert den Chunk für eine Pool-Antwort."""
    text      = f"Frage: {question}\nAntwort: {answer}"
    embedding = generate_embedding(text)

    if existing_chunk_id:
        supabase_admin.table("document_chunks").update({
            "content":   text,
            "embedding": embedding,
            "metadata":  {"doc_type": "qa_pool", "source": "pool_answer"},
        }).eq("id", existing_chunk_id).execute()
        return existing_chunk_id
    else:
        count = supabase_admin.table("document_chunks").select("chunk_index").eq("document_id", document_id).execute()
        result = supabase_admin.table("document_chunks").insert({
            "document_id": document_id,
            "user_id":     user_id,
            "chunk_index": len(count.data),
            "content":     text,
            "embedding":   embedding,
            "token_count": len(text.split()),
            "metadata":    {"doc_type": "qa_pool", "source": "pool_answer"},
        }).execute()
        return result.data[0]["id"]


def _seed_pool_questions(user_id: str, skip_onboarding: bool = False):
    """Fügt alle Pool-Fragen für einen User ein (falls noch nicht vorhanden)."""
    existing_keys = {r["pool_key"] for r in supabase_admin.table("open_questions").select("pool_key").eq("profile_id", user_id).not_.is_("pool_key", "null").execute().data}

    to_insert = []
    for q in ALL_POOL_QUESTIONS:
        if q["pool_key"] in existing_keys:
            continue
        is_onb = q in ONBOARDING_QUESTIONS
        to_insert.append({
            "profile_id":       user_id,
            "question":         q["question"],
            "pool_key":         q["pool_key"],
            "is_pool_question": True,
            "is_onboarding":    is_onb,
            "priority":         q["priority"],
            "status":           "open",
        })

    if to_insert:
        supabase_admin.table("open_questions").insert(to_insert).execute()


@app.get("/api/onboarding/status")
async def onboarding_status(user=Depends(require_auth)):
    """Prüft ob der User das Onboarding bereits gesehen hat."""
    result = supabase_admin.table("open_questions").select("id").eq("profile_id", user.id).eq("is_pool_question", True).limit(1).execute()
    return {"seeded": len(result.data) > 0}


@app.post("/api/onboarding/seed")
async def seed_onboarding(user=Depends(require_auth)):
    """Initialisiert Pool-Fragen für neuen User."""
    _seed_pool_questions(user.id)
    return {"ok": True}


class OnboardingAnswersRequest(BaseModel):
    answers: dict[str, str]


@app.post("/api/onboarding/complete")
async def complete_onboarding(req: OnboardingAnswersRequest, user=Depends(require_auth)):
    """Speichert Onboarding-Antworten und vektorisiert sie. Seedet restliche Pool-Fragen."""
    _seed_pool_questions(user.id)
    document_id = _get_or_create_qa_document(user.id)

    for pool_key, answer in req.answers.items():
        if not answer.strip():
            continue
        q_row = supabase_admin.table("open_questions").select("*").eq("profile_id", user.id).eq("pool_key", pool_key).execute()
        if not q_row.data:
            continue
        q = q_row.data[0]
        chunk_id = _vectorize_pool_answer(q["id"], q["question"], answer, user.id, document_id, q.get("chunk_id"))
        supabase_admin.table("open_questions").update({
            "answer":      answer,
            "status":      "answered",
            "chunk_id":    chunk_id,
            "answered_at": "now()",
        }).eq("id", q["id"]).execute()

    return {"ok": True}


@app.get("/api/pool-questions")
async def get_pool_questions(user=Depends(require_auth)):
    """Gibt alle Pool-Fragen des Users zurück, sortiert nach Priorität."""
    result = supabase_admin.table("open_questions").select("*").eq("profile_id", user.id).eq("is_pool_question", True).order("priority", desc=True).execute()
    return {"questions": result.data or []}


class PoolAnswerRequest(BaseModel):
    answer: str


@app.post("/api/pool-questions/{question_id}/answer")
async def answer_pool_question(question_id: str, req: PoolAnswerRequest, user=Depends(require_auth)):
    """Beantwortet oder aktualisiert eine Pool-Frage und vektorisiert die Antwort."""
    if not req.answer.strip():
        return JSONResponse({"error": "Antwort darf nicht leer sein"}, status_code=400)

    q_row = supabase_admin.table("open_questions").select("*").eq("id", question_id).eq("profile_id", user.id).execute()
    if not q_row.data:
        raise HTTPException(status_code=404, detail="Frage nicht gefunden")

    q           = q_row.data[0]
    document_id = _get_or_create_qa_document(user.id)
    chunk_id    = _vectorize_pool_answer(question_id, q["question"], req.answer, user.id, document_id, q.get("chunk_id"))

    supabase_admin.table("open_questions").update({
        "answer":      req.answer,
        "status":      "answered",
        "chunk_id":    chunk_id,
        "answered_at": "now()",
        "updated_at":  "now()",
    }).eq("id", question_id).execute()

    return {"ok": True, "chunk_id": chunk_id}


@app.post("/api/pool-questions/{question_id}/reset")
async def reset_pool_question(question_id: str, user=Depends(require_auth)):
    """Setzt eine beantwortete Pool-Frage zurück auf 'open' (ohne Chunk zu löschen)."""
    supabase_admin.table("open_questions").update({
        "status": "open", "answer": None, "answered_at": None,
    }).eq("id", question_id).eq("profile_id", user.id).execute()
    return {"ok": True}


# ══════════════════════════════════════════════════════════════════════════════
# STRUKTURIERTER LEBENSLAUF (CV ENTRIES)
# ══════════════════════════════════════════════════════════════════════════════

def _get_or_create_cv_document(user_id: str) -> str:
    """Gibt die ID des speziellen 'CV Strukturiert'-Dokuments zurück, erstellt es falls nötig."""
    result = supabase_admin.table("documents").select("id").eq("user_id", user_id).eq("file_name", "__cv_structured__").execute()
    if result.data:
        return result.data[0]["id"]
    doc = supabase_admin.table("documents").insert({
        "user_id":         user_id,
        "file_name":       "__cv_structured__",
        "file_type":       "txt",
        "doc_type":        "cv",
        "storage_path":    "",
        "file_size_bytes": 0,
        "status":          "ready",
        "metadata":        {"source": "cv_structured"},
    }).execute()
    return doc.data[0]["id"]


def _vectorize_cv_entry(entry: dict, user_id: str, document_id: str) -> str | None:
    """Erstellt/aktualisiert den Chunk für einen CV-Eintrag. Gibt die chunk_id zurück."""
    date_range = f"{entry['date_from']}–{entry['date_to']}"
    parts = [date_range, entry["position"]]
    if entry.get("company"):
        parts.append(entry["company"])
    if entry.get("location"):
        parts.append(entry["location"])
    header = " | ".join(parts)
    text = header
    if entry.get("description"):
        text += f"\n{entry['description']}"

    embedding = generate_embedding(text)

    existing_chunk_id = entry.get("chunk_id")
    if existing_chunk_id:
        supabase_admin.table("document_chunks").update({
            "content":   text,
            "embedding": embedding,
            "metadata":  {"doc_type": "cv", "source": "cv_structured"},
        }).eq("id", existing_chunk_id).execute()
        return existing_chunk_id
    else:
        existing_count = supabase_admin.table("document_chunks").select("chunk_index").eq("document_id", document_id).execute()
        chunk_index = len(existing_count.data)
        result = supabase_admin.table("document_chunks").insert({
            "document_id": document_id,
            "user_id":     user_id,
            "chunk_index": chunk_index,
            "content":     text,
            "embedding":   embedding,
            "token_count": len(text.split()),
            "metadata":    {"doc_type": "cv", "source": "cv_structured"},
        }).execute()
        return result.data[0]["id"]


class CvEntryModel(BaseModel):
    id:          str | None = None
    date_from:   str
    date_to:     str
    position:    str
    company:     str = ""
    location:    str = ""
    description: str = ""
    sort_order:  int = 0


@app.get("/api/cv/entries")
async def get_cv_entries(user=Depends(require_auth)):
    """Gibt alle CV-Einträge des Users sortiert zurück."""
    result = supabase_admin.table("cv_entries").select("*").eq("user_id", user.id).order("sort_order").execute()
    return {"entries": result.data}


@app.post("/api/cv/entries")
async def save_cv_entries(entries: list[CvEntryModel], user=Depends(require_auth)):
    """Speichert alle CV-Einträge (upsert). Vektorisiert geänderte/neue Einträge."""
    document_id = _get_or_create_cv_document(user.id)

    saved = []
    for i, entry in enumerate(entries):
        entry.sort_order = i
        data = entry.model_dump(exclude={"id"})
        data["user_id"] = user.id

        if entry.id:
            existing = supabase_admin.table("cv_entries").select("*").eq("id", entry.id).eq("user_id", user.id).execute()
            if not existing.data:
                continue
            data["chunk_id"] = existing.data[0].get("chunk_id")
            data["updated_at"] = "now()"
            chunk_id = _vectorize_cv_entry({**data, "chunk_id": data["chunk_id"]}, user.id, document_id)
            data["chunk_id"] = chunk_id
            result = supabase_admin.table("cv_entries").update(data).eq("id", entry.id).execute()
            saved.append(result.data[0])
        else:
            chunk_id = _vectorize_cv_entry(data, user.id, document_id)
            data["chunk_id"] = chunk_id
            result = supabase_admin.table("cv_entries").insert(data).execute()
            saved.append(result.data[0])

    return {"ok": True, "entries": saved}


@app.delete("/api/cv/entries/{entry_id}")
async def delete_cv_entry(entry_id: str, user=Depends(require_auth)):
    """Löscht einen CV-Eintrag und seinen zugehörigen Chunk."""
    existing = supabase_admin.table("cv_entries").select("chunk_id").eq("id", entry_id).eq("user_id", user.id).execute()
    if not existing.data:
        raise HTTPException(status_code=404, detail="Eintrag nicht gefunden")

    chunk_id = existing.data[0].get("chunk_id")
    if chunk_id:
        supabase_admin.table("document_chunks").delete().eq("id", chunk_id).execute()

    supabase_admin.table("cv_entries").delete().eq("id", entry_id).execute()
    return {"ok": True}


# ── CV EXTRAS (Skills, Sprachen, Hobbys, Engagement) ──────────────────────────

SECTION_LABELS = {
    "skills":     "Kenntnisse & Skills",
    "languages":  "Sprachkenntnisse",
    "hobbies":    "Hobbys & Interessen",
    "engagement": "Engagement & Ehrenamt",
}

def _format_extras_text(section: str, data: list) -> str:
    label = SECTION_LABELS.get(section, section)
    if section == "skills":
        items = ", ".join(f"{i['name']} ({i.get('level','')})" if i.get('level') else i['name'] for i in data if i.get('name'))
    elif section == "languages":
        items = ", ".join(f"{i['language']} ({i.get('level','')})" if i.get('level') else i['language'] for i in data if i.get('language'))
    elif section == "hobbies":
        items = ", ".join(i['name'] for i in data if i.get('name'))
    elif section == "engagement":
        parts = []
        for i in data:
            if not i.get('description'): continue
            time = f"{i.get('from','')}" + (f"–{i['to']}" if i.get('to') else "")
            parts.append(f"{i['description']}" + (f" ({time})" if time.strip("–") else ""))
        items = "; ".join(parts)
    else:
        items = str(data)
    return f"{label}: {items}"


def _vectorize_cv_extra(section: str, data: list, user_id: str, document_id: str, existing_chunk_id: str | None) -> str | None:
    if not data:
        return existing_chunk_id
    text      = _format_extras_text(section, data)
    embedding = generate_embedding(text)
    if existing_chunk_id:
        supabase_admin.table("document_chunks").update({
            "content": text, "embedding": embedding,
            "metadata": {"doc_type": "cv", "source": f"cv_{section}"},
        }).eq("id", existing_chunk_id).execute()
        return existing_chunk_id
    count = supabase_admin.table("document_chunks").select("chunk_index").eq("document_id", document_id).execute()
    result = supabase_admin.table("document_chunks").insert({
        "document_id": document_id, "user_id": user_id,
        "chunk_index": len(count.data), "content": text, "embedding": embedding,
        "token_count": len(text.split()),
        "metadata": {"doc_type": "cv", "source": f"cv_{section}"},
    }).execute()
    return result.data[0]["id"]


@app.get("/api/cv/extras")
async def get_cv_extras(user=Depends(require_auth)):
    result = supabase_admin.table("cv_extras").select("*").eq("user_id", user.id).execute()
    return {row["section"]: row["data"] for row in (result.data or [])}


class CvExtrasRequest(BaseModel):
    section: str
    data:    list


@app.post("/api/cv/extras")
async def save_cv_extras(req: CvExtrasRequest, user=Depends(require_auth)):
    if req.section not in SECTION_LABELS:
        raise HTTPException(status_code=400, detail="Ungültiger Abschnitt")
    document_id = _get_or_create_cv_document(user.id)
    existing    = supabase_admin.table("cv_extras").select("*").eq("user_id", user.id).eq("section", req.section).execute()
    chunk_id    = existing.data[0].get("chunk_id") if existing.data else None
    new_chunk   = _vectorize_cv_extra(req.section, req.data, user.id, document_id, chunk_id)
    payload     = {"user_id": user.id, "section": req.section, "data": req.data, "chunk_id": new_chunk, "updated_at": "now()"}
    if existing.data:
        supabase_admin.table("cv_extras").update(payload).eq("user_id", user.id).eq("section", req.section).execute()
    else:
        supabase_admin.table("cv_extras").insert(payload).execute()
    return {"ok": True}


@app.get("/api/billing/status")
async def billing_status(user=Depends(require_auth)):
    """Gibt den aktuellen Subscription-Status und Verbrauch zurück."""
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    profile = supabase_admin.table("profiles").select(
        "subscription_status, subscription_plan, monthly_message_count, "
        "billing_period_start, current_period_end, paddle_subscription_id"
    ).eq("id", user.id).single().execute().data

    if not profile:
        return JSONResponse({"error": "Profil nicht gefunden"}, status_code=404)

    plan  = profile.get("subscription_plan") or "none"
    limit = PLAN_LIMITS.get(plan, 0)
    used  = profile.get("monthly_message_count", 0)

    return {
        "ok":                  True,
        "status":              profile.get("subscription_status", "inactive"),
        "plan":                plan,
        "monthly_limit":       limit,
        "messages_used":       used,
        "messages_remaining":  max(0, limit - used),
        "overage_price":       PLAN_OVERAGE_PRICE.get(plan, 0.05),
        "current_period_end":  profile.get("current_period_end"),
        "has_subscription":    profile.get("paddle_subscription_id") is not None,
    }


@app.post("/api/billing/portal")
async def billing_portal(user=Depends(require_auth)):
    """
    Erstellt einen Paddle Customer Portal Link für den aktuellen User.
    Nur möglich wenn ein aktives Abo existiert.
    """
    if not supabase_admin or not PADDLE_API_KEY:
        return JSONResponse({"error": "Billing nicht konfiguriert"}, status_code=503)

    profile = supabase_admin.table("profiles").select(
        "paddle_customer_id, paddle_subscription_id"
    ).eq("id", user.id).single().execute().data

    if not profile or not profile.get("paddle_customer_id"):
        return JSONResponse({"error": "Kein Paddle-Konto gefunden"}, status_code=404)

    # Customer Portal Session erstellen
    result = _paddle_api("POST", "/customers/portal-sessions", {
        "customer_id": profile["paddle_customer_id"],
    })

    portal_url = result.get("data", {}).get("urls", {}).get("general", {}).get("overview")
    if not portal_url:
        return JSONResponse({"error": "Portal-URL konnte nicht erstellt werden"}, status_code=500)

    return {"ok": True, "portal_url": portal_url}


@app.get("/pricing", response_class=HTMLResponse)
async def pricing_page():
    """Preisseite mit Paddle Checkout — injiziert Client-Token + Price IDs."""
    with open(os.path.join(BASE_DIR, "pricing.html"), encoding="utf-8") as f:
        html = f.read()
    # Platzhalter mit echten Werten aus .env ersetzen
    html = html.replace("{{PADDLE_ENV}}", PADDLE_ENVIRONMENT)
    html = html.replace("{{PADDLE_CLIENT_TOKEN}}", PADDLE_CLIENT_TOKEN)
    html = html.replace("{{PRICE_BASIC_MONTHLY}}", PADDLE_PRICE_BASIC_MO)
    html = html.replace("{{PRICE_BASIC_YEARLY}}",  PADDLE_PRICE_BASIC_YR)
    html = html.replace("{{PRICE_PRO_MONTHLY}}",   PADDLE_PRICE_PRO_MO)
    html = html.replace("{{PRICE_PRO_YEARLY}}",    PADDLE_PRICE_PRO_YR)
    return html


# ══════════════════════════════════════════════════════════════════════════════
# CHAT TOKEN SYSTEM (personalisierte Recruiter-Links)
# ══════════════════════════════════════════════════════════════════════════════

class TokenCreate(BaseModel):
    recruiter_name:  str
    recruiter_email: str
    expires_days:    int = 30


@app.post("/api/tokens")
async def create_chat_token(body: TokenCreate, user=Depends(require_auth)):
    """Erstellt einen personalisierten Chat-Token für einen bestimmten Recruiter."""
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    from datetime import timedelta
    expires_at = (datetime.now(timezone.utc) + timedelta(days=body.expires_days)).isoformat()

    result = supabase_admin.table("chat_tokens").insert({
        "user_id":         user.id,
        "recruiter_name":  body.recruiter_name.strip(),
        "recruiter_email": body.recruiter_email.strip().lower(),
        "expires_at":      expires_at,
        "is_active":       True,
    }).execute()

    if not result.data:
        return JSONResponse({"error": "Token konnte nicht erstellt werden"}, status_code=500)

    token_row = result.data[0]
    profile = supabase_admin.table("profiles").select("username").eq(
        "id", user.id
    ).single().execute().data
    username = profile["username"] if profile else ""

    token_row["chat_url"] = f"{APP_URL}/chat/{username}?token={token_row['token']}"
    return {"ok": True, "token": token_row}


@app.get("/api/tokens")
async def list_chat_tokens(user=Depends(require_auth)):
    """Gibt alle Chat-Tokens des aktuellen Users zurück."""
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    profile = supabase_admin.table("profiles").select("username").eq(
        "id", user.id
    ).single().execute().data
    username = profile["username"] if profile else ""

    result = supabase_admin.table("chat_tokens").select("*").eq(
        "user_id", user.id
    ).order("created_at", desc=True).execute()

    tokens = result.data or []
    for t in tokens:
        t["chat_url"] = f"{APP_URL}/chat/{username}?token={t['token']}"
    return {"ok": True, "tokens": tokens}


@app.delete("/api/tokens/{token_id}")
async def delete_chat_token(token_id: str, user=Depends(require_auth)):
    """Deaktiviert (löscht) einen Chat-Token."""
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    result = supabase_admin.table("chat_tokens").delete().eq(
        "id", token_id
    ).eq("user_id", user.id).execute()

    return {"ok": True}


@app.get("/api/tokens/{token}/qr")
async def get_token_qr(token: str, user=Depends(require_auth)):
    """Generiert ein QR-Code-PNG für einen personalisierten Chat-Token."""
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)
    if not QR_SUPPORT:
        return JSONResponse({"error": "qrcode nicht installiert"}, status_code=503)

    row = supabase_admin.table("chat_tokens").select("token, user_id").eq(
        "token", token
    ).eq("user_id", user.id).single().execute().data

    if not row:
        raise HTTPException(status_code=404, detail="Token nicht gefunden")

    profile = supabase_admin.table("profiles").select("username").eq(
        "id", user.id
    ).single().execute().data
    username = profile["username"] if profile else ""

    url = f"{APP_URL}/chat/{username}?token={token}"
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H, box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#07080f", back_color="#ffffff")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png", headers={
        "Content-Disposition": f'attachment; filename="token-{token[:8]}.png"'
    })


class TokenSendEmail(BaseModel):
    company:  str
    position: str


@app.post("/api/tokens/{token_id}/send-email")
async def send_token_email(token_id: str, body: TokenSendEmail, user=Depends(require_auth)):
    """Schickt dem Recruiter eine personalisierte Mail mit Link + QR-Code."""
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)
    if not RESEND_AVAILABLE or not RESEND_API_KEY:
        return JSONResponse({"error": "E-Mail nicht konfiguriert (Resend)"}, status_code=503)

    # Token + Profil laden
    row = supabase_admin.table("chat_tokens").select(
        "token, recruiter_name, recruiter_email, expires_at, is_active"
    ).eq("id", token_id).eq("user_id", user.id).single().execute().data
    if not row:
        raise HTTPException(status_code=404, detail="Token nicht gefunden")

    profile = supabase_admin.table("profiles").select(
        "username, full_name"
    ).eq("id", user.id).single().execute().data
    username    = profile["username"] if profile else ""
    sender_name = profile["full_name"] if profile else "Ich"

    chat_url = f"{APP_URL}/chat/{username}?token={row['token']}"
    recruiter = row["recruiter_name"]
    company   = body.company.strip()
    position  = body.position.strip()

    # QR-Code als base64 für Inline-Bild
    qr_b64 = ""
    if QR_SUPPORT:
        qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H, box_size=7, border=2)
        qr.add_data(chat_url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#07080f", back_color="#ffffff")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        import base64
        qr_b64 = base64.b64encode(buf.getvalue()).decode()

    qr_img_html = (
        f'<img src="data:image/png;base64,{qr_b64}" '
        f'width="180" style="display:block;margin:24px auto;border-radius:12px;" alt="QR Code"/>'
        if qr_b64 else ""
    )

    subject = f"Dein persönlicher Chatbot-Link – {position} bei {company}"

    html = f"""
<!DOCTYPE html>
<html lang="de">
<head><meta charset="UTF-8"/></head>
<body style="margin:0;padding:0;background:#f4f4f5;font-family:'Helvetica Neue',Arial,sans-serif;">
  <table width="100%" cellpadding="0" cellspacing="0" style="background:#f4f4f5;padding:40px 0;">
    <tr><td align="center">
      <table width="560" cellpadding="0" cellspacing="0" style="background:#ffffff;border-radius:16px;overflow:hidden;box-shadow:0 4px 24px rgba(0,0,0,0.08);">

        <!-- Header -->
        <tr><td style="background:#07080f;padding:32px 40px;">
          <p style="margin:0;font-size:22px;font-weight:700;color:#ffffff;">
            Schön, dich kennengelernt zu haben! 👋
          </p>
          <p style="margin:8px 0 0;font-size:14px;color:rgba(255,255,255,0.5);">
            {position} · {company}
          </p>
        </td></tr>

        <!-- Body -->
        <tr><td style="padding:36px 40px;">
          <p style="margin:0 0 16px;font-size:16px;color:#1a1a2e;">
            Hallo {recruiter},
          </p>
          <p style="margin:0 0 16px;font-size:15px;color:#374151;line-height:1.65;">
            vielen Dank für das tolle Gespräch! Es hat mich gefreut, mehr über <strong>{company}</strong>
            zu erfahren und meine Ideen für die Stelle <strong>{position}</strong> mit dir zu teilen.
          </p>
          <p style="margin:0 0 24px;font-size:15px;color:#374151;line-height:1.65;">
            Wie besprochen habe ich einen persönlichen Chatbot-Link für dich erstellt — mein KI-Assistent
            beantwortet dir alle Fragen zu meinem Werdegang, meinen Fähigkeiten und meiner Motivation
            für diese Position:
          </p>

          <!-- CTA Button -->
          <table cellpadding="0" cellspacing="0" style="margin:0 auto 8px;">
            <tr><td style="background:#f97316;border-radius:10px;padding:14px 32px;">
              <a href="{chat_url}" style="color:#ffffff;text-decoration:none;font-size:15px;font-weight:700;">
                Chatbot öffnen →
              </a>
            </td></tr>
          </table>

          <!-- QR Code -->
          {qr_img_html}
          <p style="text-align:center;font-size:12px;color:#9ca3af;margin:0 0 24px;">
            QR-Code scannen oder Link oben anklicken
          </p>

          <p style="margin:0;font-size:13px;color:#9ca3af;border-top:1px solid #f3f4f6;padding-top:20px;">
            Dieser Link ist für dich persönlich erstellt und 30 Tage gültig.
            Ich freue mich auf deine Rückmeldung!
          </p>
        </td></tr>

        <!-- Footer -->
        <tr><td style="background:#f9fafb;padding:20px 40px;border-top:1px solid #f3f4f6;">
          <p style="margin:0;font-size:13px;color:#6b7280;">
            Viele Grüße,<br/>
            <strong style="color:#1a1a2e;">{sender_name}</strong>
          </p>
        </td></tr>

      </table>
    </td></tr>
  </table>
</body>
</html>"""

    resend_lib.api_key = RESEND_API_KEY
    resend_lib.Emails.send({
        "from":    RESEND_FROM,
        "to":      row["recruiter_email"],
        "subject": subject,
        "html":    html,
    })

    # Tracking: E-Mail-Versand + Firma/Stelle am Token speichern
    supabase_admin.table("chat_tokens").update({
        "email_sent_at": datetime.now(timezone.utc).isoformat(),
        "company":       company,
        "position":      position,
    }).eq("id", token_id).execute()

    return {"ok": True, "sent_to": row["recruiter_email"]}


# ── Token verlängern ──────────────────────────────────────────────────────────

class TokenExtend(BaseModel):
    expires_days: int  # Anzahl Tage ab heute


@app.patch("/api/tokens/{token_id}/extend")
async def extend_chat_token(token_id: str, body: TokenExtend, user=Depends(require_auth)):
    """Verlängert die Gültigkeit eines Tokens um X Tage ab heute."""
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)
    if body.expires_days < 1 or body.expires_days > 730:
        return JSONResponse({"error": "Ungültige Anzahl Tage (1–730)"}, status_code=400)

    from datetime import timedelta
    new_expires = (datetime.now(timezone.utc) + timedelta(days=body.expires_days)).isoformat()

    result = supabase_admin.table("chat_tokens").update({
        "expires_at": new_expires,
        "is_active":  True,          # reaktiviert auch abgelaufene Tokens
        "deactivated_at": None,
    }).eq("id", token_id).eq("user_id", user.id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Token nicht gefunden")

    return {"ok": True, "expires_at": new_expires}


# ── Token deaktivieren + Benachrichtigungsmail ────────────────────────────────

@app.post("/api/tokens/{token_id}/deactivate")
async def deactivate_chat_token(token_id: str, user=Depends(require_auth)):
    """
    Deaktiviert einen Token sofort und schickt dem Recruiter eine Benachrichtigung.
    Das Mail-Template richtet sich danach ob vorher bereits eine persönliche Mail
    gesendet wurde (email_sent_at gesetzt) oder nicht.
    """
    if not supabase_admin:
        return JSONResponse({"error": "Server nicht konfiguriert"}, status_code=503)

    row = supabase_admin.table("chat_tokens").select(
        "token, recruiter_name, recruiter_email, email_sent_at, company, position, is_active"
    ).eq("id", token_id).eq("user_id", user.id).single().execute().data
    if not row:
        raise HTTPException(status_code=404, detail="Token nicht gefunden")

    now = datetime.now(timezone.utc).isoformat()

    # Token deaktivieren
    supabase_admin.table("chat_tokens").update({
        "is_active":      False,
        "deactivated_at": now,
    }).eq("id", token_id).execute()

    # Benachrichtigungsmail senden (falls Resend konfiguriert)
    email_sent = False
    if RESEND_AVAILABLE and RESEND_API_KEY and row.get("recruiter_email"):
        profile = supabase_admin.table("profiles").select(
            "full_name"
        ).eq("id", user.id).single().execute().data
        sender_name = profile["full_name"] if profile else "Ich"

        had_personal_contact = bool(row.get("email_sent_at"))
        recruiter  = row["recruiter_name"]
        company    = row.get("company") or ""
        position   = row.get("position") or ""

        if had_personal_contact:
            # Situation A: persönlicher Kontakt — du-Anrede, Bezug auf Gespräch + Stelle
            subject = f"Kurze Rückmeldung – {position} bei {company}" if position and company \
                      else "Kurze Rückmeldung bezüglich meiner Bewerbung"
            context_line = (
                f'bezüglich der Stelle <strong>{position}</strong> bei <strong>{company}</strong> '
                if position and company else "zu meiner Bewerbung "
            )
            html = f"""<!DOCTYPE html>
<html lang="de"><head><meta charset="UTF-8"/></head>
<body style="margin:0;padding:0;background:#f4f4f5;font-family:'Helvetica Neue',Arial,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#f4f4f5;padding:40px 0;">
<tr><td align="center">
<table width="560" cellpadding="0" cellspacing="0" style="background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 24px rgba(0,0,0,0.08);">
  <tr><td style="background:#07080f;padding:28px 40px;">
    <p style="margin:0;font-size:20px;font-weight:700;color:#fff;">Kurze Rückmeldung 📩</p>
    {f'<p style="margin:6px 0 0;font-size:13px;color:rgba(255,255,255,0.45);">{position} · {company}</p>' if position and company else ''}
  </td></tr>
  <tr><td style="padding:34px 40px;">
    <p style="margin:0 0 16px;font-size:16px;color:#1a1a2e;">Hallo {recruiter},</p>
    <p style="margin:0 0 16px;font-size:15px;color:#374151;line-height:1.7;">
      vielen Dank nochmals für unser nettes Gespräch und dein Interesse {context_line}—
      es hat mich sehr gefreut, dich kennenzulernen!
    </p>
    <p style="margin:0 0 16px;font-size:15px;color:#374151;line-height:1.7;">
      Ich möchte dich kurz und ehrlich informieren: Ich habe mich inzwischen für eine andere
      berufliche Möglichkeit entschieden. Dein persönlicher Chatbot-Link ist daher ab sofort
      nicht mehr aktiv.
    </p>
    <p style="margin:0 0 0;font-size:15px;color:#374151;line-height:1.7;">
      Es war schön, dich kennenzulernen — ich wünsche dir und deinem Team weiterhin viel Erfolg! 🙌
    </p>
    <p style="margin:28px 0 0;font-size:13px;color:#9ca3af;border-top:1px solid #f3f4f6;padding-top:20px;">
      Viele Grüße,<br/><strong style="color:#1a1a2e;">{sender_name}</strong>
    </p>
  </td></tr>
</table>
</td></tr>
</table>
</body></html>"""
        else:
            # Situation B: kein persönlicher Kontakt — Sie-Anrede, formeller Ton
            subject = "Information zu Ihrem persönlichen Chatbot-Link"
            html = f"""<!DOCTYPE html>
<html lang="de"><head><meta charset="UTF-8"/></head>
<body style="margin:0;padding:0;background:#f4f4f5;font-family:'Helvetica Neue',Arial,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#f4f4f5;padding:40px 0;">
<tr><td align="center">
<table width="560" cellpadding="0" cellspacing="0" style="background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 24px rgba(0,0,0,0.08);">
  <tr><td style="background:#07080f;padding:28px 40px;">
    <p style="margin:0;font-size:20px;font-weight:700;color:#fff;">Information zu Ihrem Link 📩</p>
  </td></tr>
  <tr><td style="padding:34px 40px;">
    <p style="margin:0 0 16px;font-size:16px;color:#1a1a2e;">Sehr geehrte/r {recruiter},</p>
    <p style="margin:0 0 16px;font-size:15px;color:#374151;line-height:1.7;">
      vielen Dank für Ihr Interesse an meinem Profil.
    </p>
    <p style="margin:0 0 16px;font-size:15px;color:#374151;line-height:1.7;">
      Ich möchte Sie darüber informieren, dass ich mich inzwischen für eine andere berufliche
      Möglichkeit entschieden habe. Ihr persönlicher Chatbot-Link ist daher ab sofort
      nicht mehr aktiv.
    </p>
    <p style="margin:0;font-size:15px;color:#374151;line-height:1.7;">
      Ich danke Ihnen für Ihr Verständnis und wünsche Ihnen weiterhin viel Erfolg.
    </p>
    <p style="margin:28px 0 0;font-size:13px;color:#9ca3af;border-top:1px solid #f3f4f6;padding-top:20px;">
      Mit freundlichen Grüßen,<br/><strong style="color:#1a1a2e;">{sender_name}</strong>
    </p>
  </td></tr>
</table>
</td></tr>
</table>
</body></html>"""

        resend_lib.api_key = RESEND_API_KEY
        resend_lib.Emails.send({
            "from":    RESEND_FROM,
            "to":      row["recruiter_email"],
            "subject": subject,
            "html":    html,
        })
        email_sent = True

    return {"ok": True, "email_sent": email_sent}


# ── Token-Validierung für öffentliche Chat-Seite ──────────────────────────────

async def _validate_and_use_token(token_str: str, profile_id: str) -> dict | None:
    """Prüft einen Chat-Token und erhöht use_count. Gibt Token-Row zurück oder None."""
    if not supabase_admin or not token_str:
        return None
    now = datetime.now(timezone.utc).isoformat()
    row = supabase_admin.table("chat_tokens").select(
        "id, recruiter_name, recruiter_email, expires_at, is_active, use_count"
    ).eq("token", token_str).eq("user_id", profile_id).eq("is_active", True).execute()

    if not row.data:
        return None

    t = row.data[0]
    if t["expires_at"] < now:
        return None

    supabase_admin.table("chat_tokens").update({
        "use_count":    t["use_count"] + 1,
        "last_used_at": now,
    }).eq("id", t["id"]).execute()

    return t


# ══════════════════════════════════════════════════════════════════════════════
# SERVER START
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "═" * 55)
    print("  CV Chatbot SaaS — v2.1")
    print("═" * 55)
    print(f"  Supabase URL:    {SUPABASE_URL or '❌ nicht gesetzt'}")
    print(f"  Mistral API:     {'✅ aktiv' if MISTRAL_API_KEY else '❌ nicht gesetzt'}")
    print(f"  Embeddings:      {EMBED_MODEL} ({EMBED_DIM} dims)")
    print(f"  PDF Support:     {'✅' if PDF_SUPPORT else '❌ pip install pypdf'}")
    print(f"  DOCX Support:    {'✅' if DOCX_SUPPORT else '❌ pip install python-docx'}")
    print(f"  Supabase Client: {'✅' if supabase else '❌ pip install supabase'}")
    print(f"  Paddle:          {'✅ ' + PADDLE_ENVIRONMENT if PADDLE_API_KEY else '⚠️  nicht konfiguriert'}")
    print(f"  Paddle Webhook:  {'✅ Secret gesetzt' if PADDLE_WEBHOOK_SECRET else '⚠️  kein Webhook-Secret'}")
    print("═" * 55 + "\n")

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
