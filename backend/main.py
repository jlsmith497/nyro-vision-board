from __future__ import annotations

import hmac
import json
import os
import re
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage
from pydantic import BaseModel, Field

BUCKET_NAME = os.environ.get("NYRO_BUCKET", "nyro-vision-board-gen-lang-client-0292783525").strip()
EDIT_PASSCODE = os.environ.get("NYRO_EDIT_PASSCODE", "").strip()
STATE_BLOB = "state.json"
MEDIA_PREFIX = "uploads/"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_UPLOADED_ITEMS = 250
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("NYRO_ALLOWED_ORIGINS", "https://jlsmith497.github.io").split(",")
    if o.strip()
]

app = FastAPI(title="Nyro Vision Board API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Nyro-Passcode"],
    max_age=3600,
)

_storage_client: storage.Client | None = None
_rate_hits: dict[str, deque[float]] = defaultdict(deque)
_auth_fails: dict[str, deque[float]] = defaultdict(deque)


def _client() -> storage.Client:
    global _storage_client
    if _storage_client is None:
        _storage_client = storage.Client()
    return _storage_client


def _bucket() -> storage.Bucket:
    return _client().bucket(BUCKET_NAME)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate(bucket_map: dict[str, deque[float]], key: str, limit: int, window_sec: float) -> None:
    now = time.monotonic()
    q = bucket_map[key]
    while q and (now - q[0]) > window_sec:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(status_code=429, detail="Too many requests; wait a moment and try again.")
    q.append(now)


def _require_passcode(request: Request, x_nyro_passcode: str | None) -> None:
    if not EDIT_PASSCODE:
        raise HTTPException(status_code=503, detail="Partner passcode is not configured on the server.")
    ip = _client_ip(request)
    _check_rate(_rate_hits, f"w:{ip}", limit=60, window_sec=60.0)
    supplied = (x_nyro_passcode or "").strip()
    if not supplied or not hmac.compare_digest(supplied, EDIT_PASSCODE):
        _check_rate(_auth_fails, f"f:{ip}", limit=12, window_sec=60.0)
        raise HTTPException(status_code=401, detail="Invalid partner passcode.")


def _default_state() -> dict[str, Any]:
    return {
        "version": 1,
        "updatedAt": None,
        "statusOverrides": {},
        "notesOverrides": {},
        "comments": {},
        "uploadedItems": [],
    }


def _read_state() -> tuple[dict[str, Any], int | None]:
    blob = _bucket().blob(STATE_BLOB)
    try:
        raw = blob.download_as_text(encoding="utf-8")
        gen = blob.generation
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return _default_state(), gen
        state = _default_state()
        for k in ("statusOverrides", "notesOverrides", "comments"):
            if isinstance(parsed.get(k), dict):
                state[k] = parsed[k]
        if isinstance(parsed.get("uploadedItems"), list):
            state["uploadedItems"] = parsed["uploadedItems"]
        state["updatedAt"] = parsed.get("updatedAt")
        state["version"] = int(parsed.get("version") or 1)
        return state, gen
    except NotFound:
        return _default_state(), 0


def _mutate_state(mutator) -> dict[str, Any]:
    blob = _bucket().blob(STATE_BLOB)
    for attempt in range(5):
        state, gen = _read_state()
        mutator(state)
        state["updatedAt"] = datetime.now(timezone.utc).isoformat()
        state["version"] = int(state.get("version") or 0) + 1
        payload = json.dumps(state, ensure_ascii=False, indent=2)
        try:
            blob.upload_from_string(
                payload,
                content_type="application/json; charset=utf-8",
                if_generation_match=gen if gen is not None else 0,
            )
            return state
        except PreconditionFailed:
            if attempt == 4:
                raise HTTPException(status_code=409, detail="Concurrent edit conflict; please retry.")
            time.sleep(0.08 * (attempt + 1))
    raise HTTPException(status_code=500, detail="Could not save state.")


def _clean_text(value: str, max_len: int) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())[:max_len]


def _detect_image(data: bytes) -> tuple[str, str] | None:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp", "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif", "image/gif"
    return None


class StatusPayload(BaseModel):
    itemId: str = Field(..., min_length=1, max_length=120)
    status: str = Field(..., pattern=r"^(vision|vault)$")
    author: str = Field(default="Partner", max_length=40)


class NotePayload(BaseModel):
    itemId: str = Field(..., min_length=1, max_length=120)
    title: str | None = Field(default=None, max_length=140)
    why: str | None = Field(default=None, max_length=600)
    author: str = Field(default="Partner", max_length=40)


class CommentPayload(BaseModel):
    itemId: str = Field(..., min_length=1, max_length=120)
    text: str = Field(..., min_length=1, max_length=600)
    author: str = Field(default="Partner", max_length=40)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "nyro-vision-board"}


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    state, _ = _read_state()
    return state


@app.post("/api/auth/verify")
def verify_auth(request: Request, x_nyro_passcode: str | None = Header(default=None)) -> dict[str, Any]:
    _require_passcode(request, x_nyro_passcode)
    return {"ok": True}


@app.post("/api/status")
def set_status(
    payload: StatusPayload,
    request: Request,
    x_nyro_passcode: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_passcode(request, x_nyro_passcode)
    item_id = _clean_text(payload.itemId, 120)

    def _apply(state: dict[str, Any]) -> None:
        state["statusOverrides"][item_id] = payload.status
        for up in state["uploadedItems"]:
            if up.get("id") == item_id:
                up["status"] = payload.status

    return _mutate_state(_apply)


@app.post("/api/note")
def update_note(
    payload: NotePayload,
    request: Request,
    x_nyro_passcode: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_passcode(request, x_nyro_passcode)
    item_id = _clean_text(payload.itemId, 120)
    author = _clean_text(payload.author, 40) or "Partner"
    title = _clean_text(payload.title, 140) if payload.title is not None else None
    why = _clean_text(payload.why, 600) if payload.why is not None else None
    if not title and why is None:
        raise HTTPException(status_code=400, detail="Provide a title or note to update.")

    def _apply(state: dict[str, Any]) -> None:
        entry = dict(state["notesOverrides"].get(item_id) or {})
        if title:
            entry["title"] = title
        if why is not None:
            entry["why"] = why
        entry["editedBy"] = author
        entry["editedAt"] = datetime.now(timezone.utc).isoformat()
        state["notesOverrides"][item_id] = entry
        for up in state["uploadedItems"]:
            if up.get("id") == item_id:
                if title:
                    up["title"] = title
                if why is not None:
                    up["why"] = why

    return _mutate_state(_apply)


@app.post("/api/comment")
def add_comment(
    payload: CommentPayload,
    request: Request,
    x_nyro_passcode: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_passcode(request, x_nyro_passcode)
    item_id = _clean_text(payload.itemId, 120)
    text = _clean_text(payload.text, 600)
    author = _clean_text(payload.author, 40) or "Partner"
    if not text:
        raise HTTPException(status_code=400, detail="Comment cannot be empty.")

    def _apply(state: dict[str, Any]) -> None:
        arr = list(state["comments"].get(item_id) or [])
        arr.append({
            "id": uuid.uuid4().hex[:10],
            "author": author,
            "text": text,
            "createdAt": datetime.now(timezone.utc).isoformat(),
        })
        state["comments"][item_id] = arr[-60:]

    return _mutate_state(_apply)


@app.post("/api/upload")
async def upload_image(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(...),
    why: str = Form(default=""),
    tag: str = Form(default="Partner Input"),
    status: str = Form(default="vision"),
    group: str = Form(default="ui-concept"),
    author: str = Form(default="Partner"),
    x_nyro_passcode: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_passcode(request, x_nyro_passcode)
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 8 MB).")

    detected = _detect_image(raw)
    if not detected:
        raise HTTPException(status_code=400, detail="Only JPG, PNG, WebP, or GIF images are supported.")
    ext, mime = detected

    clean_title = _clean_text(title, 140)
    if not clean_title:
        raise HTTPException(status_code=400, detail="Title is required.")
    clean_why = _clean_text(why, 600) or "Uploaded directly by a Nyro partner."
    clean_tag = _clean_text(tag, 40) or "Partner Input"
    clean_status = "vault" if status == "vault" else "vision"
    clean_group = "nature" if group == "nature" else "ui-concept"
    clean_author = _clean_text(author, 40) or "Partner"

    state_now, _ = _read_state()
    if len(state_now.get("uploadedItems") or []) >= MAX_UPLOADED_ITEMS:
        raise HTTPException(status_code=400, detail="Upload limit reached for this board.")

    file_id = f"up-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    filename = f"{file_id}{ext}"
    media_blob = _bucket().blob(f"{MEDIA_PREFIX}{filename}")
    media_blob.upload_from_string(raw, content_type=mime)

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_item: dict[str, Any] = {
        "id": file_id,
        "type": "image",
        "status": clean_status,
        "group": clean_group,
        "layout": "landscape",
        "title": clean_title,
        "tag": clean_tag,
        "why": clean_why,
        "src": f"/api/media/{filename}",
        "alt": clean_title,
        "addedBy": clean_author,
        "addedDate": today_str,
        "isUploaded": True,
    }

    def _apply(state: dict[str, Any]) -> None:
        state["uploadedItems"].insert(0, new_item)

    return _mutate_state(_apply)


@app.get("/api/media/{filename}")
def get_media(filename: str) -> Response:
    if not re.fullmatch(r"[A-Za-z0-9._-]{3,120}", filename):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    blob = _bucket().blob(f"{MEDIA_PREFIX}{filename}")
    try:
        data = blob.download_as_bytes()
        mime = blob.content_type or "application/octet-stream"
    except NotFound:
        raise HTTPException(status_code=404, detail="Image not found.")
    return Response(
        content=data,
        media_type=mime,
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )
