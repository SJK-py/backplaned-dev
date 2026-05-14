"""bp_router.api.files — Upload and download ProxyFiles."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import AsyncIterator, Optional

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import RedirectResponse, StreamingResponse

from bp_router.filename_utils import (
    _FILENAME_REJECT,
    safe_filename_for_header,
)

from bp_router.db import queries
from bp_router.security.jwt import SessionPrincipal, require_authenticated
from bp_router.storage.base import FileMeta
from bp_router.upload_utils import UploadTooLarge, hash_with_size_cap

router = APIRouter()


def _now() -> datetime:
    return datetime.now(timezone.utc)


@router.post("", status_code=201)
async def upload(
    file: UploadFile,
    request: Request,
    session_id: Optional[str] = Query(default=None),
    task_id: Optional[str] = Query(default=None),
    principal: SessionPrincipal = Depends(require_authenticated),
) -> dict[str, str]:
    """Stream-upload a file. Content-addressed by sha256.

    Pass 1 hashes + size-checks while reading. Pass 2 rewinds and
    streams to the backend without accumulating in memory. The size
    cap is enforced mid-stream so a malicious / runaway client can't
    spool gigabytes into RAM before being rejected.
    """
    state = request.app.state.bp
    settings = state.settings
    file_store = state.file_store

    # Reject malformed filenames before reading any bytes — saves the
    # uploader's bandwidth on a request that would 400 anyway.
    if file.filename and _FILENAME_REJECT.search(file.filename):
        raise HTTPException(
            status_code=400,
            detail="filename contains control characters or quotes",
        )

    # Pass 1: hash + size with mid-stream cap.
    try:
        sha256, size = await hash_with_size_cap(
            file, max_bytes=settings.max_upload_bytes
        )
    except UploadTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc

    if size == 0:
        raise HTTPException(status_code=400, detail="empty upload")

    mime_type = file.content_type or None

    # Pass 2: rewind and stream to the backend without buffering. The
    # underlying `SpooledTemporaryFile` (FastAPI's UploadFile backing)
    # handles the seek + reread cleanly.
    await file.seek(0)

    async def _src() -> AsyncIterator[bytes]:
        while True:
            chunk = await file.read(64 * 1024)
            if not chunk:
                break
            yield chunk

    storage_url = await file_store.put(
        sha256,
        _src(),
        FileMeta(
            sha256=sha256,
            byte_size=size,
            mime_type=mime_type,
            original_filename=file.filename,
        ),
    )

    expires_at = _now() + timedelta(seconds=settings.file_default_ttl_s)
    async with state.db_pool.acquire() as conn:
        scope = queries.Scope.user(conn, principal.user_id)
        # Validate session_id / task_id ownership BEFORE insert
        # (review item review4-L1). The `files` table FKs check
        # row existence but NOT same-user_id, so a user with a
        # valid session could otherwise upload a file pinned to
        # ANOTHER user's session_id / task_id. The file's own
        # `user_id` stays the uploader (download remains user-
        # scoped), but admin queries that JOIN files.session_id
        # against sessions.user_id would see inconsistent rows,
        # and the `_gc_admin_test_sessions` `NOT EXISTS` filter
        # could be defeated by a foreign-user file pinned to an
        # admin-test session.
        if session_id is not None:
            if await scope.get_session(session_id) is None:
                raise HTTPException(
                    status_code=404,
                    detail="session_id not found in caller's tree",
                )
        if task_id is not None:
            if await scope.get_task(task_id) is None:
                raise HTTPException(
                    status_code=404,
                    detail="task_id not found in caller's tree",
                )
        row = await scope.insert_file(
            sha256=sha256,
            session_id=session_id,
            task_id=task_id,
            byte_size=size,
            mime_type=mime_type,
            storage_url=storage_url,
            original_filename=file.filename,
            expires_at=expires_at,
        )

    return {
        "file_id": row.file_id,
        "sha256": row.sha256,
        "byte_size": str(row.byte_size),
        "path": f"/v1/files/{row.file_id}",
        "protocol": "router-proxy",
    }


@router.get("/{file_id}")
async def download(
    file_id: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_authenticated),
):  # type: ignore[no-untyped-def]
    """Stream a file or 302 to its presigned URL."""
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        row = await queries.Scope.user(conn, principal.user_id).get_file(file_id)
    if row is None:
        raise HTTPException(status_code=404, detail="file not found")

    file_store = state.file_store

    # Prefer presigned URL when the backend supports it.
    presigned = await file_store.presigned_url(row.sha256, ttl_s=300)
    if presigned:
        return RedirectResponse(presigned, status_code=302)

    headers = {}
    # Always force `attachment` disposition — even when the file has
    # no stored filename — so a malicious upload (e.g. `text/html`
    # pretending to be an avatar) can't be opened inline and
    # exfiltrate via DOM access. Combined with `nosniff` below, this
    # closes the browser-renders-uploaded-content XSS vector
    # (review item M7).
    if row.original_filename:
        headers["Content-Disposition"] = safe_filename_for_header(
            row.original_filename
        )
    else:
        headers["Content-Disposition"] = "attachment"
    # Defence in depth: tell the browser not to sniff for HTML/JS in
    # the byte stream. Without this, a `Content-Type: image/png` body
    # whose first bytes look like `<html>` would still be rendered as
    # HTML by older browsers.
    headers["X-Content-Type-Options"] = "nosniff"
    headers["Content-Length"] = str(row.byte_size)
    media_type = _safe_response_mime(row.mime_type)

    stream = await file_store.open(row.sha256)
    return StreamingResponse(stream, media_type=media_type, headers=headers)


# Allowlist of mime types we're willing to echo back on download.
# Anything outside this set gets downgraded to
# `application/octet-stream` so a malicious uploader can't trick the
# browser into rendering arbitrary content inline. The DB row keeps
# the original `mime_type` for honesty (operators querying metadata
# see what was uploaded); the wire response is sanitised
# (review item M7).
_SAFE_RESPONSE_MIME_TYPES = frozenset(
    {
        "application/pdf",
        "application/json",
        "application/octet-stream",
        "application/zip",
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "text/plain",
        "text/csv",
        "audio/mpeg",
        "audio/wav",
        "audio/ogg",
        "video/mp4",
        "video/webm",
    }
)


def _safe_response_mime(mime_type: Optional[str]) -> str:
    """Return `mime_type` if it's on the allowlist, else
    `application/octet-stream`. Strips parameters (e.g.
    `text/html; charset=utf-8` → `text/html`) before checking."""
    if not mime_type:
        return "application/octet-stream"
    base = mime_type.split(";", 1)[0].strip().lower()
    if base in _SAFE_RESPONSE_MIME_TYPES:
        return base
    return "application/octet-stream"
