"""bp_admin.pages.users — Users management page (phase 3).

Mounts under `/admin/users`. Handlers wrap the upstream
`/v1/admin/users` JSON API and render either full pages or HTMX
partials depending on the caller (full page on direct nav, partial
on `HX-Request: true`).
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from bp_admin._helpers import (
    access_token,
    detail_message,
    error_response,
    is_htmx,
    pop_flash,
    redirect_with_flash,
    upstream,
)
from bp_admin.upstream import UpstreamError

logger = logging.getLogger(__name__)
router = APIRouter()


# Hardcoded for the dropdown. Custom tier indices remain insertable
# via the JSON API; the UI shows the common five plus admin / service.
LEVEL_OPTIONS = ["admin", "service", "tier0", "tier1", "tier2", "tier3"]


# ---------------------------------------------------------------------------
# List
# ---------------------------------------------------------------------------


@router.get("", response_class=HTMLResponse)
async def list_users(
    request: Request,
    level: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> HTMLResponse:
    """List users with optional level filter.

    Renders the full page on direct nav, or just the table body when
    HTMX swaps via the filter dropdown.
    """
    params: dict[str, str | int] = {"limit": limit, "offset": offset}
    if level:
        params["level"] = level
    try:
        users = await upstream(request).admin_request(
            "GET",
            "/users",
            access_token=access_token(request),
            params=params,
        )
    except UpstreamError as exc:
        return error_response(request, exc, partial=is_htmx(request), active_section="users")

    templates = request.app.state.templates
    template = "users/_table_body.html" if is_htmx(request) else "users/list.html"
    return templates.TemplateResponse(
        template,
        {
            "active_section": "users",
            "session": request.session,
            "users": users,
            "level_filter": level or "",
            "level_options": LEVEL_OPTIONS,
            "limit": limit,
            "offset": offset,
            "next_offset": offset + len(users),
            "has_more": len(users) == limit,
        },
    )


# ---------------------------------------------------------------------------
# Detail
# ---------------------------------------------------------------------------


@router.get("/new", response_class=HTMLResponse)
async def new_user_form(request: Request) -> HTMLResponse:
    templates = request.app.state.templates
    return templates.TemplateResponse(
        request,
        "users/new.html",
        {
            "active_section": "users",
            "session": request.session,
            "level_options": LEVEL_OPTIONS,
            "form": {"email": "", "level": "tier0", "initial_password": ""},
            "error": None,
        },
    )


@router.post("/new", response_class=HTMLResponse)
async def create_user(
    request: Request,
    email: str = Form(...),
    level: str = Form(...),
    initial_password: str = Form(""),
) -> Response:
    templates = request.app.state.templates
    payload: dict[str, str] = {"email": email, "level": level}
    if initial_password:
        payload["initial_password"] = initial_password

    try:
        user = await upstream(request).admin_request(
            "POST",
            "/users",
            access_token=access_token(request),
            json=payload,
        )
    except UpstreamError as exc:
        return templates.TemplateResponse(
            request,
            "users/new.html",
            {
                "active_section": "users",
                "session": request.session,
                "level_options": LEVEL_OPTIONS,
                "form": {"email": email, "level": level, "initial_password": ""},
                "error": detail_message(exc),
            },
            status_code=exc.status_code,
        )

    return RedirectResponse(url=f"/admin/users/{user['user_id']}", status_code=303)


@router.get("/{user_id}", response_class=HTMLResponse)
async def user_detail(request: Request, user_id: str) -> HTMLResponse:
    up = upstream(request)
    token = access_token(request)
    try:
        user = await up.admin_request(
            "GET", f"/users/{user_id}", access_token=token
        )
    except UpstreamError as exc:
        if exc.status_code == 404:
            raise HTTPException(status_code=404, detail="user not found")
        return error_response(request, exc, partial=False, active_section="users")

    # Tasks and audit are best-effort; show empty if the upstream
    # surfaces an error here so the main detail still renders.
    tasks: list = []
    audit: list = []
    try:
        tasks = await up.admin_request(
            "GET",
            f"/users/{user_id}/tasks",
            access_token=token,
            params={"limit": 10},
        )
    except UpstreamError as exc:
        logger.warning(
            "user_detail_tasks_fetch_failed",
            extra={
                "event": "user_detail_tasks_fetch_failed",
                "status_code": exc.status_code,
            },
        )
    try:
        audit = await up.admin_request(
            "GET",
            "/audit",
            access_token=token,
            params={"actor_id": user_id, "limit": 20},
        )
    except UpstreamError as exc:
        logger.warning(
            "user_detail_audit_fetch_failed",
            extra={
                "event": "user_detail_audit_fetch_failed",
                "status_code": exc.status_code,
            },
        )

    templates = request.app.state.templates
    return templates.TemplateResponse(
        request,
        "users/detail.html",
        {
            "active_section": "users",
            "session": request.session,
            "user": user,
            "tasks": tasks,
            "audit": audit,
            "level_options": LEVEL_OPTIONS,
            "flash": pop_flash(request),
        },
    )


# ---------------------------------------------------------------------------
# Mutations
# ---------------------------------------------------------------------------


@router.post("/{user_id}/level", response_class=HTMLResponse)
async def change_level(
    request: Request,
    user_id: str,
    level: str = Form(...),
) -> Response:
    if level not in LEVEL_OPTIONS:
        # The router validates too; keep the UI message tight.
        return redirect_with_flash(
            request,
            f"/admin/users/{user_id}",
            f"unsupported level: {level!r}",
        )
    return await _patch_user(request, user_id, {"level": level}, "level changed")


@router.post("/{user_id}/suspend", response_class=HTMLResponse)
async def suspend_user(request: Request, user_id: str) -> Response:
    return await _patch_user(request, user_id, {"suspended": True}, "user suspended")


@router.post("/{user_id}/unsuspend", response_class=HTMLResponse)
async def unsuspend_user(request: Request, user_id: str) -> Response:
    return await _patch_user(request, user_id, {"suspended": False}, "user unsuspended")


async def _patch_user(
    request: Request,
    user_id: str,
    body: dict,
    success_msg: str,
) -> Response:
    try:
        await upstream(request).admin_request(
            "PATCH",
            f"/users/{user_id}",
            access_token=access_token(request),
            json=body,
        )
    except UpstreamError as exc:
        return redirect_with_flash(
            request, f"/admin/users/{user_id}", detail_message(exc)
        )
    return redirect_with_flash(request, f"/admin/users/{user_id}", success_msg)
