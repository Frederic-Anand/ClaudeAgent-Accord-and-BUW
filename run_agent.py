#!/usr/bin/env python3
"""General Python 3.13 script to upload documents to a Claude Console Managed Agent
and retrieve its text response and generated output files.

Configuration via .env (or environment variables / CLI flags):
    ANTHROPIC_API_KEY=sk-ant-...
    AGENT_ID=agent_...
    ENVIRONMENT_ID=env_...

Examples:
    python run_agent.py report.pdf -p "Summarize this document"
    python run_agent.py doc1.pdf data.csv notes.txt -p "Cross-reference these files"
    python run_agent.py ./docs/ -p "Extract action items" -o results --auto-approve
    python run_agent.py --list-agents
"""

from __future__ import annotations

import argparse
import copy
import json
import mimetypes
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import anthropic
import jsonschema
from dotenv import dotenv_values, load_dotenv

BETA_HEADER = "managed-agents-2026-04-01"
MAX_FILES_PER_SESSION = 500
DEFAULT_MODEL = "claude-sonnet-4-6"
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".json",
    ".xml",
    ".html",
    ".htm",
    ".yaml",
    ".yml",
    ".log",
}
IMAGE_MIME_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
DEFAULT_PROMPT = (
    "Review the uploaded document(s) in /mnt/session/uploads/ and summarize their "
    "contents. Write any generated deliverables to /mnt/session/outputs/."
)
DEFAULT_STRUCTURED_PROMPT = (
    "Extract all relevant information from the uploaded document(s)."
)


@dataclass(slots=True)
class UploadBuffer:
    """In-memory file payload (useful for web UIs like Streamlit)."""

    filename: str
    data: bytes
    mime_type: str | None = None


@dataclass(slots=True)
class UploadedFileInfo:
    """Metadata for an uploaded file mounted in a session."""

    file_id: str
    filename: str
    mount_path: str
    size_bytes: int


@dataclass(slots=True)
class DownloadedOutput:
    """An output file produced by the agent in /mnt/session/outputs/."""

    file_id: str
    filename: str
    mime_type: str
    size_bytes: int
    data: bytes
    saved_path: Path | None = None


@dataclass(slots=True)
class AgentRunResult:
    """Complete result from running a Claude Console Managed Agent session."""

    session_id: str
    reply: str
    uploaded_files: list[UploadedFileInfo] = field(default_factory=list)
    output_files: list[DownloadedOutput] = field(default_factory=list)
    tool_events: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    elapsed_seconds: float = 0.0
    cost_usd: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    session_open: bool = False
    turns: list[tuple[str, str]] = field(default_factory=list)


@dataclass(slots=True)
class AgentSessionSummary:
    """Usage and cost summary for one Managed Agent session."""

    session_id: str
    title: str
    status: str
    archived: bool
    created_at: datetime | None
    updated_at: datetime | None
    agent_version: int | None
    cost_minor_units: int | None
    cost_usd: float | None
    currency: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    active_seconds: float
    duration_seconds: float


@dataclass(slots=True)
class AgentInsights:
    """Agent configuration metadata and aggregated session cost/usage insights."""

    agent_id: str
    name: str
    version: int | None
    description: str
    model_id: str
    effort: str | None
    speed: str | None
    inference_geo: str | None
    created_at: datetime | None
    updated_at: datetime | None
    archived_at: datetime | None
    tools: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    mcp_servers: list[str] = field(default_factory=list)
    system_prompt_length: int = 0
    total_cost_minor_units: int = 0
    total_cost_usd: float = 0.0
    currency: str = "USD"
    total_sessions: int = 0
    active_sessions: int = 0
    archived_sessions: int = 0
    sessions_with_cost: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_creation_tokens: int = 0
    total_active_seconds: float = 0.0
    total_duration_seconds: float = 0.0
    web_search_requests: int = 0
    web_fetch_requests: int = 0
    sessions: list[AgentSessionSummary] = field(default_factory=list)


@dataclass(slots=True)
class MessagesRunResult:
    """Complete result from running the Messages API (with optional output_config)."""

    message_id: str
    model: str
    reply: str
    parsed_json: Any = None
    uploaded_files: list[UploadedFileInfo] = field(default_factory=list)
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_seconds: float = 0.0
    schema_strategy_used: str | None = None
    validation_errors: list[str] = field(default_factory=list)


def load_config(env_file: str | Path | None = None) -> tuple[str, str, str]:
    """Load ANTHROPIC_API_KEY, AGENT_ID, and ENVIRONMENT_ID from .env / env."""
    if env_file is not None:
        load_dotenv(dotenv_path=Path(env_file), override=True)
    else:
        root_dir = Path(__file__).resolve().parent
        for candidate in (root_dir / ".env", root_dir / "v1" / ".env"):
            if candidate.is_file():
                load_dotenv(dotenv_path=candidate)
                break
        else:
            load_dotenv()

    return (
        os.getenv("ANTHROPIC_API_KEY", "").strip(),
        os.getenv("AGENT_ID", "").strip(),
        os.getenv("ENVIRONMENT_ID", "").strip(),
    )


def load_scoped_env(
    env_file: Path,
    *,
    prefix: str = "",
    fallback_env_files: Sequence[Path] = (),
    inherit_agent_from_fallback: bool = True,
) -> dict[str, str]:
    """Load isolated credentials for a tab/workspace without mutating os.environ."""
    primary: dict[str, str] = {}
    if env_file.is_file():
        primary = {
            k: (v or "").strip()
            for k, v in dotenv_values(env_file).items()
            if k
        }

    fallback: dict[str, str] = {}
    for candidate in fallback_env_files:
        if candidate.is_file():
            fallback = {
                k: (v or "").strip()
                for k, v in dotenv_values(candidate).items()
                if k
            }
            break

    def _pick(key: str, *, allow_unprefixed_fallback: bool = True) -> str:
        if prefix and primary.get(f"{prefix}{key}"):
            return primary[f"{prefix}{key}"]
        if primary.get(key):
            return primary[key]
        if prefix and fallback.get(f"{prefix}{key}"):
            return fallback[f"{prefix}{key}"]
        if prefix and os.getenv(f"{prefix}{key}", "").strip():
            return os.getenv(f"{prefix}{key}", "").strip()
        if allow_unprefixed_fallback:
            if fallback.get(key):
                return fallback[key]
            if os.getenv(key, "").strip():
                return os.getenv(key, "").strip()
        return ""

    return {
        "api_key": _pick("ANTHROPIC_API_KEY", allow_unprefixed_fallback=True),
        "agent_id": _pick("AGENT_ID", allow_unprefixed_fallback=inherit_agent_from_fallback),
        "environment_id": _pick(
            "ENVIRONMENT_ID", allow_unprefixed_fallback=inherit_agent_from_fallback
        ),
        "model": _pick("ANTHROPIC_MODEL", allow_unprefixed_fallback=True) or DEFAULT_MODEL,
        "env_source": str(env_file) if env_file.is_file() else "fallback / manual",
    }


def collect_paths(inputs: Sequence[str | Path]) -> list[Path]:
    """Expand file and directory paths into a flat, validated list of files."""
    paths: list[Path] = []
    for item in inputs:
        p = Path(item).expanduser()
        if p.is_dir():
            paths.extend(sorted(f for f in p.rglob("*") if f.is_file()))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"'{item}' is not an existing file or directory.")

    if not paths:
        raise ValueError("No files found to upload.")
    if len(paths) > MAX_FILES_PER_SESSION:
        raise ValueError(
            f"{len(paths)} files exceeds the {MAX_FILES_PER_SESSION}-file per-session limit."
        )
    return paths


def unique_mount_paths(filenames: Sequence[str]) -> list[str]:
    """Build collision-free absolute mount paths (/name.ext, /name_1.ext, ...)."""
    seen: dict[str, int] = {}
    mounts: list[str] = []
    for raw_name in filenames:
        base = Path(raw_name).name or "document"
        if base in seen:
            seen[base] += 1
            p = Path(base)
            mount_name = f"{p.stem}_{seen[base]}{p.suffix}"
        else:
            seen[base] = 0
            mount_name = base
        mounts.append(f"/{mount_name}")
    return mounts


def _guess_mime(filename: str, explicit_mime: str | None = None) -> str:
    if explicit_mime:
        return explicit_mime
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def upload_paths(
    client: anthropic.Anthropic,
    paths: Sequence[Path],
    on_status: Callable[[str], None] | None = None,
) -> list[UploadedFileInfo]:
    """Upload local files via the Anthropic Files API."""
    mounts = unique_mount_paths([p.name for p in paths])
    uploaded_items: list[UploadedFileInfo] = []

    for path, mount_path in zip(paths, mounts):
        if on_status:
            on_status(f"Uploading {path.name}...")
        meta = client.beta.files.upload(file=path)
        uploaded_items.append(
            UploadedFileInfo(
                file_id=meta.id,
                filename=path.name,
                mount_path=mount_path,
                size_bytes=meta.size_bytes,
            )
        )
    return uploaded_items


def upload_buffers(
    client: anthropic.Anthropic,
    buffers: Sequence[UploadBuffer],
    on_status: Callable[[str], None] | None = None,
) -> list[UploadedFileInfo]:
    """Upload in-memory file payloads via the Anthropic Files API."""
    if not buffers:
        raise ValueError("No files provided to upload.")
    if len(buffers) > MAX_FILES_PER_SESSION:
        raise ValueError(
            f"{len(buffers)} files exceeds the {MAX_FILES_PER_SESSION}-file per-session limit."
        )

    mounts = unique_mount_paths([b.filename for b in buffers])
    uploaded_items: list[UploadedFileInfo] = []

    for buf, mount_path in zip(buffers, mounts):
        if on_status:
            on_status(f"Uploading {buf.filename}...")
        mime_type = _guess_mime(buf.filename, buf.mime_type)
        meta = client.beta.files.upload(file=(buf.filename, buf.data, mime_type))
        uploaded_items.append(
            UploadedFileInfo(
                file_id=meta.id,
                filename=buf.filename,
                mount_path=mount_path,
                size_bytes=meta.size_bytes,
            )
        )
    return uploaded_items


def _stream_session_turn(
    client: anthropic.Anthropic,
    session_id: str,
    prompt: str,
    auto_approve: bool,
    on_text: Callable[[str], None] | None = None,
    on_tool_use: Callable[[str], None] | None = None,
) -> tuple[str, list[str], str | None]:
    """Open the SSE stream, send the user prompt, and collect the agent response."""
    chunks: list[str] = []
    tool_events: list[str] = []
    final_stop_type: str | None = None

    # Open the stream BEFORE sending the user message so no events are missed.
    with client.beta.sessions.events.stream(session_id) as stream:
        client.beta.sessions.events.send(
            session_id,
            events=[{"type": "user.message", "content": [{"type": "text", "text": prompt}]}],
        )

        for event in stream:
            event_type = getattr(event, "type", None)

            if event_type == "agent.message":
                for block in getattr(event, "content", []):
                    if getattr(block, "type", None) == "text":
                        text = block.text
                        chunks.append(text)
                        if on_text:
                            on_text(text)

            elif event_type in ("agent.tool_use", "agent.mcp_tool_use", "agent.custom_tool_use"):
                tool_name = getattr(event, "name", event_type)
                msg = f"{event_type}: {tool_name}"
                tool_events.append(msg)
                if on_tool_use:
                    on_tool_use(msg)

            elif event_type == "session.status_idle":
                stop = getattr(event, "stop_reason", None)
                stop_type = getattr(stop, "type", None)
                final_stop_type = stop_type

                if stop_type == "requires_action":
                    event_ids = getattr(stop, "event_ids", []) or []
                    if auto_approve and event_ids:
                        for event_id in event_ids:
                            client.beta.sessions.events.send(
                                session_id,
                                events=[
                                    {
                                        "type": "user.tool_confirmation",
                                        "tool_use_id": event_id,
                                        "result": "allow",
                                    }
                                ],
                            )
                        continue
                    raise RuntimeError(
                        "Agent paused waiting for tool confirmation or custom tool input. "
                        "Enable auto-approve or update the agent's permission policy."
                    )
                break

            elif event_type == "session.error":
                err = getattr(event, "error", None)
                err_msg = getattr(err, "message", None) or str(err or "Unknown session error")
                raise RuntimeError(f"Agent session error: {err_msg}")

    return "".join(chunks), tool_events, final_stop_type


def download_session_outputs(
    client: anthropic.Anthropic,
    session_id: str,
    out_dir: Path | None = None,
    wait_seconds: int = 15,
    on_status: Callable[[str], None] | None = None,
) -> list[DownloadedOutput]:
    """Download files created by the agent in /mnt/session/outputs/."""
    saved: dict[str, DownloadedOutput] = {}
    deadline = time.time() + wait_seconds
    stable_rounds = 0

    while time.time() < deadline and stable_rounds < 2:
        files_page = client.beta.files.list(scope_id=session_id, betas=[BETA_HEADER])
        new_files = [
            f
            for f in files_page.data
            if getattr(f, "downloadable", True) and f.id not in saved
        ]

        if not new_files:
            stable_rounds += 1
        else:
            stable_rounds = 0
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
            for meta in new_files:
                if on_status:
                    on_status(f"Downloading output file {meta.filename}...")
                response = client.beta.files.download(meta.id)
                raw_bytes = response.read()
                dest: Path | None = None
                if out_dir is not None:
                    dest = out_dir / meta.filename
                    dest.write_bytes(raw_bytes)
                saved[meta.id] = DownloadedOutput(
                    file_id=meta.id,
                    filename=meta.filename,
                    mime_type=meta.mime_type,
                    size_bytes=meta.size_bytes,
                    data=raw_bytes,
                    saved_path=dest,
                )
        if stable_rounds < 2:
            time.sleep(2)

    return list(saved.values())


def _retrieve_session_metrics(
    client: anthropic.Anthropic, session_id: str
) -> tuple[float | None, int, int]:
    """Fetch cumulative cost (USD) and token counts from a Managed Agent session."""
    cost_usd: float | None = None
    in_tok = 0
    out_tok = 0
    try:
        refreshed = client.beta.sessions.retrieve(session_id)
        usage = getattr(refreshed, "usage", None)
        if usage is not None:
            in_tok = int(getattr(usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(usage, "output_tokens", 0) or 0)
            list_cost = getattr(usage, "list_cost", None)
            if list_cost is not None and getattr(list_cost, "amount", None) is not None:
                cost_usd = float(Decimal(str(list_cost.amount)) / Decimal(100))
    except Exception:
        pass
    return cost_usd, in_tok, out_tok


def archive_agent_session(api_key: str, session_id: str) -> None:
    """Archive an open Managed Agent session."""
    if not api_key or not session_id:
        return
    client = anthropic.Anthropic(api_key=api_key)
    client.beta.sessions.archive(session_id)


def continue_agent_session(
    *,
    api_key: str,
    session_id: str,
    prompt: str,
    previous_result: AgentRunResult | None = None,
    auto_approve: bool = False,
    output_dir: Path | None = None,
    on_status: Callable[[str], None] | None = None,
    on_text: Callable[[str], None] | None = None,
    on_tool_use: Callable[[str], None] | None = None,
) -> AgentRunResult:
    """Send a follow-up refinement message to an existing idle Managed Agent session."""
    if not api_key:
        raise ValueError("Missing required configuration: ANTHROPIC_API_KEY")
    if not session_id:
        raise ValueError("Session ID is required for follow-up refinement.")
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Follow-up instruction cannot be empty.")

    started = time.perf_counter()
    client = anthropic.Anthropic(api_key=api_key)

    if on_status:
        on_status(f"Sending follow-up instruction to session ({session_id})...")

    reply, tool_events, stop_reason = _stream_session_turn(
        client=client,
        session_id=session_id,
        prompt=clean_prompt,
        auto_approve=auto_approve,
        on_text=on_text,
        on_tool_use=on_tool_use,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "response.md").write_text(reply, encoding="utf-8")

    if on_status:
        on_status("Refreshing output files from /mnt/session/outputs/...")
    output_files = download_session_outputs(
        client=client,
        session_id=session_id,
        out_dir=output_dir,
        on_status=on_status,
    )

    cost_usd, in_tok, out_tok = _retrieve_session_metrics(client, session_id)
    prev_turns = list(previous_result.turns) if previous_result else []
    prev_uploads = list(previous_result.uploaded_files) if previous_result else []
    prev_tools = list(previous_result.tool_events) if previous_result else []

    return AgentRunResult(
        session_id=session_id,
        reply=reply,
        uploaded_files=prev_uploads,
        output_files=output_files,
        tool_events=prev_tools + tool_events,
        stop_reason=stop_reason,
        elapsed_seconds=time.perf_counter() - started,
        cost_usd=cost_usd,
        input_tokens=in_tok,
        output_tokens=out_tok,
        session_open=True,
        turns=prev_turns + [(clean_prompt, reply)],
    )


def run_agent_with_uploads(
    *,
    api_key: str,
    agent_id: str,
    environment_id: str,
    paths: Sequence[Path] | None = None,
    buffers: Sequence[UploadBuffer] | None = None,
    prompt: str | None = None,
    output_dir: Path | None = None,
    auto_approve: bool = False,
    keep_session: bool = False,
    cleanup_uploaded_files: bool = False,
    session_title: str | None = None,
    on_status: Callable[[str], None] | None = None,
    on_text: Callable[[str], None] | None = None,
    on_tool_use: Callable[[str], None] | None = None,
) -> AgentRunResult:
    """Upload one or more documents, run a Claude Managed Agent session, and collect outputs."""
    missing = [
        name
        for name, val in [
            ("ANTHROPIC_API_KEY", api_key),
            ("AGENT_ID", agent_id),
            ("ENVIRONMENT_ID", environment_id),
        ]
        if not val
    ]
    if missing:
        raise ValueError(f"Missing required configuration: {', '.join(missing)}")

    if not paths and not buffers:
        raise ValueError("Provide at least one file path or upload buffer.")

    started = time.perf_counter()
    client = anthropic.Anthropic(api_key=api_key)

    uploaded_files: list[UploadedFileInfo] = []
    if paths:
        uploaded_files.extend(upload_paths(client, paths, on_status=on_status))
    if buffers:
        uploaded_files.extend(upload_buffers(client, buffers, on_status=on_status))

    if on_status:
        on_status("Creating Managed Agent session...")

    create_kwargs: dict[str, object] = {
        "agent": agent_id,
        "environment_id": environment_id,
        "resources": [
            {"type": "file", "file_id": item.file_id, "mount_path": item.mount_path}
            for item in uploaded_files
        ],
    }
    if session_title:
        create_kwargs["title"] = session_title

    session = client.beta.sessions.create(**create_kwargs)  # type: ignore[arg-type]

    if on_status:
        on_status(f"Session created ({session.id}). Running agent...")

    effective_prompt = (prompt or "").strip() or DEFAULT_PROMPT
    output_files: list[DownloadedOutput] = []
    session_cost_usd: float | None = None
    session_input_tokens = 0
    session_output_tokens = 0

    try:
        reply, tool_events, stop_reason = _stream_session_turn(
            client=client,
            session_id=session.id,
            prompt=effective_prompt,
            auto_approve=auto_approve,
            on_text=on_text,
            on_tool_use=on_tool_use,
        )

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "response.md").write_text(reply, encoding="utf-8")

        if on_status:
            on_status("Checking for agent-generated output files...")
        output_files = download_session_outputs(
            client=client,
            session_id=session.id,
            out_dir=output_dir,
            on_status=on_status,
        )

        session_cost_usd, session_input_tokens, session_output_tokens = (
            _retrieve_session_metrics(client, session.id)
        )
    finally:
        if not keep_session:
            try:
                client.beta.sessions.archive(session.id)
            except Exception:
                pass
        if cleanup_uploaded_files and not keep_session:
            for item in uploaded_files:
                try:
                    client.beta.files.delete(item.file_id)
                except Exception:
                    pass

    return AgentRunResult(
        session_id=session.id,
        reply=reply,
        uploaded_files=uploaded_files,
        output_files=output_files,
        tool_events=tool_events,
        stop_reason=stop_reason,
        elapsed_seconds=time.perf_counter() - started,
        cost_usd=session_cost_usd,
        input_tokens=session_input_tokens,
        output_tokens=session_output_tokens,
        session_open=keep_session,
        turns=[(effective_prompt, reply)],
    )


def list_agents(api_key: str) -> list[dict[str, object]]:
    """List available Managed Agents in the Claude Console."""
    client = anthropic.Anthropic(api_key=api_key)
    page = client.beta.agents.list(limit=100)
    return [
        {"id": a.id, "name": a.name, "version": getattr(a, "version", None)}
        for a in page.data
    ]


def list_environments(api_key: str) -> list[dict[str, object]]:
    """List available Managed Agent environments in the Claude Console."""
    client = anthropic.Anthropic(api_key=api_key)
    page = client.beta.environments.list(limit=100)
    return [{"id": e.id, "name": e.name} for e in page.data]


def list_models(api_key: str) -> list[dict[str, str]]:
    """List available Claude models for the Messages API."""
    client = anthropic.Anthropic(api_key=api_key)
    page = client.models.list(limit=100)
    return [{"id": m.id, "display_name": m.display_name} for m in page.data]


def get_agent_model(api_key: str, agent_id: str) -> str | None:
    """Fetch the model ID configured on a Managed Agent."""
    client = anthropic.Anthropic(api_key=api_key)
    agent = client.beta.agents.retrieve(agent_id)
    model_cfg = getattr(agent, "model", None)
    return getattr(model_cfg, "id", None)


def _describe_agent_tool(tool: Any) -> str:
    t_type = getattr(tool, "type", "unknown")
    name = getattr(tool, "name", None) or getattr(tool, "mcp_server_name", None)
    return f"{t_type}:{name}" if name else str(t_type)


def _describe_agent_skill(skill: Any) -> str:
    s_type = getattr(skill, "type", "skill")
    skill_id = getattr(skill, "skill_id", None) or getattr(skill, "name", None)
    return f"{skill_id} ({s_type})" if skill_id else str(s_type)


def fetch_agent_insights(api_key: str, agent_id: str) -> AgentInsights:
    """Retrieve agent metadata and aggregate cost/usage across all sessions for agent_id."""
    if not api_key or not agent_id:
        raise ValueError("Both ANTHROPIC_API_KEY and AGENT_ID are required.")

    client = anthropic.Anthropic(api_key=api_key)
    agent = client.beta.agents.retrieve(agent_id)
    model_cfg = getattr(agent, "model", None)

    tools = [_describe_agent_tool(t) for t in (getattr(agent, "tools", None) or [])]
    skills = [_describe_agent_skill(s) for s in (getattr(agent, "skills", None) or [])]
    mcp_servers = [
        f"{getattr(m, 'name', 'mcp')} ({getattr(m, 'url', '')})"
        for m in (getattr(agent, "mcp_servers", None) or [])
    ]

    total_minor = 0
    currency = "USD"
    active_count = 0
    archived_count = 0
    sessions_with_cost = 0
    total_input = 0
    total_output = 0
    total_cache_read = 0
    total_cache_create = 0
    total_active_secs = 0.0
    total_duration_secs = 0.0
    web_search = 0
    web_fetch = 0
    summaries: list[AgentSessionSummary] = []

    for sess in client.beta.sessions.list(
        agent_id=agent_id, include_archived=True, limit=100, order="desc"
    ):
        is_archived = getattr(sess, "archived_at", None) is not None
        if is_archived:
            archived_count += 1
        else:
            active_count += 1

        usage = getattr(sess, "usage", None)
        stats = getattr(sess, "stats", None)
        s_in = int(getattr(usage, "input_tokens", 0) or 0)
        s_out = int(getattr(usage, "output_tokens", 0) or 0)
        s_cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)

        cache_creation = getattr(usage, "cache_creation", None)
        s_cache_create = int(
            (getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0)
            + (getattr(cache_creation, "ephemeral_5m_input_tokens", 0) or 0)
        )

        s_active = float(
            getattr(usage, "active_seconds", None)
            or getattr(stats, "active_seconds", 0.0)
            or 0.0
        )
        s_duration = float(getattr(stats, "duration_seconds", 0.0) or 0.0)

        srv_tools = getattr(usage, "server_tool_use", None)
        if srv_tools is not None:
            web_search += int(getattr(srv_tools, "web_search_requests", 0) or 0)
            web_fetch += int(getattr(srv_tools, "web_fetch_requests", 0) or 0)

        list_cost = getattr(usage, "list_cost", None)
        s_minor: int | None = None
        s_usd: float | None = None
        s_curr = currency
        if list_cost is not None and getattr(list_cost, "amount", None) is not None:
            s_minor = int(list_cost.amount)
            s_curr = str(getattr(list_cost, "currency", currency) or currency)
            currency = s_curr
            s_usd = float(Decimal(s_minor) / Decimal(100))
            total_minor += s_minor
            sessions_with_cost += 1

        total_input += s_in
        total_output += s_out
        total_cache_read += s_cache_read
        total_cache_create += s_cache_create
        total_active_secs += s_active
        total_duration_secs += s_duration

        sess_agent = getattr(sess, "agent", None)
        summaries.append(
            AgentSessionSummary(
                session_id=sess.id,
                title=getattr(sess, "title", None) or "",
                status=str(getattr(sess, "status", "unknown")),
                archived=is_archived,
                created_at=getattr(sess, "created_at", None),
                updated_at=getattr(sess, "updated_at", None),
                agent_version=getattr(sess_agent, "version", None),
                cost_minor_units=s_minor,
                cost_usd=s_usd,
                currency=s_curr,
                input_tokens=s_in,
                output_tokens=s_out,
                cache_read_tokens=s_cache_read,
                cache_creation_tokens=s_cache_create,
                active_seconds=s_active,
                duration_seconds=s_duration,
            )
        )

    total_usd = float(Decimal(total_minor) / Decimal(100))
    return AgentInsights(
        agent_id=agent.id,
        name=agent.name,
        version=getattr(agent, "version", None),
        description=getattr(agent, "description", None) or "",
        model_id=str(getattr(model_cfg, "id", "") or ""),
        effort=getattr(model_cfg, "effort", None),
        speed=getattr(model_cfg, "speed", None),
        inference_geo=getattr(model_cfg, "inference_geo", None),
        created_at=getattr(agent, "created_at", None),
        updated_at=getattr(agent, "updated_at", None),
        archived_at=getattr(agent, "archived_at", None),
        tools=tools,
        skills=skills,
        mcp_servers=mcp_servers,
        system_prompt_length=len(getattr(agent, "system", None) or ""),
        total_cost_minor_units=total_minor,
        total_cost_usd=total_usd,
        currency=currency,
        total_sessions=len(summaries),
        active_sessions=active_count,
        archived_sessions=archived_count,
        sessions_with_cost=sessions_with_cost,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_cache_read_tokens=total_cache_read,
        total_cache_creation_tokens=total_cache_create,
        total_active_seconds=total_active_secs,
        total_duration_seconds=total_duration_secs,
        web_search_requests=web_search,
        web_fetch_requests=web_fetch,
        sessions=summaries,
    )


def extract_json_schema(raw_payload: dict[str, Any]) -> dict[str, Any]:
    """Return the inner JSON Schema object if wrapped (like accord-schema.json)."""
    inner = raw_payload.get("schema")
    if isinstance(inner, dict) and ("properties" in inner or "type" in inner):
        return inner
    return raw_payload


def load_json_schema(schema_path: str | Path) -> dict[str, Any]:
    """Load a JSON schema file and unwrap any outer wrapper object."""
    raw = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Schema file '{schema_path}' must contain a JSON object.")
    return extract_json_schema(raw)


def simplify_schema_unions(schema: dict[str, Any]) -> dict[str, Any]:
    """Collapse multi-type arrays like ['number', 'string'] to 'string' to shrink CFG grammars."""

    def _walk(node: Any) -> Any:
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        updated = {k: _walk(v) for k, v in node.items()}
        node_type = updated.get("type")
        if isinstance(node_type, list):
            updated["type"] = "string" if "string" in node_type else node_type[0]
        return updated

    return _walk(copy.deepcopy(schema))


def validate_against_schema(data: Any, schema: dict[str, Any]) -> list[str]:
    """Validate parsed JSON data against a JSON Schema, returning error messages."""
    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)
    validator = validator_cls(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    formatted: list[str] = []
    for err in errors[:20]:
        loc = ".".join(str(p) for p in err.path) or "<root>"
        formatted.append(f"{loc}: {err.message}")
    return formatted


def _parse_json_response(text: str) -> Any:
    """Parse JSON directly or from a fenced ```json code block."""
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            pass
    return None


def _is_grammar_too_large_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "compiled grammar is too large" in msg or "grammar" in msg and "too large" in msg


def _read_inputs_as_buffers(
    paths: Sequence[Path] | None,
    buffers: Sequence[UploadBuffer] | None,
) -> list[UploadBuffer]:
    items: list[UploadBuffer] = []
    for p in paths or ():
        items.append(
            UploadBuffer(
                filename=p.name,
                data=p.read_bytes(),
                mime_type=_guess_mime(p.name),
            )
        )
    items.extend(buffers or ())
    if not items:
        raise ValueError("Provide at least one file path or upload buffer.")
    return items


def run_messages_with_schema(
    *,
    api_key: str,
    model: str = DEFAULT_MODEL,
    paths: Sequence[Path] | None = None,
    buffers: Sequence[UploadBuffer] | None = None,
    prompt: str | None = None,
    json_schema: dict[str, Any] | None = None,
    schema_mode: Literal["auto", "strict", "guided"] = "auto",
    simplify_unions: bool = False,
    system_prompt: str | None = None,
    max_tokens: int = 16384,
    output_dir: Path | None = None,
    cleanup_uploaded_files: bool = False,
    on_status: Callable[[str], None] | None = None,
) -> MessagesRunResult:
    """Upload documents and call Messages API with output_config.format json_schema.

    When schema_mode='auto' (default), tries native output_config.format first and
    automatically falls back to guided JSON extraction + local validation if Anthropic
    returns 'The compiled grammar is too large'.
    """
    if not api_key:
        raise ValueError("Missing required configuration: ANTHROPIC_API_KEY")
    if not model:
        raise ValueError("Model ID is required for Messages API mode.")

    started = time.perf_counter()
    items = _read_inputs_as_buffers(paths, buffers)
    client = anthropic.Anthropic(api_key=api_key)

    content_blocks: list[dict[str, Any]] = []
    uploaded_files: list[UploadedFileInfo] = []
    schema_strategy_used: str | None = None
    unwrapped_schema = extract_json_schema(json_schema) if json_schema is not None else None
    effective_schema = (
        simplify_schema_unions(unwrapped_schema)
        if unwrapped_schema is not None and simplify_unions
        else unwrapped_schema
    )

    try:
        for item in items:
            mime_type = _guess_mime(item.filename, item.mime_type)
            ext = Path(item.filename).suffix.lower()

            if ext in TEXT_EXTENSIONS or mime_type.startswith("text/"):
                if on_status:
                    on_status(f"Attaching text document {item.filename}...")
                text_data = item.data.decode("utf-8", errors="replace")
                content_blocks.append(
                    {
                        "type": "document",
                        "source": {
                            "type": "text",
                            "media_type": "text/plain",
                            "data": text_data,
                        },
                        "title": item.filename,
                    }
                )
            else:
                if on_status:
                    on_status(f"Uploading {item.filename} via Files API...")
                meta = client.files.upload(file=(item.filename, item.data, mime_type))
                uploaded_files.append(
                    UploadedFileInfo(
                        file_id=meta.id,
                        filename=item.filename,
                        mount_path=f"file:{meta.id}",
                        size_bytes=meta.size_bytes,
                    )
                )
                if mime_type in IMAGE_MIME_TYPES:
                    content_blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "file", "file_id": meta.id},
                        }
                    )
                else:
                    content_blocks.append(
                        {
                            "type": "document",
                            "source": {"type": "file", "file_id": meta.id},
                            "title": item.filename,
                        }
                    )

        effective_prompt = (prompt or "").strip() or (
            DEFAULT_STRUCTURED_PROMPT if effective_schema is not None else DEFAULT_PROMPT
        )

        def _build_kwargs(use_strict: bool) -> dict[str, Any]:
            blocks = list(content_blocks)
            prompt_text = effective_prompt
            if effective_schema is not None and not use_strict:
                schema_str = json.dumps(effective_schema, separators=(",", ":"))
                prompt_text = (
                    f"{effective_prompt}\n\n"
                    "Return ONLY a single valid JSON object (no markdown fences or extra text) "
                    "that strictly conforms to this JSON Schema:\n"
                    f"{schema_str}"
                )
            blocks.append({"type": "text", "text": prompt_text})
            kwargs: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": blocks}],
            }
            if system_prompt and system_prompt.strip():
                kwargs["system"] = system_prompt.strip()
            if effective_schema is not None and use_strict:
                kwargs["output_config"] = {
                    "format": {
                        "type": "json_schema",
                        "schema": effective_schema,
                    }
                }
            return kwargs

        if effective_schema is None:
            if on_status:
                on_status(f"Calling Messages API ({model})...")
            response = client.messages.create(**_build_kwargs(use_strict=False))
        elif schema_mode == "guided":
            if on_status:
                on_status(f"Calling Messages API ({model}, guided JSON schema)...")
            response = client.messages.create(**_build_kwargs(use_strict=False))
            schema_strategy_used = "guided_json"
        else:
            if on_status:
                on_status(f"Calling Messages API ({model}, output_config.format)...")
            try:
                response = client.messages.create(**_build_kwargs(use_strict=True))
                schema_strategy_used = "output_config"
            except anthropic.APIStatusError as exc:
                if schema_mode == "auto" and exc.status_code == 400 and _is_grammar_too_large_error(exc):
                    if on_status:
                        on_status(
                            "Schema exceeded Anthropic's compiled-grammar size limit; "
                            "retrying with guided JSON + local schema validation..."
                        )
                    response = client.messages.create(**_build_kwargs(use_strict=False))
                    schema_strategy_used = "guided_json_fallback"
                else:
                    raise
    finally:
        if cleanup_uploaded_files:
            for item in uploaded_files:
                try:
                    client.files.delete(item.file_id)
                except Exception:
                    pass

    text_parts = [
        block.text
        for block in getattr(response, "content", [])
        if getattr(block, "type", None) == "text"
    ]
    reply = "".join(text_parts)
    parsed_json = _parse_json_response(reply)

    validation_errors: list[str] = []
    if effective_schema is not None:
        if parsed_json is None:
            validation_errors = ["Response was not valid JSON."]
        else:
            validation_errors = validate_against_schema(parsed_json, effective_schema)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if parsed_json is not None:
            (output_dir / "extracted.json").write_text(
                json.dumps(parsed_json, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        else:
            (output_dir / "response.md").write_text(reply, encoding="utf-8")

    usage = getattr(response, "usage", None)
    return MessagesRunResult(
        message_id=response.id,
        model=response.model,
        reply=reply,
        parsed_json=parsed_json,
        uploaded_files=uploaded_files,
        stop_reason=getattr(response, "stop_reason", None),
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        elapsed_seconds=time.perf_counter() - started,
        schema_strategy_used=schema_strategy_used,
        validation_errors=validation_errors,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Upload one or more documents to a Claude Console Managed Agent and retrieve output."
    )
    parser.add_argument("files", nargs="*", help="File(s) and/or directories to upload")
    parser.add_argument("-p", "--prompt", help="Instruction for the agent")
    parser.add_argument("--prompt-file", help="Read the instruction from a text file")
    parser.add_argument("--env-file", help="Path to a .env file (default: ./.env)")
    parser.add_argument("--agent-id", help="Overrides AGENT_ID from .env")
    parser.add_argument("--environment-id", help="Overrides ENVIRONMENT_ID from .env")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="agent_output",
        help="Directory to save response.md and any generated files (default: agent_output)",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Auto-allow tool calls that require confirmation",
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Keep the Managed Agent session after completion",
    )
    parser.add_argument(
        "--cleanup-files",
        action="store_true",
        help="Delete uploaded input files from the Files API after the run",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "agent", "messages"],
        default="auto",
        help="Execution mode: 'messages' uses Messages API with output_config; 'agent' uses Managed Agents (default: auto)",
    )
    parser.add_argument(
        "--schema",
        help="JSON schema file for Messages API structured output (output_config.format)",
    )
    parser.add_argument(
        "--schema-mode",
        choices=["auto", "strict", "guided"],
        default="auto",
        help="Schema enforcement: 'auto' falls back to guided JSON if grammar is too large (default: auto)",
    )
    parser.add_argument(
        "--simplify-schema",
        action="store_true",
        help="Collapse multi-type arrays like ['number','string'] to 'string' for smaller grammars",
    )
    parser.add_argument(
        "--model",
        help=f"Model ID for Messages API mode (default: ANTHROPIC_MODEL or {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Max output tokens for Messages API mode (default: 16384)",
    )
    parser.add_argument(
        "--list-agents",
        action="store_true",
        help="List available agents in your Claude Console and exit",
    )
    parser.add_argument(
        "--list-environments",
        action="store_true",
        help="List available environments in your Claude Console and exit",
    )
    parser.add_argument(
        "--agent-insights",
        action="store_true",
        help="Display agent metadata and total cost/usage across sessions for AGENT_ID",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    api_key, env_agent_id, env_environment_id = load_config(args.env_file)
    agent_id = args.agent_id or env_agent_id
    environment_id = args.environment_id or env_environment_id

    if args.list_agents or args.list_environments or args.agent_insights:
        if not api_key:
            sys.exit("Error: ANTHROPIC_API_KEY must be set in .env or environment.")
        if args.list_agents:
            print("Available Agents:")
            for agent in list_agents(api_key):
                print(f"  - {agent['id']}  ({agent['name']}, v{agent['version']})")
        if args.list_environments:
            print("Available Environments:")
            for env in list_environments(api_key):
                print(f"  - {env['id']}  ({env['name']})")
        if args.agent_insights:
            if not agent_id:
                sys.exit("Error: AGENT_ID must be set in .env or via --agent-id.")
            info = fetch_agent_insights(api_key, agent_id)
            print(f"Agent: {info.name} ({info.agent_id}, v{info.version})")
            print(f"Model: {info.model_id}")
            print(f"Total Cost ({info.currency}): ${info.total_cost_usd:.2f}")
            print(
                f"Sessions: {info.total_sessions} "
                f"(active={info.active_sessions}, archived={info.archived_sessions})"
            )
            print(
                f"Tokens: in={info.total_input_tokens:,}, out={info.total_output_tokens:,}, "
                f"cache_read={info.total_cache_read_tokens:,}"
            )
        return

    if not args.files:
        parser.error("Provide at least one file/directory, or use --list-agents / --list-environments.")

    try:
        paths = collect_paths(args.files)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Error: {exc}")

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")

    out_dir = Path(args.output_dir)
    mode = args.mode
    if mode == "auto":
        mode = "messages" if args.schema else "agent"

    print(f"Preparing {len(paths)} document(s) ({mode} mode)...")
    if mode == "messages":
        model = args.model or os.getenv("ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL
        schema = load_json_schema(args.schema) if args.schema else None
        try:
            msg_res = run_messages_with_schema(
                api_key=api_key,
                model=model,
                paths=paths,
                prompt=prompt,
                json_schema=schema,
                schema_mode=args.schema_mode,
                simplify_unions=args.simplify_schema,
                max_tokens=args.max_tokens,
                output_dir=out_dir,
                cleanup_uploaded_files=args.cleanup_files,
                on_status=lambda msg: print(f"[status] {msg}", flush=True),
            )
        except (ValueError, RuntimeError, anthropic.APIError) as exc:
            sys.exit(f"\nError: {exc}")

        if msg_res.parsed_json is not None:
            print(json.dumps(msg_res.parsed_json, indent=2, ensure_ascii=False))
            saved_file = out_dir / "extracted.json"
        else:
            print(msg_res.reply)
            saved_file = out_dir / "response.md"

        print("\n--- Run Summary ---")
        print(f"Message ID:  {msg_res.message_id}")
        print(f"Model:       {msg_res.model}")
        print(f"Stop reason: {msg_res.stop_reason}")
        if msg_res.schema_strategy_used:
            print(f"Schema used: {msg_res.schema_strategy_used}")
            if msg_res.validation_errors:
                print(f"Validation:  {len(msg_res.validation_errors)} error(s):")
                for verr in msg_res.validation_errors:
                    print(f"  - {verr}")
            else:
                print("Validation:  PASSED")
        print(f"Tokens:      in={msg_res.input_tokens}, out={msg_res.output_tokens}")
        print(f"Elapsed:     {msg_res.elapsed_seconds:.1f}s")
        print(f"Saved output:{saved_file}")
        return

    try:
        result = run_agent_with_uploads(
            api_key=api_key,
            agent_id=agent_id,
            environment_id=environment_id,
            paths=paths,
            prompt=prompt,
            output_dir=out_dir,
            auto_approve=args.auto_approve,
            keep_session=args.keep_session,
            cleanup_uploaded_files=args.cleanup_files,
            on_status=lambda msg: print(f"[status] {msg}", flush=True),
            on_text=lambda chunk: print(chunk, end="", flush=True),
            on_tool_use=lambda msg: print(f"\n[tool] {msg}", flush=True),
        )
    except (ValueError, RuntimeError, anthropic.APIError) as exc:
        sys.exit(f"\nError: {exc}")

    print("\n\n--- Run Summary ---")
    print(f"Session ID: {result.session_id}")
    print(f"Elapsed:    {result.elapsed_seconds:.1f}s")
    print(f"Reply saved: {out_dir / 'response.md'}")
    if result.output_files:
        for out in result.output_files:
            print(f"Output file: {out.saved_path} ({out.size_bytes} bytes)")
    else:
        print("No output files were produced by the agent.")


if __name__ == "__main__":
    main()
