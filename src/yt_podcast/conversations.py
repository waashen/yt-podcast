"""Cleanup helpers for scheduled Antigravity conversations via ConversationService."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from typing import Any, Callable
import urllib.request

from yt_podcast.retry import retry_sync

logger = logging.getLogger(__name__)

DEFAULT_AUTOMATION_TAG = "yt-podcast-automation"
DEFAULT_AUTOMATION_TITLE_PREFIX = "Daily YouTube Podcast Digest"


@dataclass(slots=True)
class CleanupResult:
    scanned: int = 0
    matched: int = 0
    deleted: list[dict[str, str]] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)


def _default_http_post(url: str, headers: dict[str, str], body: bytes) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()


class ConversationServiceClient:
    """Client for Antigravity's local Connect HTTP+JSON ConversationService."""

    def __init__(
        self,
        ls_address: str,
        csrf_token: str,
        http_post: Callable[[str, dict[str, str], bytes], bytes] | None = None,
    ) -> None:
        self.ls_address = ls_address.strip().rstrip("/")
        self.csrf_token = csrf_token.strip()
        self._http_post = http_post or _default_http_post

    def _call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"http://{self.ls_address}/product.v1.ConversationService/{method}"
        headers = {
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": self.csrf_token,
        }
        body = json.dumps(payload).encode("utf-8")
        raw = retry_sync(
            lambda: self._http_post(url, headers, body),
            max_attempts=3,
            base_delay=0.5,
            operation_name=f"ConversationService.{method}",
        )
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}

    def list_conversations(
        self, page_size: int = 100, include_archived: bool = True
    ) -> list[dict[str, Any]]:
        """List conversations across all pages."""
        all_convs: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            payload: dict[str, Any] = {
                "pageSize": page_size,
                "includeArchived": include_archived,
            }
            if page_token:
                payload["pageToken"] = page_token
            resp = self._call("ListConversations", payload)
            batch = resp.get("conversations") or []
            if isinstance(batch, list):
                all_convs.extend(c for c in batch if isinstance(c, dict))
            next_token = resp.get("nextPageToken")
            if not next_token or not isinstance(next_token, str):
                break
            page_token = next_token
        return all_convs

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Fetch metadata, annotations, and state for a single conversation."""
        resp = self._call("GetConversation", {"conversationId": conversation_id})
        conv = resp.get("conversation")
        if isinstance(conv, dict):
            return conv
        return resp

    def update_conversation(
        self, conversation_id: str, annotations: dict[str, Any]
    ) -> dict[str, Any]:
        """Update user-editable annotations on a conversation."""
        return self._call(
            "UpdateConversation",
            {"conversationId": conversation_id, "annotations": annotations},
        )

    def delete_conversation(self, conversation_id: str) -> None:
        """Permanently delete a conversation."""
        self._call("DeleteConversation", {"conversationId": conversation_id})


def _parse_rfc3339(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _conversation_tags(conv: dict[str, Any]) -> set[str]:
    annotations = conv.get("annotations") or {}
    metadata = conv.get("metadata") or {}
    tags: set[str] = set()
    for src in (annotations.get("tags"), metadata.get("tags")):
        if isinstance(src, list):
            tags.update(str(t) for t in src if t)
    return tags


def is_automation_conversation(
    conv: dict[str, Any],
    tag: str = DEFAULT_AUTOMATION_TAG,
    title_prefix: str = DEFAULT_AUTOMATION_TITLE_PREFIX,
) -> bool:
    """Return True if conversation carries the automation tag or title prefix."""
    if tag and tag in _conversation_tags(conv):
        return True
    annotations = conv.get("annotations") or {}
    title = str(annotations.get("title") or "").strip()
    if title_prefix and title.startswith(title_prefix):
        return True
    return False


def tag_current_conversation(
    client: ConversationServiceClient,
    conversation_id: str,
    tag: str = DEFAULT_AUTOMATION_TAG,
    title_prefix: str = DEFAULT_AUTOMATION_TITLE_PREFIX,
    force: bool = False,
) -> bool:
    """Tag the current conversation with `tag` if it belongs to this automation."""
    if not conversation_id:
        return False

    conv = client.get_conversation(conversation_id)
    if not conv:
        return False

    if not force and not is_automation_conversation(
        conv, tag=tag, title_prefix=title_prefix
    ):
        logger.debug(
            "Skipping tagging conversation %s: does not match automation tag/title.",
            conversation_id,
        )
        return False

    annotations = conv.get("annotations") or {}
    existing_tags = [str(t) for t in (annotations.get("tags") or []) if t]
    if tag in existing_tags:
        return True

    updated_tags = [*existing_tags, tag]
    client.update_conversation(conversation_id, {"tags": updated_tags})
    return True


def cleanup_old_conversations(
    client: ConversationServiceClient,
    older_than_days: float = 3.0,
    current_conversation_id: str = "",
    tag: str = DEFAULT_AUTOMATION_TAG,
    title_prefix: str = DEFAULT_AUTOMATION_TITLE_PREFIX,
    dry_run: bool = False,
    now: datetime | None = None,
) -> CleanupResult:
    """Delete idle, unpinned, unstarred automation conversations older than N days."""
    reference_now = now or datetime.now(timezone.utc)
    cutoff = reference_now - timedelta(days=older_than_days)

    conversations = client.list_conversations(page_size=100, include_archived=True)
    result = CleanupResult(scanned=len(conversations))
    skipped_counts: Counter[str] = Counter()

    for conv in conversations:
        conv_id = str(conv.get("id") or "")
        if not conv_id:
            continue
        if current_conversation_id and conv_id == current_conversation_id:
            skipped_counts["current"] += 1
            continue
        if not is_automation_conversation(conv, tag=tag, title_prefix=title_prefix):
            skipped_counts["unrelated"] += 1
            continue

        result.matched += 1
        annotations = conv.get("annotations") or {}
        if annotations.get("pinned"):
            skipped_counts["pinned"] += 1
            continue
        if annotations.get("starred"):
            skipped_counts["starred"] += 1
            continue

        state = conv.get("state") or {}
        run_state = str(state.get("runState") or "")
        if run_state and run_state != "RUN_STATE_IDLE":
            skipped_counts["not_idle"] += 1
            continue

        metadata = conv.get("metadata") or {}
        created_at = _parse_rfc3339(metadata.get("createTime"))
        if created_at is None:
            skipped_counts["missing_create_time"] += 1
            continue

        if created_at > cutoff:
            skipped_counts["too_recent"] += 1
            continue

        title = str(
            annotations.get("title") or state.get("summary") or conv_id
        ).strip()
        if not dry_run:
            client.delete_conversation(conv_id)
        result.deleted.append(
            {
                "id": conv_id,
                "title": title,
                "createTime": created_at.isoformat(),
            }
        )

    result.skipped = dict(skipped_counts)
    return result


def run_cleanup_from_env(
    older_than_days: float = 3.0,
    tag: str = DEFAULT_AUTOMATION_TAG,
    title_prefix: str = DEFAULT_AUTOMATION_TITLE_PREFIX,
    tag_current: bool = False,
    dry_run: bool = False,
) -> CleanupResult | None:
    """Run conversation cleanup using Antigravity's injected env vars."""
    ls_address = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf_token = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not ls_address or not csrf_token:
        logger.info(
            "ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN not set; skipping conversation cleanup."
        )
        return None

    current_id = os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
    client = ConversationServiceClient(ls_address=ls_address, csrf_token=csrf_token)

    if tag_current and current_id:
        tag_current_conversation(
            client,
            conversation_id=current_id,
            tag=tag,
            title_prefix=title_prefix,
        )

    return cleanup_old_conversations(
        client,
        older_than_days=older_than_days,
        current_conversation_id=current_id,
        tag=tag,
        title_prefix=title_prefix,
        dry_run=dry_run,
    )
