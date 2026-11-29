from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import unittest

from yt_podcast.conversations import (
    DEFAULT_AUTOMATION_TAG,
    DEFAULT_AUTOMATION_TITLE_PREFIX,
    ConversationServiceClient,
    cleanup_old_conversations,
    tag_current_conversation,
)


def _make_conv(
    conv_id: str,
    created_at: datetime,
    title: str = "",
    tags: list[str] | None = None,
    meta_tags: list[str] | None = None,
    pinned: bool = False,
    starred: bool = False,
    run_state: str = "RUN_STATE_IDLE",
) -> dict[str, object]:
    return {
        "id": conv_id,
        "metadata": {
            "createTime": created_at.astimezone(timezone.utc).isoformat(),
            "tags": meta_tags or [],
        },
        "annotations": {
            "title": title,
            "tags": tags or [],
            "pinned": pinned,
            "starred": starred,
        },
        "state": {
            "runState": run_state,
            "summary": title or conv_id,
        },
    }


class FakeConversationServer:
    def __init__(self, conversations: list[dict[str, object]]) -> None:
        self.conversations = {str(c["id"]): c for c in conversations}
        self.calls: list[tuple[str, dict[str, str], dict[str, object]]] = []
        self.deleted_ids: list[str] = []

    def __call__(self, url: str, headers: dict[str, str], body: bytes) -> bytes:
        method = url.rsplit("/", 1)[-1]
        payload = json.loads(body.decode("utf-8"))
        self.calls.append((method, headers, payload))

        if method == "ListConversations":
            items = list(self.conversations.values())
            if payload.get("pageToken") == "page-2":
                return json.dumps({"conversations": items[1:]}).encode("utf-8")
            if len(items) > 1 and payload.get("pageSize", 100) <= 100:
                return json.dumps(
                    {"conversations": items[:1], "nextPageToken": "page-2"}
                ).encode("utf-8")
            return json.dumps({"conversations": items}).encode("utf-8")

        if method == "GetConversation":
            cid = str(payload["conversationId"])
            return json.dumps({"conversation": self.conversations.get(cid, {})}).encode(
                "utf-8"
            )

        if method == "UpdateConversation":
            cid = str(payload["conversationId"])
            conv = self.conversations[cid]
            ann = dict(conv.get("annotations") or {})
            ann.update(payload.get("annotations") or {})
            conv["annotations"] = ann
            return json.dumps({"conversation": conv}).encode("utf-8")

        if method == "DeleteConversation":
            cid = str(payload["conversationId"])
            self.deleted_ids.append(cid)
            self.conversations.pop(cid, None)
            return b"{}"

        raise AssertionError(f"Unexpected method: {method}")


class ConversationCleanupTests(unittest.TestCase):
    def test_client_headers_pagination_and_tag_guard(self) -> None:
        now = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
        auto_conv = _make_conv(
            "auto-1",
            created_at=now,
            title=DEFAULT_AUTOMATION_TITLE_PREFIX,
            tags=["existing"],
        )
        manual_conv = _make_conv(
            "manual-1",
            created_at=now,
            title="Manual Coding Session",
        )
        server = FakeConversationServer([auto_conv, manual_conv])
        client = ConversationServiceClient(
            ls_address="127.0.0.1:43210",
            csrf_token="secret-csrf",
            http_post=server,
        )

        listed = client.list_conversations()
        self.assertEqual([c["id"] for c in listed], ["auto-1", "manual-1"])
        _, headers, _ = server.calls[0]
        self.assertEqual(headers["Connect-Protocol-Version"], "1")
        self.assertEqual(headers["x-antigravity-csrf-token"], "secret-csrf")

        # Manual chat must NOT be tagged unless force=True
        self.assertFalse(tag_current_conversation(client, "manual-1"))
        self.assertEqual(server.conversations["manual-1"]["annotations"]["tags"], [])

        # Automation chat gets tagged while preserving existing tags
        self.assertTrue(tag_current_conversation(client, "auto-1"))
        self.assertEqual(
            server.conversations["auto-1"]["annotations"]["tags"],
            ["existing", DEFAULT_AUTOMATION_TAG],
        )

    def test_cleanup_guards_and_dry_run(self) -> None:
        now = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
        old_time = now - timedelta(days=4)
        recent_time = now - timedelta(days=1)

        convs = [
            _make_conv("curr", old_time, tags=[DEFAULT_AUTOMATION_TAG]),
            _make_conv("old-pinned", old_time, tags=[DEFAULT_AUTOMATION_TAG], pinned=True),
            _make_conv("old-starred", old_time, tags=[DEFAULT_AUTOMATION_TAG], starred=True),
            _make_conv(
                "old-running",
                old_time,
                tags=[DEFAULT_AUTOMATION_TAG],
                run_state="RUN_STATE_RUNNING",
            ),
            _make_conv("recent-auto", recent_time, tags=[DEFAULT_AUTOMATION_TAG]),
            _make_conv("old-manual", old_time, title="Debugging bug"),
            _make_conv("old-tagged", old_time, tags=[DEFAULT_AUTOMATION_TAG]),
            _make_conv(
                "old-titled",
                old_time,
                title=f"{DEFAULT_AUTOMATION_TITLE_PREFIX} (Nov 25)",
            ),
        ]
        server = FakeConversationServer(convs)
        client = ConversationServiceClient("127.0.0.1:43210", "tok", http_post=server)

        dry = cleanup_old_conversations(
            client,
            older_than_days=3.0,
            current_conversation_id="curr",
            dry_run=True,
            now=now,
        )
        self.assertEqual([d["id"] for d in dry.deleted], ["old-tagged", "old-titled"])
        self.assertEqual(server.deleted_ids, [])
        self.assertEqual(
            dry.skipped,
            {
                "current": 1,
                "pinned": 1,
                "starred": 1,
                "not_idle": 1,
                "too_recent": 1,
                "unrelated": 1,
            },
        )

        real = cleanup_old_conversations(
            client,
            older_than_days=3.0,
            current_conversation_id="curr",
            dry_run=False,
            now=now,
        )
        self.assertEqual([d["id"] for d in real.deleted], ["old-tagged", "old-titled"])
        self.assertEqual(server.deleted_ids, ["old-tagged", "old-titled"])


if __name__ == "__main__":
    unittest.main()
