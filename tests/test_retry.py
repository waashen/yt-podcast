from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import email.message
from pathlib import Path
import sqlite3
import ssl
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import urllib.error

from yt_podcast.config import TTSConfig
from yt_podcast.retry import (
    compute_backoff_delay,
    extract_retry_after_seconds,
    is_transient_exception,
    retry_async,
    retry_sync,
)
from yt_podcast.tts import synthesize_speech
from yt_podcast.youtube import DiscoveredVideo, fetch_transcript


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(
        url="https://example.com",
        code=code,
        msg="err",
        hdrs=headers,
        fp=None,
    )


def _synthetic_mpeg1_frame() -> bytes:
    header = bytes([0xFF, 0xFB, 0x90, 0x00])
    return header + (b"\x00" * 413)


class RetryTests(unittest.TestCase):
    def test_is_transient_exception_classification(self) -> None:
        class NoAudioReceived(Exception):
            pass

        self.assertTrue(is_transient_exception(_http_error(429)))
        self.assertTrue(is_transient_exception(_http_error(503)))
        self.assertTrue(is_transient_exception(urllib.error.URLError("dns error")))
        self.assertTrue(is_transient_exception(TimeoutError("timed out")))
        self.assertTrue(is_transient_exception(NoAudioReceived("no audio")))
        self.assertTrue(
            is_transient_exception(sqlite3.OperationalError("database is locked"))
        )
        self.assertTrue(
            is_transient_exception(RuntimeError("Volcengine TTS error (code=3003): busy"))
        )
        self.assertTrue(
            is_transient_exception(RuntimeError("MiniMax TTS error (status_code=1002): rate limit"))
        )

        # Permanent errors must NOT retry
        self.assertFalse(is_transient_exception(_http_error(401)))
        self.assertFalse(is_transient_exception(_http_error(404)))
        self.assertFalse(is_transient_exception(ValueError("bad config")))
        self.assertFalse(
            is_transient_exception(ssl.SSLError("[SSL: CERTIFICATE_VERIFY_FAILED] bad cert"))
        )
        self.assertFalse(
            is_transient_exception(RuntimeError("Volcengine TTS error (code=3001): Invalid token"))
        )
        self.assertFalse(
            is_transient_exception(RuntimeError("MiniMax TTS error (status_code=1004): Invalid key"))
        )

    def test_retry_sync_backoff_retry_after_and_permanent_fail_fast(self) -> None:
        sleeps: list[float] = []
        calls = 0

        def flaky() -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _http_error(429, retry_after="5")
            if calls == 2:
                raise TimeoutError("timed out")
            return "ok"

        result = retry_sync(
            flaky,
            max_attempts=3,
            base_delay=1.0,
            jitter=0.0,
            sleep_fn=sleeps.append,
        )
        self.assertEqual(result, "ok")
        self.assertEqual(calls, 3)
        self.assertEqual(sleeps, [5.0, 2.0])

        self.assertEqual(extract_retry_after_seconds(_http_error(429, "120")), 60.0)
        self.assertEqual(compute_backoff_delay(2, base_delay=1.0, jitter=0.0), 2.0)

        perm_calls = 0

        def permanent() -> None:
            nonlocal perm_calls
            perm_calls += 1
            raise ValueError("never retry")

        with self.assertRaises(ValueError):
            retry_sync(permanent, max_attempts=4, sleep_fn=sleeps.append)
        self.assertEqual(perm_calls, 1)

    def test_retry_async_and_per_chunk_tts_recovery(self) -> None:
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        attempts = 0

        async def flaky_async() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 2:
                raise ConnectionResetError("reset")
            return "done"

        out = asyncio.run(retry_async(flaky_async, max_attempts=3, sleep_fn=fake_sleep))
        self.assertEqual(out, "done")
        self.assertEqual(attempts, 2)
        self.assertEqual(len(sleeps), 1)

        frame = _synthetic_mpeg1_frame()
        chunk_calls: dict[str, int] = {}

        async def flaky_chunk(text: str, voice: str, rate: str, pitch: str) -> bytes:
            chunk_calls[text] = chunk_calls.get(text, 0) + 1
            if text.startswith("第二") and chunk_calls[text] <= 2:
                raise ConnectionResetError("websocket dropped")
            return frame * 20

        with tempfile.TemporaryDirectory() as tmp:
            out_mp3 = Path(tmp) / "recovered.mp3"
            cfg = TTSConfig(max_chunk_chars=55)
            script = (
                "第一段测试文本，用于验证第一块合成正常完成后不会因为第二块抖动而重来。"
                "第二段测试文本，故意触发两次瞬时网络中断然后再成功返回音频数据。"
            )
            with patch("yt_podcast.retry.asyncio.sleep", side_effect=fake_sleep):
                duration = synthesize_speech(
                    script, out_mp3, tts_config=cfg, chunk_synthesizer=flaky_chunk
                )
            self.assertGreater(duration, 0)
            self.assertTrue(out_mp3.is_file())
            counts = list(chunk_calls.values())
            self.assertEqual(counts[0], 1)
            self.assertEqual(counts[1], 3)

    def test_fetch_transcript_retries_transient_but_skips_permanent(self) -> None:
        video = DiscoveredVideo(
            video_id="vid_t1",
            title="Test Video",
            channel_name="Chan",
            channel_id="UC1",
            url="https://www.youtube.com/watch?v=vid_t1",
            published_at=datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
            description="Fallback description.",
        )

        class NoTranscriptFound(Exception):
            pass

        calls = 0

        class FakeTranscriptAPI:
            @staticmethod
            def get_transcript(video_id: str, languages: list[str]) -> list[dict[str, str]]:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise TimeoutError("transient timeout")
                return [{"text": "Recovered transcript text."}]

        fake_mod = types.ModuleType("youtube_transcript_api")
        fake_mod.YouTubeTranscriptApi = FakeTranscriptAPI  # type: ignore[attr-defined]

        with (
            patch.dict(sys.modules, {"youtube_transcript_api": fake_mod}),
            patch("yt_podcast.retry.time.sleep", return_value=None),
        ):
            text, lang = fetch_transcript(video, languages=["en"])
        self.assertEqual(calls, 2)
        self.assertEqual(text, "Recovered transcript text.")
        self.assertEqual(lang, "en")

        perm_calls = 0

        class MissingTranscriptAPI:
            @staticmethod
            def get_transcript(video_id: str, languages: list[str]) -> list[dict[str, str]]:
                nonlocal perm_calls
                perm_calls += 1
                raise NoTranscriptFound("no captions")

        fake_mod.YouTubeTranscriptApi = MissingTranscriptAPI  # type: ignore[attr-defined]
        with (
            patch.dict(sys.modules, {"youtube_transcript_api": fake_mod}),
            patch("yt_podcast.retry.time.sleep", return_value=None),
        ):
            text2, lang2 = fetch_transcript(video, languages=["en"])
        self.assertEqual(perm_calls, 1)
        self.assertEqual(text2, "Fallback description.")
        self.assertEqual(lang2, "description")


if __name__ == "__main__":
    unittest.main()
