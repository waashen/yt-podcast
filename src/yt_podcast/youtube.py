"""YouTube channel RSS monitoring, interest search, filtering, and transcript extraction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import re
import ssl
from typing import Any, Callable
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

from yt_podcast.config import DiscoveryConfig
from yt_podcast.retry import is_transient_exception, retry_sync
from yt_podcast.state import StateStore

_PERMANENT_TRANSCRIPT_ERRORS = frozenset(
    {
        "TranscriptsDisabled",
        "NoTranscriptFound",
        "VideoUnavailable",
        "AgeRestricted",
        "InvalidVideoId",
        "NoTranscriptAvailable",
    }
)

logger = logging.getLogger(__name__)

ATOM_NS = "http://www.w3.org/2005/Atom"
YT_NS = "http://www.youtube.com/xml/schemas/2015"
MEDIA_NS = "http://search.yahoo.com/mrss/"

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

_CHANNEL_ID_RE = re.compile(r"^UC[0-9A-Za-z_-]{20,}$")
_URL_CHANNEL_RE = re.compile(r"youtube\.com/channel/(UC[0-9A-Za-z_-]{20,})")
_HTML_CHANNEL_PATTERNS = (
    re.compile(r'"externalId"\s*:\s*"(UC[0-9A-Za-z_-]{20,})"'),
    re.compile(r'"channelId"\s*:\s*"(UC[0-9A-Za-z_-]{20,})"'),
    re.compile(r'itemprop="identifier"\s+content="(UC[0-9A-Za-z_-]{20,})"'),
    re.compile(r"youtube\.com/feeds/videos\.xml\?channel_id=(UC[0-9A-Za-z_-]{20,})"),
)


@dataclass(slots=True)
class DiscoveredVideo:
    video_id: str
    title: str
    channel_name: str
    channel_id: str
    url: str
    published_at: datetime
    duration_seconds: int | None = None
    source_type: str = "channel"
    source_query: str = ""
    description: str = ""
    transcript: str = ""
    transcript_language: str = ""

    @property
    def is_short_url(self) -> bool:
        return "/shorts/" in self.url


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def default_http_get(url: str, timeout: int = 20) -> str:
    """Fetch URL content as UTF-8 text using urllib with transient-error retries."""
    ctx = _build_ssl_context()

    def _fetch() -> str:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": _USER_AGENT,
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.read().decode(charset, errors="replace")

    return retry_sync(
        _fetch,
        max_attempts=3,
        base_delay=1.0,
        operation_name=f"HTTP GET {url}",
    )


def extract_channel_id_from_html(html: str) -> str | None:
    """Extract a UC... YouTube channel ID from channel page HTML."""
    for pattern in _HTML_CHANNEL_PATTERNS:
        match = pattern.search(html)
        if match:
            return match.group(1)
    return None


def _normalize_channel_url(channel_input: str) -> str:
    text = channel_input.strip()
    if text.startswith("http://") or text.startswith("https://"):
        return text
    if text.startswith("@"):
        return f"https://www.youtube.com/{text}"
    return f"https://www.youtube.com/@{text}"


def resolve_channel_id(
    channel_input: str,
    state: StateStore | None = None,
    http_get: Callable[[str], str] | None = None,
) -> str:
    """Resolve a UC... channel ID, @handle, or channel URL to a canonical UC... ID."""
    cleaned = channel_input.strip()
    if _CHANNEL_ID_RE.match(cleaned):
        return cleaned

    url_match = _URL_CHANNEL_RE.search(cleaned)
    if url_match:
        return url_match.group(1)

    if state is not None:
        cached = state.get_cached_channel(cleaned)
        if cached is not None:
            return cached[0]

    fetcher = http_get or default_http_get
    target_url = _normalize_channel_url(cleaned)
    channel_id: str | None = None

    try:
        html = fetcher(target_url)
        channel_id = extract_channel_id_from_html(html)
    except Exception as exc:
        logger.debug("HTML channel lookup failed for %s: %s", cleaned, exc)

    if channel_id is None:
        channel_id = _resolve_channel_id_via_ytdlp(target_url)

    if not channel_id:
        raise ValueError(
            f"Could not resolve YouTube channel ID for '{channel_input}'. "
            "Try providing the UC... channel ID directly."
        )

    if state is not None:
        state.cache_channel(cleaned, channel_id)
    return channel_id


def _resolve_channel_id_via_ytdlp(url: str) -> str | None:
    try:
        import yt_dlp
    except ImportError:
        return None

    opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "playlistend": 1,
        "ignoreerrors": True,
        "retries": 3,
        "extractor_retries": 3,
        "socket_timeout": 20,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if isinstance(info, dict):
            cid = info.get("channel_id") or info.get("uploader_id")
            if isinstance(cid, str) and _CHANNEL_ID_RE.match(cid):
                return cid
    except Exception as exc:
        logger.debug("yt-dlp channel resolution failed for %s: %s", url, exc)
    return None


def _parse_iso_datetime(value: str) -> datetime:
    dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_channel_feed_xml(
    xml_text: str, source_query: str = ""
) -> list[DiscoveredVideo]:
    """Parse a YouTube Atom RSS feed XML document into DiscoveredVideo entries."""
    root = ET.fromstring(xml_text)
    channel_title = (root.findtext(f"{{{ATOM_NS}}}title") or "").strip()
    channel_id = (root.findtext(f"{{{YT_NS}}}channelId") or "").strip()

    videos: list[DiscoveredVideo] = []
    for entry in root.findall(f"{{{ATOM_NS}}}entry"):
        video_id = (entry.findtext(f"{{{YT_NS}}}videoId") or "").strip()
        title = (entry.findtext(f"{{{ATOM_NS}}}title") or "").strip()
        published_raw = (entry.findtext(f"{{{ATOM_NS}}}published") or "").strip()
        entry_channel_id = (
            entry.findtext(f"{{{YT_NS}}}channelId") or channel_id
        ).strip()
        author_name = (
            entry.findtext(f"{{{ATOM_NS}}}author/{{{ATOM_NS}}}name") or channel_title
        ).strip()

        link_el = entry.find(f"{{{ATOM_NS}}}link[@rel='alternate']")
        url = (
            link_el.attrib.get("href", "")
            if link_el is not None
            else f"https://www.youtube.com/watch?v={video_id}"
        )

        media_group = entry.find(f"{{{MEDIA_NS}}}group")
        description = ""
        if media_group is not None:
            description = (
                media_group.findtext(f"{{{MEDIA_NS}}}description") or ""
            ).strip()

        if not video_id or not published_raw:
            continue

        videos.append(
            DiscoveredVideo(
                video_id=video_id,
                title=title or video_id,
                channel_name=author_name or "Unknown Channel",
                channel_id=entry_channel_id,
                url=url or f"https://www.youtube.com/watch?v={video_id}",
                published_at=_parse_iso_datetime(published_raw),
                duration_seconds=None,
                source_type="channel",
                source_query=source_query or entry_channel_id,
                description=description,
            )
        )
    return videos


def _fetch_channel_videos_via_ytdlp(
    channel_id: str,
    max_results: int = 3,
    source_query: str = "",
) -> list[DiscoveredVideo]:
    """Fallback channel video listing using yt-dlp on the channel's /videos tab."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required for channel fallback when RSS fails."
        ) from exc

    videos_url = f"https://www.youtube.com/channel/{channel_id}/videos"
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignoreerrors": True,
        "playlistend": max_results,
        "retries": 3,
        "extractor_retries": 3,
        "socket_timeout": 20,
    }

    def _run_extract() -> Any:
        with yt_dlp.YoutubeDL(opts) as ydl:
            return ydl.extract_info(videos_url, download=False)

    result = retry_sync(
        _run_extract,
        max_attempts=2,
        base_delay=1.5,
        operation_name=f"yt-dlp channel {channel_id}",
    )

    if not isinstance(result, dict):
        return []

    fallback_channel_name = str(
        result.get("channel") or result.get("uploader") or result.get("title") or ""
    ).strip()
    entries = result.get("entries") or []
    videos: list[DiscoveredVideo] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        parsed = _parse_ytdlp_entry(
            entry,
            source_type="channel",
            source_query=source_query or channel_id,
        )
        if parsed is None:
            continue
        if not parsed.channel_id:
            parsed.channel_id = channel_id
        if parsed.channel_name == "Unknown Channel" and fallback_channel_name:
            parsed.channel_name = fallback_channel_name
        videos.append(parsed)
        if len(videos) >= max_results:
            break
    return videos


def fetch_channel_videos(
    channel_input: str,
    max_results: int = 3,
    state: StateStore | None = None,
    http_get: Callable[[str], str] | None = None,
    ytdlp_fallback: Callable[[str, int, str], list[DiscoveredVideo]] | None = None,
) -> list[DiscoveredVideo]:
    """Fetch recent videos from a YouTube channel's Atom RSS feed, falling back to yt-dlp."""
    channel_id = resolve_channel_id(channel_input, state=state, http_get=http_get)
    feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    fetcher = http_get or default_http_get
    videos: list[DiscoveredVideo]
    try:
        xml_text = fetcher(feed_url)
        videos = parse_channel_feed_xml(xml_text, source_query=channel_input)
    except Exception as rss_exc:
        logger.warning(
            "RSS feed failed for '%s' (%s): %s. Falling back to yt-dlp.",
            channel_input,
            channel_id,
            rss_exc,
        )
        fallback_fn = ytdlp_fallback or _fetch_channel_videos_via_ytdlp
        try:
            videos = fallback_fn(channel_id, max_results, channel_input)
        except Exception as fallback_exc:
            logger.warning(
                "yt-dlp fallback also failed for '%s' (%s): %s",
                channel_input,
                channel_id,
                fallback_exc,
            )
            raise rss_exc from fallback_exc

    if state is not None and videos:
        state.cache_channel(channel_input, channel_id, videos[0].channel_name)
    return videos[:max_results]


def _parse_ytdlp_entry(
    entry: dict[str, Any],
    source_type: str,
    source_query: str,
    now: datetime | None = None,
) -> DiscoveredVideo | None:
    video_id = entry.get("id")
    if not video_id or not isinstance(video_id, str):
        return None

    published_at: datetime | None = None
    ts = entry.get("timestamp") or entry.get("release_timestamp")
    if isinstance(ts, (int, float)):
        published_at = datetime.fromtimestamp(float(ts), tz=timezone.utc)
    else:
        upload_date = entry.get("upload_date")
        if isinstance(upload_date, str) and len(upload_date) == 8:
            try:
                published_at = datetime.strptime(upload_date, "%Y%m%d").replace(
                    tzinfo=timezone.utc
                )
            except ValueError:
                published_at = None

    if published_at is None:
        published_at = now or datetime.now(timezone.utc)

    duration = entry.get("duration")
    duration_seconds = int(duration) if isinstance(duration, (int, float)) else None
    url = str(entry.get("webpage_url") or f"https://www.youtube.com/watch?v={video_id}")
    channel_name = str(entry.get("channel") or entry.get("uploader") or "Unknown Channel")
    channel_id = str(entry.get("channel_id") or "")
    description = str(entry.get("description") or "").strip()
    title = str(entry.get("title") or video_id).strip()

    return DiscoveredVideo(
        video_id=video_id,
        title=title,
        channel_name=channel_name,
        channel_id=channel_id,
        url=url,
        published_at=published_at,
        duration_seconds=duration_seconds,
        source_type=source_type,
        source_query=source_query,
        description=description,
    )


def search_videos_by_interest(query: str, max_results: int = 5) -> list[DiscoveredVideo]:
    """Search YouTube videos by topic/interest using yt-dlp."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required for interest search. Install it with: pip install yt-dlp"
        ) from exc

    search_expr = f"ytsearch{max_results}:{query}"
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignoreerrors": True,
        "noplaylist": True,
        "retries": 3,
        "extractor_retries": 3,
        "socket_timeout": 20,
    }

    def _run_search() -> Any:
        with yt_dlp.YoutubeDL(opts) as ydl:
            return ydl.extract_info(search_expr, download=False)

    result = retry_sync(
        _run_search,
        max_attempts=3,
        base_delay=1.5,
        operation_name=f"yt-dlp search '{query}'",
    )

    if not isinstance(result, dict):
        return []
    entries = result.get("entries") or []
    videos: list[DiscoveredVideo] = []
    for entry in entries:
        if isinstance(entry, dict):
            parsed = _parse_ytdlp_entry(
                entry, source_type="interest", source_query=query
            )
            if parsed is not None:
                videos.append(parsed)
    return videos


def enrich_video_duration(video: DiscoveredVideo) -> None:
    """Populate duration_seconds (and missing description) via yt-dlp if installed."""
    if video.duration_seconds is not None:
        return
    try:
        import yt_dlp
    except ImportError:
        return

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignoreerrors": True,
        "retries": 3,
        "extractor_retries": 3,
        "socket_timeout": 20,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(video.url, download=False)
        if isinstance(info, dict):
            dur = info.get("duration")
            if isinstance(dur, (int, float)):
                video.duration_seconds = int(dur)
            if not video.description and info.get("description"):
                video.description = str(info["description"]).strip()
    except Exception as exc:
        logger.debug("Could not enrich metadata for %s: %s", video.video_id, exc)


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "get", "how", "i", "if", "in", "into", "is", "it", "its", "like",
    "make", "more", "my", "new", "not", "now", "of", "on", "or", "our", "out",
    "so", "that", "the", "their", "them", "they", "this", "to", "up", "use",
    "using", "vs", "was", "we", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your", "youtube", "video", "watch",
    "subscribe", "http", "https", "www", "com",
})
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]+")


def _extract_topic_tokens(video: DiscoveredVideo) -> set[str]:
    """Extract normalized meaningful topic tokens from a video's title and description."""
    text = f"{video.title} {video.description[:500]}".lower()
    return {
        tok
        for tok in _TOKEN_RE.findall(text)
        if tok not in _STOPWORDS and not tok.isdigit()
    }


def _dice_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    overlap = len(tokens_a & tokens_b)
    return (2.0 * overlap) / (len(tokens_a) + len(tokens_b))


def select_videos_by_recency_and_relatedness(
    videos: list[DiscoveredVideo],
    max_videos: int,
) -> list[DiscoveredVideo]:
    """Select up to max_videos prioritizing recency first, then thematic relatedness.

    Expects ``videos`` sorted newest-first. Anchors on the newest video and greedily
    picks subsequent videos balancing topic overlap with the selected cluster and recency.
    """
    if not videos or max_videos <= 0:
        return []
    if len(videos) <= max_videos:
        return list(videos)

    timestamps = [v.published_at.timestamp() for v in videos]
    min_ts = min(timestamps)
    max_ts = max(timestamps)
    ts_span = max_ts - min_ts

    def _norm_recency(video: DiscoveredVideo) -> float:
        if ts_span <= 0:
            return 1.0
        return (video.published_at.timestamp() - min_ts) / ts_span

    token_cache = {v.video_id: _extract_topic_tokens(v) for v in videos}
    selected: list[DiscoveredVideo] = [videos[0]]
    cluster_tokens = set(token_cache[videos[0].video_id])
    remaining = list(videos[1:])

    while len(selected) < max_videos and remaining:
        best_idx = max(
            range(len(remaining)),
            key=lambda idx: (
                0.65 * _dice_similarity(token_cache[remaining[idx].video_id], cluster_tokens)
                + 0.35 * _norm_recency(remaining[idx]),
                remaining[idx].published_at.timestamp(),
            ),
        )
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        cluster_tokens |= token_cache[chosen.video_id]

    selected.sort(key=lambda v: -v.published_at.timestamp())
    return selected


def filter_videos(
    videos: list[DiscoveredVideo],
    state: StateStore | None,
    lookback_hours: int,
    min_duration_seconds: int,
    max_duration_seconds: int,
    max_videos_total: int,
    now: datetime | None = None,
) -> list[DiscoveredVideo]:
    """Deduplicate and filter videos by seen state, recency, and duration."""
    reference_now = now or datetime.now(timezone.utc)
    cutoff = reference_now - timedelta(hours=lookback_hours)

    deduped: dict[str, DiscoveredVideo] = {}
    for video in videos:
        existing = deduped.get(video.video_id)
        if existing is None or (
            existing.source_type != "channel" and video.source_type == "channel"
        ):
            deduped[video.video_id] = video

    filtered: list[DiscoveredVideo] = []
    for video in deduped.values():
        if state is not None and state.is_video_seen(video.video_id):
            continue
        if video.published_at < cutoff:
            continue
        if video.is_short_url:
            continue
        if video.duration_seconds is not None:
            if video.duration_seconds < min_duration_seconds:
                continue
            if video.duration_seconds > max_duration_seconds:
                continue
        filtered.append(video)

    filtered.sort(
        key=lambda v: (-v.published_at.timestamp(), 0 if v.source_type == "channel" else 1)
    )
    return select_videos_by_recency_and_relatedness(filtered, max_videos_total)


def _extract_transcript_text(raw_transcript: Any) -> tuple[str, str]:
    language = str(getattr(raw_transcript, "language_code", "") or "")
    lines: list[str] = []
    for item in raw_transcript:
        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
        else:
            text = str(getattr(item, "text", "")).strip()
        if text:
            lines.append(text)
    joined = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return joined, language


def fetch_transcript(
    video: DiscoveredVideo,
    languages: list[str],
    max_chars: int = 12000,
) -> tuple[str, str]:
    """Fetch video transcript via youtube-transcript-api, falling back to description."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        logger.warning(
            "youtube-transcript-api is not installed; falling back to video description."
        )
        return video.description[:max_chars], "description"

    def _is_retryable_transcript_error(exc: BaseException) -> bool:
        if type(exc).__name__ in _PERMANENT_TRANSCRIPT_ERRORS:
            return False
        return is_transient_exception(exc)

    def _load() -> Any:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            return YouTubeTranscriptApi.get_transcript(
                video.video_id, languages=languages
            )
        api = YouTubeTranscriptApi()
        return api.fetch(video.video_id, languages=languages)

    try:
        raw = retry_sync(
            _load,
            max_attempts=3,
            base_delay=1.0,
            is_retryable=_is_retryable_transcript_error,
            operation_name=f"fetch transcript {video.video_id}",
        )
        text, lang = _extract_transcript_text(raw)
        if text:
            return text[:max_chars], lang or (languages[0] if languages else "unknown")
    except Exception as exc:
        logger.info(
            "No transcript available for %s (%s); using description fallback.",
            video.video_id,
            exc,
        )

    fallback = video.description[:max_chars] if video.description else video.title
    return fallback, "description"


def discover_and_prepare_videos(
    config: DiscoveryConfig,
    state: StateStore | None = None,
    enrich_channel_durations: bool = True,
) -> list[DiscoveredVideo]:
    """Run channel RSS + interest search discovery, filter, and attach transcripts."""
    collected: list[DiscoveredVideo] = []

    for channel in config.channels:
        try:
            collected.extend(
                fetch_channel_videos(
                    channel,
                    max_results=config.max_results_per_channel,
                    state=state,
                )
            )
        except Exception as exc:
            logger.warning("Failed to fetch channel '%s': %s", channel, exc)

    for interest in config.interests:
        try:
            collected.extend(
                search_videos_by_interest(
                    interest,
                    max_results=config.max_results_per_interest,
                )
            )
        except Exception as exc:
            logger.warning("Failed to search interest '%s': %s", interest, exc)

    # Pre-filter before expensive duration enrichment so seen/old videos are skipped first.
    candidates = filter_videos(
        collected,
        state=state,
        lookback_hours=config.lookback_hours,
        min_duration_seconds=config.min_duration_seconds,
        max_duration_seconds=config.max_duration_seconds,
        max_videos_total=max(config.max_videos_total * 2, config.max_videos_total),
    )

    if enrich_channel_durations:
        for video in candidates:
            if video.duration_seconds is None:
                enrich_video_duration(video)
        candidates = filter_videos(
            candidates,
            state=state,
            lookback_hours=config.lookback_hours,
            min_duration_seconds=config.min_duration_seconds,
            max_duration_seconds=config.max_duration_seconds,
            max_videos_total=config.max_videos_total,
        )
    else:
        candidates = candidates[: config.max_videos_total]

    for video in candidates:
        transcript, lang = fetch_transcript(
            video,
            languages=config.transcript_languages,
            max_chars=config.max_transcript_chars,
        )
        video.transcript = transcript
        video.transcript_language = lang

    return candidates
