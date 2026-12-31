"""Publishing backends for podcast MP3 audio, RSS feed.xml, and index.html."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Protocol

from yt_podcast.config import AppConfig
from yt_podcast.retry import retry_sync

logger = logging.getLogger(__name__)

_TRANSIENT_GIT_MARKERS = (
    "could not resolve host",
    "connection reset",
    "connection timed out",
    "timed out",
    "rpc failed",
    "the remote end hung up",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "internal server error",
    "tls",
    "ssl_error_syscall",
)


def _git_error_output(exc: BaseException) -> str:
    if not isinstance(exc, subprocess.CalledProcessError):
        return str(exc)
    return f"{exc.stderr or ''}\n{exc.stdout or ''}".strip()


def _is_transient_git_push_error(exc: BaseException) -> bool:
    if not isinstance(exc, subprocess.CalledProcessError):
        return False
    combined = _git_error_output(exc).lower()
    return any(marker in combined for marker in _TRANSIENT_GIT_MARKERS)


@dataclass(slots=True)
class PublishResult:
    feed_url: str
    page_url: str
    audio_url: str
    details: str


class Publisher(Protocol):
    def audio_url_for(self, audio_filename: str) -> str:
        """Compute the public enclosure URL for a generated MP3 file."""

    def publish(
        self,
        mp3_path: Path | None,
        audio_filename: str | None,
        feed_xml: str,
        index_html: str,
        commit_message: str,
    ) -> PublishResult:
        """Publish audio + feed.xml + index.html to the target backend."""


class LocalPublisher:
    """Writes episodes/*.mp3, feed.xml, and index.html to output_dir."""

    def __init__(self, output_dir: Path, base_url: str) -> None:
        self.output_dir = Path(output_dir)
        self.base_url = base_url.rstrip("/")

    def audio_url_for(self, audio_filename: str) -> str:
        return f"{self.base_url}/episodes/{audio_filename}"

    def _write_files(
        self,
        mp3_path: Path | None,
        audio_filename: str | None,
        feed_xml: str,
        index_html: str,
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        episodes_dir = self.output_dir / "episodes"
        episodes_dir.mkdir(parents=True, exist_ok=True)

        if mp3_path is not None and audio_filename:
            dest_mp3 = episodes_dir / audio_filename
            if mp3_path.resolve() != dest_mp3.resolve():
                shutil.copy2(mp3_path, dest_mp3)

        (self.output_dir / "feed.xml").write_text(feed_xml, encoding="utf-8")
        (self.output_dir / "index.html").write_text(index_html, encoding="utf-8")

    def publish(
        self,
        mp3_path: Path | None,
        audio_filename: str | None,
        feed_xml: str,
        index_html: str,
        commit_message: str,
    ) -> PublishResult:
        self._write_files(mp3_path, audio_filename, feed_xml, index_html)
        audio_url = self.audio_url_for(audio_filename) if audio_filename else ""
        return PublishResult(
            feed_url=f"{self.base_url}/feed.xml",
            page_url=f"{self.base_url}/",
            audio_url=audio_url,
            details=f"Wrote static podcast site to {self.output_dir}",
        )


class GitHubPagesPublisher(LocalPublisher):
    """Writes static site files into output_dir and commits/pushes via git."""

    def __init__(
        self,
        repo_root: Path,
        output_dir: Path,
        base_url: str,
        auto_push: bool = False,
        git_remote: str = "origin",
        git_branch: str = "main",
    ) -> None:
        super().__init__(output_dir=output_dir, base_url=base_url)
        self.repo_root = Path(repo_root)
        self.auto_push = auto_push
        self.git_remote = git_remote
        self.git_branch = git_branch

    def _run_git(
        self, *args: str, cwd: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=str(cwd or self.repo_root),
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()
            if detail:
                logger.warning("git %s failed: %s", " ".join(args), detail)
            raise

    def _push_with_retry(self, push_ref: str, git_cwd: Path) -> None:
        rebased_once = False

        def _do_push() -> None:
            nonlocal rebased_once
            try:
                self._run_git("push", self.git_remote, push_ref, cwd=git_cwd)
            except subprocess.CalledProcessError as exc:
                err_lower = _git_error_output(exc).lower()
                if (
                    not rebased_once
                    and ("fetch first" in err_lower or "non-fast-forward" in err_lower)
                ):
                    rebased_once = True
                    logger.warning(
                        "git push rejected (non-fast-forward); rebasing %s/%s and retrying.",
                        self.git_remote,
                        self.git_branch,
                    )
                    self._run_git(
                        "pull", "--rebase", self.git_remote, self.git_branch, cwd=git_cwd
                    )
                    self._run_git("push", self.git_remote, push_ref, cwd=git_cwd)
                    return
                raise

        retry_sync(
            _do_push,
            max_attempts=3,
            base_delay=2.0,
            is_retryable=_is_transient_git_push_error,
            operation_name=f"git push {self.git_remote} {push_ref}",
        )

    def publish(
        self,
        mp3_path: Path | None,
        audio_filename: str | None,
        feed_xml: str,
        index_html: str,
        commit_message: str,
    ) -> PublishResult:
        self._write_files(mp3_path, audio_filename, feed_xml, index_html)
        (self.output_dir / ".nojekyll").touch()

        is_worktree = (self.output_dir / ".git").exists()
        git_cwd = self.output_dir if is_worktree else self.repo_root

        if is_worktree:
            self._run_git("add", "-A", ".", cwd=git_cwd)
        else:
            self._run_git("add", str(self.output_dir), cwd=git_cwd)

        diff = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=str(git_cwd),
            check=False,
        )
        if diff.returncode != 0:
            self._run_git("commit", "-m", commit_message, cwd=git_cwd)
            status_note = f"Committed to git ({self.output_dir})"
        else:
            status_note = "No git changes to commit"

        if self.auto_push:
            push_ref = f"HEAD:{self.git_branch}" if is_worktree else self.git_branch
            self._push_with_retry(push_ref, git_cwd)
            status_note += f" and pushed to {self.git_remote}/{self.git_branch}"

        audio_url = self.audio_url_for(audio_filename) if audio_filename else ""
        return PublishResult(
            feed_url=f"{self.base_url}/feed.xml",
            page_url=f"{self.base_url}/",
            audio_url=audio_url,
            details=status_note,
        )


class S3Publisher(LocalPublisher):
    """Uploads MP3, feed.xml, and index.html to S3 / Cloudflare R2 via boto3."""

    def __init__(
        self,
        output_dir: Path,
        base_url: str,
        bucket: str,
        prefix: str = "",
        endpoint_url: str | None = None,
        region_name: str = "auto",
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
    ) -> None:
        super().__init__(output_dir=output_dir, base_url=base_url)
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.endpoint_url = endpoint_url or None
        self.region_name = region_name
        self.access_key_id = access_key_id
        self.secret_access_key = secret_access_key

    def _s3_key(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def publish(
        self,
        mp3_path: Path | None,
        audio_filename: str | None,
        feed_xml: str,
        index_html: str,
        commit_message: str,
    ) -> PublishResult:
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is required for S3/R2 publishing. Install it with: pip install boto3"
            ) from exc

        # Keep local output_dir synchronized as well
        self._write_files(mp3_path, audio_filename, feed_xml, index_html)

        client_kwargs: dict[str, object] = {"region_name": self.region_name}
        if self.endpoint_url:
            client_kwargs["endpoint_url"] = self.endpoint_url
        if self.access_key_id and self.secret_access_key:
            client_kwargs["aws_access_key_id"] = self.access_key_id
            client_kwargs["aws_secret_access_key"] = self.secret_access_key
        try:
            from botocore.config import Config as BotoConfig

            client_kwargs["config"] = BotoConfig(
                retries={"max_attempts": 4, "mode": "standard"}
            )
        except ImportError:
            pass

        client = boto3.client("s3", **client_kwargs)

        if mp3_path is not None and audio_filename:
            mp3_key = self._s3_key(f"episodes/{audio_filename}")
            retry_sync(
                lambda: client.upload_file(
                    str(mp3_path),
                    self.bucket,
                    mp3_key,
                    ExtraArgs={"ContentType": "audio/mpeg"},
                ),
                max_attempts=3,
                base_delay=1.5,
                operation_name=f"S3 upload {mp3_key}",
            )

        feed_key = self._s3_key("feed.xml")
        retry_sync(
            lambda: client.put_object(
                Bucket=self.bucket,
                Key=feed_key,
                Body=feed_xml.encode("utf-8"),
                ContentType="application/rss+xml; charset=utf-8",
            ),
            max_attempts=3,
            base_delay=1.5,
            operation_name=f"S3 put_object {feed_key}",
        )
        index_key = self._s3_key("index.html")
        retry_sync(
            lambda: client.put_object(
                Bucket=self.bucket,
                Key=index_key,
                Body=index_html.encode("utf-8"),
                ContentType="text/html; charset=utf-8",
            ),
            max_attempts=3,
            base_delay=1.5,
            operation_name=f"S3 put_object {index_key}",
        )

        audio_url = self.audio_url_for(audio_filename) if audio_filename else ""
        return PublishResult(
            feed_url=f"{self.base_url}/feed.xml",
            page_url=f"{self.base_url}/",
            audio_url=audio_url,
            details=f"Uploaded podcast artifacts to s3://{self.bucket}/{self.prefix}".rstrip("/"),
        )


def create_publisher(config: AppConfig) -> Publisher:
    """Build the configured publishing backend."""
    pub = config.publishing
    base_url = config.podcast.base_url
    if pub.backend == "local":
        return LocalPublisher(output_dir=pub.output_dir, base_url=base_url)
    if pub.backend == "github_pages":
        return GitHubPagesPublisher(
            repo_root=config.project_root,
            output_dir=pub.output_dir,
            base_url=base_url,
            auto_push=pub.auto_push,
            git_remote=pub.git_remote,
            git_branch=pub.git_branch,
        )
    if pub.backend == "s3":
        bucket = os.environ.get("S3_BUCKET", "").strip()
        if not bucket:
            raise RuntimeError(
                "S3_BUCKET environment variable must be set when publishing.backend = 's3'."
            )
        return S3Publisher(
            output_dir=pub.output_dir,
            base_url=base_url,
            bucket=bucket,
            prefix=os.environ.get("S3_PREFIX", ""),
            endpoint_url=os.environ.get("S3_ENDPOINT_URL"),
            region_name=os.environ.get("S3_REGION", "auto"),
            access_key_id=os.environ.get("S3_ACCESS_KEY_ID"),
            secret_access_key=os.environ.get("S3_SECRET_ACCESS_KEY"),
        )
    raise ValueError(f"Unsupported publishing backend: {pub.backend}")
