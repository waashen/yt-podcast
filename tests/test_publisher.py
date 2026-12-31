from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from yt_podcast.publisher import GitHubPagesPublisher


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


class PublisherTests(unittest.TestCase):
    def test_github_pages_publisher_commits_to_gh_pages_worktree_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.com")

            (repo / ".gitignore").write_text("docs/\n", encoding="utf-8")
            (repo / "README.md").write_text("hello\n", encoding="utf-8")
            _git(repo, "add", ".gitignore", "README.md")
            _git(repo, "commit", "-m", "Initial main commit")
            main_head_before = _git(repo, "rev-parse", "main")

            empty_tree = _git(repo, "hash-object", "-t", "tree", "/dev/null")
            init_pages = _git(repo, "commit-tree", empty_tree, "-m", "Init gh-pages")
            _git(repo, "branch", "gh-pages", init_pages)
            docs_dir = repo / "docs"
            _git(repo, "worktree", "add", str(docs_dir), "gh-pages")

            mp3_src = root / "ep1.mp3"
            mp3_src.write_bytes(b"\xff\xfb\x90\x00" + (b"\x00" * 16))

            pub = GitHubPagesPublisher(
                repo_root=repo,
                output_dir=docs_dir,
                base_url="https://user.github.io/pod",
                auto_push=False,
                git_branch="gh-pages",
            )
            result = pub.publish(
                mp3_path=mp3_src,
                audio_filename="ep1.mp3",
                feed_xml="<rss/>",
                index_html="<html></html>",
                commit_message="Publish episode 1",
            )

            self.assertEqual(result.feed_url, "https://user.github.io/pod/feed.xml")
            self.assertEqual(_git(repo, "rev-parse", "main"), main_head_before)
            self.assertEqual(_git(repo, "status", "--short"), "")

            gh_files = _git(docs_dir, "ls-files").splitlines()
            self.assertIn(".nojekyll", gh_files)
            self.assertIn("feed.xml", gh_files)
            self.assertIn("index.html", gh_files)
            self.assertIn("episodes/ep1.mp3", gh_files)
            self.assertEqual(_git(docs_dir, "log", "-1", "--pretty=%s"), "Publish episode 1")

    def test_github_pages_publisher_retries_transient_git_push(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            docs_dir.mkdir()
            pub = GitHubPagesPublisher(
                repo_root=Path(tmp),
                output_dir=docs_dir,
                base_url="https://user.github.io/pod",
                auto_push=True,
                git_branch="gh-pages",
            )
            calls = 0

            def fake_run_git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise subprocess.CalledProcessError(
                        returncode=128,
                        cmd=["git", *args],
                        stderr="fatal: Could not resolve host: github.com",
                    )
                return subprocess.CompletedProcess(args=["git", *args], returncode=0, stdout="", stderr="")

            with (
                patch.object(pub, "_run_git", side_effect=fake_run_git),
                patch("yt_podcast.retry.time.sleep", return_value=None),
            ):
                pub._push_with_retry("HEAD:gh-pages", docs_dir)
            self.assertEqual(calls, 2)


if __name__ == "__main__":
    unittest.main()
