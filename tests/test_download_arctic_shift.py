import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import scripts.download_arctic_shift as downloader_module
from scripts.download_arctic_shift import (
    APIError,
    APIPage,
    ArcticShiftClient,
    ArchiveDownloader,
    ArchiveStore,
    DuplicateConflictError,
    HttpResponse,
    QueryTimeoutError,
    RecordValidationError,
    TerminalProgress,
    TransientAPIError,
    UnresolvedWindowError,
    _new_manifest,
    build_parser,
    finalize_run,
    is_in_window,
    sha256_file,
    update_manifest,
    validate_record,
)


SUBREDDIT = "imgoingtohellforthis2"


def make_record(identifier, timestamp, kind="posts", **extra):
    row = {
        "id": identifier,
        "subreddit": SUBREDDIT,
        "created_utc": timestamp,
        "author": "[deleted]",
        "title" if kind == "posts" else "body": "[removed]",
    }
    row.update(extra)
    return row


class FakeClient:
    def __init__(self, records=None, limit=100, fail_on_call=None):
        self.records = records or {"posts": [], "comments": []}
        self.limit = limit
        self.fail_on_call = fail_on_call
        self.calls = []

    def search(self, kind, subreddit, lower_ms, upper_ms, limit):
        self.calls.append((kind, lower_ms, upper_ms))
        if self.fail_on_call == len(self.calls):
            raise TransientAPIError("synthetic interruption", 1)
        candidates = [
            row
            for row in self.records.get(kind, [])
            if (lower_ms - 1) < row["created_utc"] * 1000 < upper_ms
        ]
        candidates.sort(key=lambda row: (row["created_utc"], row.get("id", "")))
        return APIPage(candidates[:limit], 1)


class DownloadArcticShiftTests(unittest.TestCase):
    def test_timestamp_window_is_start_inclusive_end_exclusive(self):
        self.assertTrue(is_in_window(1.0, 1000, 2000))
        self.assertTrue(is_in_window(1.999, 1000, 2000))
        self.assertFalse(is_in_window(0.999, 1000, 2000))
        self.assertFalse(is_in_window(2.0, 1000, 2000))

    def test_identical_duplicate_ids_are_counted_but_written_once(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            record = validate_record(make_record("a1", 0.001), SUBREDDIT, "posts")
            store.ensure_windows("posts", 0, 1000, 1)
            store.commit_window("posts", 0, 1000, [record, record], 2, 0, 1)
            summary = store.kind_summary("posts")
            self.assertEqual(summary["unique_records"], 1)
            self.assertEqual(summary["duplicate_records"], 1)
            store.close()

    def test_conflicting_duplicate_ids_are_reported_and_block_the_window(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            store.ensure_windows("posts", 0, 2000, 1)
            original = validate_record(
                make_record("a1", 0.001, title="original"), SUBREDDIT, "posts"
            )
            changed = validate_record(
                make_record("a1", 1.001, title="changed"), SUBREDDIT, "posts"
            )
            store.commit_window("posts", 0, 1000, [original], 1, 0, 1)
            with self.assertRaises(DuplicateConflictError):
                store.commit_window("posts", 1000, 2000, [changed], 1, 0, 1)
            summary = store.kind_summary("posts")
            self.assertEqual(summary["conflicting_duplicate_ids"], 1)
            self.assertEqual(summary["windows"].get("pending"), 1)
            store.close()

    def test_malformed_records_are_reported_and_not_committed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            malformed = {"subreddit": SUBREDDIT, "created_utc": 0.01}
            client = FakeClient({"posts": [malformed]})
            downloader = ArchiveDownloader(SUBREDDIT, 0, 100, 1, 100, store, client)
            with self.assertRaises(RecordValidationError):
                downloader.run()
            summary = store.kind_summary("posts")
            self.assertEqual(summary["unique_records"], 0)
            self.assertEqual(summary["malformed_records"], 1)
            self.assertEqual(summary["windows"].get("pending"), 1)
            store.close()

    def test_capped_responses_are_subdivided_until_each_window_fits(self):
        rows = {
            "posts": [
                make_record("a1", 0.010),
                make_record("a2", 0.020),
                make_record("a3", 0.080),
            ],
            "comments": [],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            client = FakeClient(rows, limit=2)
            downloader = ArchiveDownloader(SUBREDDIT, 0, 100, 1, 2, store, client)
            downloader.run()
            summary = store.kind_summary("posts")
            self.assertEqual(summary["unique_records"], 3)
            self.assertGreater(len(client.calls), 2)
            self.assertGreater(summary["windows"].get("split", 0), 0)
            self.assertGreaterEqual(summary["windows"].get("complete", 0), 3)
            store.close()

    def test_persistent_same_timestamp_cap_is_reported_as_unresolved(self):
        rows = {
            "posts": [
                make_record("a1", 0.0005),
                make_record("a2", 0.0005),
                make_record("a3", 0.0005),
            ],
            "comments": [],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            downloader = ArchiveDownloader(
                SUBREDDIT, 0, 1, 1, 2, store, FakeClient(rows, limit=2)
            )
            with self.assertRaises(UnresolvedWindowError):
                downloader.run()
            self.assertEqual(store.kind_summary("posts")["windows"].get("unresolved"), 1)
            self.assertFalse(store.all_windows_complete())
            store.close()

    def test_finalization_rejects_pending_and_unresolved_windows(self):
        for status in ("pending", "unresolved"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                run_dir = root / ".staging" / "run"
                run_dir.mkdir(parents=True)
                store = ArchiveStore(run_dir / "checkpoint.sqlite3")
                store.ensure_windows("posts", 0, 1000, 1)
                store.ensure_windows("comments", 0, 1000, 1)
                if status == "unresolved":
                    store.connection.execute(
                        "UPDATE windows SET status='unresolved' WHERE kind='posts'"
                    )
                    store.connection.commit()
                with self.assertRaises(UnresolvedWindowError):
                    finalize_run(
                        run_dir,
                        root,
                        SUBREDDIT,
                        store,
                        _new_manifest(SUBREDDIT, "run", 0, 1000, 1, 100),
                    )
                self.assertFalse((root / SUBREDDIT).exists())
                store.close()

    def test_interrupted_window_remains_pending_and_resumes_from_checkpoint(self):
        rows = {
            "posts": [
                make_record("a1", 0.001),
                make_record("a2", 3600.0),
            ],
            "comments": [],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "checkpoint.sqlite3"
            store = ArchiveStore(checkpoint)
            client = FakeClient(rows, fail_on_call=2)
            downloader = ArchiveDownloader(SUBREDDIT, 0, 3600001, 1, 100, store, client)
            with self.assertRaises(TransientAPIError):
                downloader.run()
            self.assertEqual(store.kind_summary("posts")["unique_records"], 1)
            self.assertEqual(store.kind_summary("posts")["windows"].get("complete"), 1)
            self.assertEqual(store.kind_summary("posts")["windows"].get("pending"), 1)
            store.close()

            resumed_store = ArchiveStore(checkpoint)
            resumed_client = FakeClient(rows)
            resumed = ArchiveDownloader(
                SUBREDDIT, 0, 3600001, 1, 100, resumed_store, resumed_client
            )
            resumed.run()
            self.assertEqual(resumed_store.kind_summary("posts")["unique_records"], 2)
            self.assertEqual(resumed_client.calls[0], ("posts", 3600000, 3600001))
            self.assertEqual(resumed_store.kind_summary("posts")["windows"].get("complete"), 2)
            resumed_store.close()

    def test_interrupted_finalization_resumes_after_one_archive_is_promoted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_dir = root / ".staging" / "run"
            run_dir.mkdir(parents=True)
            store = ArchiveStore(run_dir / "checkpoint.sqlite3")
            store.ensure_windows("posts", 0, 1000, 1)
            store.ensure_windows("comments", 0, 1000, 1)
            post = validate_record(make_record("a1", 0.010), SUBREDDIT, "posts")
            comment = validate_record(
                make_record("c1", 0.020, kind="comments", parent_id="t1_a1", link_id="t3_b2"),
                SUBREDDIT,
                "comments",
            )
            store.commit_window("posts", 0, 1000, [post], 1, 0, 1)
            store.commit_window("comments", 0, 1000, [comment], 1, 0, 1)
            manifest = _new_manifest(SUBREDDIT, "run", 0, 1000, 1, 100)
            real_promote = downloader_module._copy_without_overwrite

            def interrupt_before_posts(source, destination, expected_sha256):
                if destination.name.endswith("_posts.jsonl"):
                    raise OSError("synthetic interruption after comments promotion")
                real_promote(source, destination, expected_sha256)

            with patch.object(
                downloader_module, "_copy_without_overwrite", side_effect=interrupt_before_posts
            ):
                with self.assertRaises(OSError):
                    finalize_run(run_dir, root, SUBREDDIT, store, manifest)

            comments_path = root / SUBREDDIT / "r_{}_comments.jsonl".format(SUBREDDIT)
            original_bytes = comments_path.read_bytes()
            finalize_run(run_dir, root, SUBREDDIT, store, manifest)
            self.assertEqual(comments_path.read_bytes(), original_bytes)
            self.assertTrue((root / SUBREDDIT / "r_{}_posts.jsonl".format(SUBREDDIT)).exists())
            store.close()

    def test_resume_never_mutates_existing_archive_with_legacy_hardlink(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_dir = root / ".staging" / "run"
            run_dir.mkdir(parents=True)
            store = ArchiveStore(run_dir / "checkpoint.sqlite3")
            store.ensure_windows("posts", 0, 1000, 1)
            store.ensure_windows("comments", 0, 1000, 1)
            current_comment = validate_record(
                make_record("c1", 0.020, kind="comments", body="current"),
                SUBREDDIT,
                "comments",
            )
            store.commit_window("posts", 0, 1000, [], 0, 0, 1)
            store.commit_window("comments", 0, 1000, [current_comment], 1, 0, 1)

            output_dir = root / SUBREDDIT
            output_dir.mkdir()
            archive_path = output_dir / "r_{}_comments.jsonl".format(SUBREDDIT)
            legacy_part = run_dir / "comments.jsonl.part"
            old_record = make_record("c1", 0.020, kind="comments", body="previous")
            original_bytes = (json.dumps(old_record, separators=(",", ":")) + "\n").encode("utf-8")
            legacy_part.write_bytes(original_bytes)
            os.link(str(legacy_part), str(archive_path))

            with self.assertRaises(FileExistsError):
                finalize_run(
                    run_dir,
                    root,
                    SUBREDDIT,
                    store,
                    _new_manifest(SUBREDDIT, "run", 0, 1000, 1, 100),
                )
            self.assertEqual(archive_path.read_bytes(), original_bytes)
            self.assertEqual(legacy_part.read_bytes(), original_bytes)
            store.close()

    def test_persisted_duplicate_conflict_blocks_finalization(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_dir = root / ".staging" / "run"
            run_dir.mkdir(parents=True)
            checkpoint = run_dir / "checkpoint.sqlite3"
            store = ArchiveStore(checkpoint)
            store.ensure_windows("posts", 0, 2000, 1)
            store.ensure_windows("comments", 0, 2000, 1)
            original = validate_record(
                make_record("a1", 0.001, title="original"), SUBREDDIT, "posts"
            )
            changed = validate_record(
                make_record("a1", 1.001, title="changed"), SUBREDDIT, "posts"
            )
            store.commit_window("posts", 0, 1000, [original], 1, 0, 1)
            with self.assertRaises(DuplicateConflictError):
                store.commit_window("posts", 1000, 2000, [changed], 1, 0, 1)
            store.connection.execute(
                "UPDATE windows SET status='complete' WHERE kind='posts'"
            )
            store.connection.commit()
            store.commit_window("comments", 0, 2000, [], 0, 0, 1)
            store.close()

            resumed_store = ArchiveStore(checkpoint)
            with self.assertRaisesRegex(DuplicateConflictError, "previously recorded"):
                finalize_run(
                    run_dir,
                    root,
                    SUBREDDIT,
                    resumed_store,
                    _new_manifest(SUBREDDIT, "run", 0, 2000, 1, 100),
                )
            self.assertFalse((root / SUBREDDIT).exists())
            resumed_store.close()

    def test_comment_relationship_problems_and_archive_timestamp_stats_are_aggregated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_dir = root / ".staging" / "run"
            run_dir.mkdir(parents=True)
            store = ArchiveStore(run_dir / "checkpoint.sqlite3")
            store.ensure_windows("posts", 0, 1000, 1)
            store.ensure_windows("comments", 0, 1000, 1)
            comments = [
                make_record("c1", 0.010, kind="comments", parent_id="t1_a1", link_id="t3_b2"),
                make_record("c2", 0.020, kind="comments"),
                make_record("c3", 0.030, kind="comments", parent_id="t9_bad", link_id="t1_a1"),
                make_record("c4", 0.040, kind="comments", parent_id=None, link_id=""),
            ]
            validated = [
                validate_record(comment, SUBREDDIT, "comments") for comment in comments
            ]
            store.commit_window("posts", 0, 1000, [], 0, 0, 1)
            store.commit_window("comments", 0, 1000, validated, 4, 0, 1)
            manifest = _new_manifest(SUBREDDIT, "run", 0, 1000, 1, 100)
            finalize_run(run_dir, root, SUBREDDIT, store, manifest)

            self.assertEqual(
                manifest["comment_relationship_fields"],
                {
                    "records_checked": 4,
                    "parent_id": {"missing": 2, "malformed": 1},
                    "link_id": {"missing": 2, "malformed": 1},
                },
            )
            timestamps = manifest["archives"]["comments"]["observed_timestamps_utc"]
            self.assertEqual(timestamps["minimum"], "1970-01-01T00:00:00.010000Z")
            self.assertEqual(timestamps["maximum"], "1970-01-01T00:00:00.040000Z")
            empty_range = manifest["archives"]["posts"]["observed_timestamps_utc"]
            self.assertEqual(empty_range, {"minimum": None, "maximum": None})
            saved_comments = [
                json.loads(line)
                for line in (root / SUBREDDIT / "r_{}_comments.jsonl".format(SUBREDDIT))
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(saved_comments), 4)
            self.assertEqual(saved_comments[2]["parent_id"], "t9_bad")
            store.close()

    def test_terminal_progress_reports_aggregate_counts_without_record_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            store.ensure_windows("posts", 0, 3600001, 1)
            store.ensure_windows("comments", 0, 1000, 1)
            record = validate_record(
                make_record("a1", 0.010, title="must not appear"), SUBREDDIT, "posts"
            )
            store.commit_window("posts", 0, 3600000, [record], 1, 0, 1)
            times = iter((0.0, 1.0, 2.0))
            output = io.StringIO()
            progress = TerminalProgress(store, stream=output, monotonic=lambda: next(times))
            progress.update()
            progress.finish()
            text = output.getvalue()
            self.assertIn("completed windows 1", text)
            self.assertIn("pending 2", text)
            self.assertIn("unique records 1", text)
            self.assertIn("requests 1", text)
            self.assertIn("elapsed 00:00:02", text)
            self.assertNotIn("must not appear", text)
            self.assertNotIn("a1", text)
            store.close()

    def test_final_archives_preserve_fields_have_checksums_and_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_dir = root / ".staging" / "run-one"
            run_dir.mkdir(parents=True)
            store = ArchiveStore(run_dir / "checkpoint.sqlite3")
            store.ensure_windows("posts", 0, 1000, 1)
            store.ensure_windows("comments", 0, 1000, 1)
            post = validate_record(
                make_record("a1", 0.010, title="[removed]", selftext="[deleted]"),
                SUBREDDIT,
                "posts",
            )
            store.commit_window("posts", 0, 1000, [post], 1, 0, 1)
            store.commit_window("comments", 0, 1000, [], 0, 0, 1)
            manifest = _new_manifest(SUBREDDIT, "run-one", 0, 1000, 1, 100)
            finalize_run(run_dir, root, SUBREDDIT, store, manifest)

            archive = root / SUBREDDIT / "r_{}_posts.jsonl".format(SUBREDDIT)
            checksum, size = sha256_file(archive)
            self.assertEqual(checksum, manifest["archives"]["posts"]["sha256"])
            self.assertEqual(size, manifest["archives"]["posts"]["bytes"])
            saved = json.loads(archive.read_text(encoding="utf-8").strip())
            self.assertEqual(saved["selftext"], "[deleted]")
            self.assertEqual(saved["title"], "[removed]")
            self.assertEqual(
                manifest["archives"]["posts"]["observed_timestamps_utc"],
                {
                    "minimum": "1970-01-01T00:00:00.010000Z",
                    "maximum": "1970-01-01T00:00:00.010000Z",
                },
            )

            other_dir = root / ".staging" / "run-two"
            other_dir.mkdir(parents=True)
            other_store = ArchiveStore(other_dir / "checkpoint.sqlite3")
            other_store.ensure_windows("posts", 0, 1000, 1)
            other_store.ensure_windows("comments", 0, 1000, 1)
            other_post = validate_record(
                make_record("a1", 0.010, title="different"),
                SUBREDDIT,
                "posts",
            )
            other_store.commit_window("posts", 0, 1000, [other_post], 1, 0, 1)
            other_store.commit_window("comments", 0, 1000, [], 0, 0, 1)
            with self.assertRaises(FileExistsError):
                finalize_run(
                    other_dir,
                    root,
                    SUBREDDIT,
                    other_store,
                    _new_manifest(SUBREDDIT, "run-two", 0, 1000, 1, 100),
                )
            store.close()
            other_store.close()

    def test_rate_limit_header_is_honored_without_network_access(self):
        responses = [
            HttpResponse(429, {"X-RateLimit-Reset": "2"}, b""),
            HttpResponse(200, {}, json.dumps({"data": []}).encode("utf-8")),
        ]
        sleeps = []
        requests = []

        def transport(url, timeout, headers):
            requests.append((url, timeout, headers))
            return responses.pop(0)

        client = ArcticShiftClient(
            transport=transport,
            max_retries=1,
            request_interval=0,
            sleeper=sleeps.append,
        )
        page = client.search("comments", SUBREDDIT, 1000, 2000, 10)
        self.assertEqual(list(page.records), [])
        self.assertEqual(page.attempts, 2)
        self.assertEqual(sleeps, [2.0])
        params = parse_qs(urlparse(requests[0][0]).query)
        self.assertEqual(params["subreddit"], [SUBREDDIT])
        self.assertEqual(params["after"], ["999"])
        self.assertEqual(params["before"], ["2000"])
        self.assertEqual(params["limit"], ["10"])
        self.assertEqual(params["sort"], ["asc"])

    def test_http_422_query_timeout_subdivides_window_without_retrying(self):
        timeout = HttpResponse(
            422,
            {"Content-Type": "application/json"},
            json.dumps({"data": None, "error": "Query timed out"}).encode("utf-8"),
        )
        success = HttpResponse(
            200,
            {"Content-Type": "application/json"},
            json.dumps({"data": []}).encode("utf-8"),
        )
        responses = [timeout, success, success, success]
        requests = []

        def transport(url, _timeout_seconds, _headers):
            requests.append((url, _timeout_seconds, _headers))
            return responses.pop(0)

        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            client = ArcticShiftClient(
                transport=transport,
                max_retries=5,
                request_interval=0,
            )
            downloader = ArchiveDownloader(
                SUBREDDIT, 0, 3600000, 1, 100, store, client
            )
            downloader.run()

            posts = store.kind_summary("posts")
            self.assertEqual(posts["windows"].get("split"), 1)
            self.assertEqual(posts["windows"].get("complete"), 2)
            self.assertEqual(posts["requests"], 3)
            self.assertEqual(store.kind_summary("comments")["requests"], 1)
            self.assertEqual(len(requests), 4)
            first_child = parse_qs(urlparse(requests[1][0]).query)
            self.assertEqual(first_child["before"], ["1800000"])
            store.close()

    def test_slow_down_422_retries_then_counts_retry_in_manifest(self):
        timeout = HttpResponse(
            422,
            {
                "Content-Type": "application/json",
                "x-ratelimit-reset": "36",
                "x-ratelimit-reset-at": "1796588400000",
            },
            b'{"data":null,"error":"Timeout. Maybe slow down a bit"}',
        )
        success = HttpResponse(
            200,
            {"Content-Type": "application/json"},
            b'{"data":[]}',
        )
        responses = [timeout, success, success]
        sleeps = []
        requests = []
        client = ArcticShiftClient(
            transport=lambda url, timeout_seconds, headers: (
                requests.append((url, timeout_seconds, headers)) or responses.pop(0)
            ),
            max_retries=2,
            backoff_base=1,
            max_backoff=60,
            request_interval=0,
            sleeper=sleeps.append,
            clock=lambda: 1796588364,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            downloader = ArchiveDownloader(
                SUBREDDIT, 0, 3600000, 1, 100, store, client
            )
            downloader.run()

            posts = store.kind_summary("posts")
            self.assertEqual(posts["requests"], 2)
            self.assertEqual(posts["retries"], 1)
            self.assertEqual(sleeps, [36.0])
            self.assertEqual(len(requests), 3)

            manifest_path = Path(temp_dir) / "manifest.json"
            manifest = _new_manifest(SUBREDDIT, "run", 0, 3600000, 1, 100)
            update_manifest(manifest, store, manifest_path)
            persisted = json.loads(manifest_path.read_text())["content"]["posts"]
            self.assertEqual(persisted["requests"], 2)
            self.assertEqual(persisted["retries"], 1)
            store.close()

    def test_persistent_slow_down_422_subdivides_and_counts_all_attempts(self):
        timeout = HttpResponse(
            422,
            {
                "x-ratelimit-reset": "36",
                "x-ratelimit-reset-at": "1796588400000",
            },
            b'{"data":null,"error":"Timeout. Maybe slow down a bit"}',
        )
        success = HttpResponse(200, {}, b'{"data":[]}')
        responses = [timeout, timeout, timeout, success, success, success]
        sleeps = []
        requests = []
        client = ArcticShiftClient(
            transport=lambda url, timeout_seconds, headers: (
                requests.append((url, timeout_seconds, headers)) or responses.pop(0)
            ),
            max_retries=2,
            request_interval=0,
            sleeper=sleeps.append,
            clock=lambda: 1796588364,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            downloader = ArchiveDownloader(
                SUBREDDIT, 0, 3600000, 1, 100, store, client
            )
            downloader.run()

            posts = store.kind_summary("posts")
            self.assertEqual(posts["windows"].get("split"), 1)
            self.assertEqual(posts["windows"].get("complete"), 2)
            self.assertEqual(posts["requests"], 5)
            self.assertEqual(posts["retries"], 2)
            self.assertEqual(sleeps, [36.0, 36.0])
            self.assertEqual(len(requests), 6)
            store.close()

    def test_rate_limit_reset_at_supports_epoch_seconds_milliseconds_and_iso(self):
        reset_epoch = 1796588400
        client = ArcticShiftClient(
            max_backoff=60,
            request_interval=0,
            clock=lambda: reset_epoch - 36,
        )
        iso_reset = datetime.fromtimestamp(reset_epoch, timezone.utc).isoformat()
        for reset_value in (
            str(reset_epoch),
            str(reset_epoch * 1000),
            iso_reset,
        ):
            with self.subTest(reset_at=reset_value):
                delay = client._backoff(0, {"X-RateLimit-Reset-At": reset_value})
                self.assertEqual(delay, 36.0)
                self.assertLess(delay, 60.0)

        both_hints = client._backoff(
            0,
            {
                "X-RateLimit-Reset": "36",
                "X-RateLimit-Reset-At": str(reset_epoch * 1000),
            },
        )
        self.assertEqual(both_hints, 36.0)

    def test_default_request_interval_is_three_seconds_and_remains_configurable(self):
        default_args = build_parser().parse_args(["--subreddit", SUBREDDIT])
        custom_args = build_parser().parse_args(
            ["--subreddit", SUBREDDIT, "--request-interval", "0.75"]
        )
        self.assertEqual(default_args.request_interval, 3.0)
        self.assertEqual(custom_args.request_interval, 0.75)

    def test_non_timeout_http_422_is_not_retried_and_diagnostics_are_sanitized(self):
        body = {
            "detail": [
                {
                    "type": "missing",
                    "loc": ["query", "limit"],
                    "msg": "Field required",
                    "input": "PRIVATE-REDDIT-TEXT",
                }
            ],
            "body": "RAW-REDDIT-COMMENT",
            "authorization": "Bearer PRIVATE-CREDENTIAL",
        }
        response = HttpResponse(
            422,
            {
                "Content-Type": "application/json",
                "X-Request-ID": "request-123",
                "X-RateLimit-Reset": "9",
                "Authorization": "Bearer PRIVATE-CREDENTIAL",
                "Set-Cookie": "PRIVATE-COOKIE",
            },
            json.dumps(body).encode("utf-8"),
        )
        requests = []
        client = ArcticShiftClient(
            transport=lambda url, timeout, headers: (
                requests.append((url, timeout, headers)) or response
            ),
            max_retries=4,
            request_interval=0,
        )

        with self.assertRaises(APIError) as raised:
            client.search("posts", SUBREDDIT, 0, 1000, 100)

        error = raised.exception
        self.assertNotIsInstance(error, QueryTimeoutError)
        self.assertEqual(error.http_status, 422)
        self.assertEqual(len(requests), 1)
        safe_body = json.loads(error.response_body)
        self.assertEqual(
            safe_body,
            {
                "detail": [
                    {
                        "loc": ["query", "limit"],
                        "msg": "Field required",
                        "type": "missing",
                    }
                ]
            },
        )
        self.assertNotIn("PRIVATE", error.response_body)
        self.assertNotIn("RAW-REDDIT", error.response_body)
        self.assertEqual(
            error.response_headers,
            {
                "content-type": "application/json",
                "x-request-id": "request-123",
                "x-ratelimit-reset": "9",
            },
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            manifest_path = Path(temp_dir) / "manifest.json"
            manifest = _new_manifest(SUBREDDIT, "run", 0, 1000, 1, 100)
            update_manifest(manifest, store, manifest_path, error=error)
            saved_error = json.loads(manifest_path.read_text())["last_error"]
            self.assertEqual(saved_error["http_status"], 422)
            self.assertEqual(saved_error["response_body"], error.response_body)
            self.assertEqual(saved_error["response_headers"], error.response_headers)
            self.assertNotIn("PRIVATE", manifest_path.read_text())
            store.close()

    def test_http_200_query_timeout_keeps_timeout_diagnostics(self):
        response = HttpResponse(
            200,
            {"Content-Type": "application/json"},
            json.dumps({"error": "Query timed out"}).encode("utf-8"),
        )
        requests = []
        client = ArcticShiftClient(
            transport=lambda url, timeout, headers: (
                requests.append((url, timeout, headers)) or response
            ),
            max_retries=0,
            request_interval=0,
        )
        with self.assertRaises(QueryTimeoutError) as raised:
            client.search("comments", SUBREDDIT, 0, 1000, 100)
        self.assertEqual(raised.exception.http_status, 200)
        self.assertEqual(
            raised.exception.response_body,
            '{"error": "Query timed out"}',
        )
        self.assertEqual(len(requests), 1)

    def test_terminal_progress_clears_previous_line_before_updating(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ArchiveStore(Path(temp_dir) / "checkpoint.sqlite3")
            store.ensure_windows("posts", 0, 1000, 1)
            store.ensure_windows("comments", 0, 1000, 1)
            ticks = iter((0.0, 1.0, 2.0, 3.0, 4.0))
            output = io.StringIO()
            progress = TerminalProgress(
                store, stream=output, monotonic=lambda: next(ticks), report_every=2
            )
            progress.update()
            progress.update()
            progress.update()
            progress.finish()
            rendered = output.getvalue()
            self.assertEqual(len(rendered.splitlines()), 3)
            self.assertTrue(all(line.startswith("Progress:") for line in rendered.splitlines()))
            self.assertNotIn("\r", rendered)
            self.assertNotIn("\033", rendered)
            store.close()
