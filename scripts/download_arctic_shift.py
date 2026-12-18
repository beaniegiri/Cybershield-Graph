#!/usr/bin/env python3
"""Download and locally validate an Arctic Shift subreddit archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_BASE = "https://arctic-shift.photon-reddit.com"
DEFAULT_START = "2019-02-01T00:00:00Z"
DEFAULT_END = "2019-08-01T00:00:00Z"
DEFAULT_WINDOW_HOURS = 24
DEFAULT_LIMIT = 100
DEFAULT_TIMEOUT = 45.0
DEFAULT_MAX_RETRIES = 5
DEFAULT_BACKOFF_BASE = 1.0
DEFAULT_MAX_BACKOFF = 60.0
DEFAULT_REQUEST_INTERVAL = 3.0
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
SUBREDDIT_RE = re.compile(r"^[A-Za-z0-9_]{2,21}$")
ID_RE = re.compile(r"^[0-9a-z]+$", re.IGNORECASE)
KNOWN_LIMITATIONS = [
    "Arctic Shift documentation does not specify whether after/before bounds are inclusive.",
    "Search results are documented as sorted by created_utc, but a stable unique pagination cursor is not documented.",
    "A result cap that persists at millisecond resolution cannot be safely paginated and prevents archive finalization.",
    "A successful local download and validation cannot prove that the source archive contains every historical Reddit record.",
]
SAFE_ERROR_BODY_KEYS = frozenset(
    ("error", "message", "detail", "type", "code", "loc", "msg", "status")
)
SAFE_RESPONSE_HEADERS = frozenset(
    (
        "content-type",
        "retry-after",
        "x-ratelimit-limit",
        "x-ratelimit-remaining",
        "x-ratelimit-reset",
        "x-ratelimit-reset-at",
        "x-request-id",
        "request-id",
    )
)
SAFE_VALIDATION_MESSAGES = (
    re.compile(r"^field required\.?$", re.IGNORECASE),
    re.compile(r"^extra inputs are not permitted\.?$", re.IGNORECASE),
    re.compile(
        r"^input should be a valid (integer|number|string|boolean)\.?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^input should be (greater than|greater than or equal to|less than|less than or equal to) -?\d+\.?$",
        re.IGNORECASE,
    ),
)


class DownloadError(Exception):
    """Base class for errors that should be reported to the downloader user."""


class APIError(DownloadError):
    def __init__(
        self,
        message: str,
        attempts: int = 1,
        http_status: Optional[int] = None,
        response_body: Optional[str] = None,
        response_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.http_status = http_status
        self.response_body = response_body
        self.response_headers = dict(response_headers or {})


class APIResponseError(APIError):
    pass


class QueryTimeoutError(APIError):
    pass


class TransientAPIError(APIError):
    pass


class UnresolvedWindowError(DownloadError):
    pass


class RecordValidationError(DownloadError):
    pass


class DuplicateConflictError(DownloadError):
    pass


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


@dataclass(frozen=True)
class APIPage:
    records: Sequence[Mapping[str, Any]]
    attempts: int


@dataclass(frozen=True)
class ValidatedRecord:
    identifier: str
    created_utc: float
    payload: str
    canonical_sha256: str


def parse_utc(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use an ISO-8601 timestamp with an explicit UTC offset.") from exc
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("Timestamp must include a timezone, preferably Z for UTC.")
    return parsed.astimezone(timezone.utc)


def datetime_to_epoch_ms(value: datetime) -> int:
    delta = value - EPOCH
    if delta.microseconds % 1000:
        raise ValueError("Collection timestamps must have millisecond or coarser precision.")
    return ((delta.days * 86400 + delta.seconds) * 1000) + delta.microseconds // 1000


def epoch_ms_to_utc(value: int) -> str:
    return datetime.fromtimestamp(value / 1000, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def validate_subreddit(name: str) -> str:
    if not SUBREDDIT_RE.fullmatch(name):
        raise ValueError("Subreddit must be 2-21 ASCII letters, digits, or underscores; omit the r/ prefix.")
    return name


def canonical_identifier(value: Any, kind: str) -> str:
    if not isinstance(value, str) or not value:
        raise RecordValidationError("Record has a missing or non-string id.")
    prefix = "t3_" if kind == "posts" else "t1_"
    if value.startswith("t1_") or value.startswith("t3_"):
        if not value.startswith(prefix):
            raise RecordValidationError("Record id has a Reddit fullname prefix for the wrong record type.")
        value = value[len(prefix):]
    if not ID_RE.fullmatch(value):
        raise RecordValidationError("Record id is not a valid base-36 Reddit identifier.")
    return value.casefold()


def is_valid_fullname(value: Any, allowed_prefixes: Sequence[str]) -> bool:
    if not isinstance(value, str):
        return False
    prefix, separator, identifier = value.partition("_")
    return bool(
        separator
        and prefix.casefold() in allowed_prefixes
        and ID_RE.fullmatch(identifier)
    )


def validate_record(row: Any, subreddit: str, kind: str) -> ValidatedRecord:
    if not isinstance(row, dict):
        raise RecordValidationError("API returned a record that is not a JSON object.")
    if not isinstance(row.get("subreddit"), str) or row["subreddit"].casefold() != subreddit.casefold():
        raise RecordValidationError("Record subreddit does not match the requested subreddit.")
    identifier = canonical_identifier(row.get("id"), kind)
    timestamp = row.get("created_utc")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise RecordValidationError("Record has a missing or invalid numeric created_utc value.")
    try:
        timestamp_float = float(timestamp)
    except (OverflowError, ValueError) as exc:
        raise RecordValidationError("Record has a missing or invalid numeric created_utc value.") from exc
    if not math.isfinite(timestamp_float):
        raise RecordValidationError("Record has a missing or invalid numeric created_utc value.")
    payload = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ValidatedRecord(identifier, timestamp_float, payload, digest)


def is_in_window(created_utc: float, lower_ms: int, upper_ms: int) -> bool:
    timestamp_ms = created_utc * 1000
    return lower_ms <= timestamp_ms < upper_ms


def _reject_json_constant(value: str) -> None:
    raise ValueError("Non-standard JSON numeric constant: {}".format(value))


def _is_known_timeout_message(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = " ".join(value.split()).casefold()
    return (
        "query timed out" in normalized
        or "timeout. maybe slow down a bit" in normalized
    )


def _parsed_api_error_message(body: bytes) -> Optional[str]:
    try:
        payload = json.loads(body.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    message = payload.get("error")
    return message if isinstance(message, str) else None


def _sanitize_error_message(value: str) -> str:
    normalized = " ".join(value.split())
    if _is_known_timeout_message(normalized):
        if "timeout. maybe slow down a bit" in normalized.casefold():
            return "Timeout. Maybe slow down a bit"
        return "Query timed out"
    if any(pattern.fullmatch(normalized) for pattern in SAFE_VALIDATION_MESSAGES):
        return normalized
    if normalized.casefold() in ("unprocessable entity", "invalid request"):
        return normalized
    return "[redacted server message]"


def _sanitize_error_value(value: Any, key: Optional[str] = None, depth: int = 0) -> Any:
    if depth > 8:
        return None
    if isinstance(value, dict):
        sanitized = {}
        for child_key, child_value in value.items():
            normalized_key = str(child_key).casefold()
            if normalized_key not in SAFE_ERROR_BODY_KEYS:
                continue
            child = _sanitize_error_value(child_value, normalized_key, depth + 1)
            if child is not None:
                sanitized[normalized_key] = child
        return sanitized or None
    if isinstance(value, list):
        values = []
        for child_value in value[:10]:
            child = _sanitize_error_value(child_value, key, depth + 1)
            if child is not None:
                values.append(child)
        return values or None
    if key == "loc":
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.\[\]-]{1,80}", value):
            return value
        return None
    if key in ("type", "code"):
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value):
            return value
        return None
    if key == "status" and isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _sanitize_error_message(value)
    return None


def sanitize_error_body(body: bytes) -> str:
    if not body:
        return ""
    text = body.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except ValueError:
        if _is_known_timeout_message(text):
            return _sanitize_error_message(text)
        return "[unstructured response body omitted]"
    sanitized = _sanitize_error_value(payload)
    if sanitized is None:
        return "[unrecognized response body omitted]"
    return json.dumps(sanitized, ensure_ascii=True, sort_keys=True)[:1000]


def sanitize_response_headers(headers: Mapping[str, str]) -> Dict[str, str]:
    return {
        str(key).casefold(): str(value).strip()[:200]
        for key, value in headers.items()
        if str(key).casefold() in SAFE_RESPONSE_HEADERS
    }


def urllib_transport(url: str, timeout: float, headers: Mapping[str, str]) -> HttpResponse:
    request = Request(url, headers=dict(headers))
    try:
        with urlopen(request, timeout=timeout) as response:
            return HttpResponse(response.status, dict(response.headers.items()), response.read())
    except HTTPError as exc:
        return HttpResponse(exc.code, dict(exc.headers.items()), exc.read())
    except (URLError, socket.timeout, TimeoutError) as exc:
        raise OSError(str(exc)) from exc


class ArcticShiftClient:
    def __init__(
        self,
        transport: Callable[[str, float, Mapping[str, str]], HttpResponse] = urllib_transport,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        request_interval: float = DEFAULT_REQUEST_INTERVAL,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.transport = transport
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.max_backoff = max_backoff
        self.request_interval = request_interval
        self.sleeper = sleeper
        self.clock = clock
        self.monotonic = monotonic
        self.last_request_at: Optional[float] = None

    def search(self, kind: str, subreddit: str, lower_ms: int, upper_ms: int, limit: int) -> APIPage:
        if kind not in ("posts", "comments"):
            raise ValueError("kind must be posts or comments")
        endpoint = "{}/api/{}/search".format(API_BASE, kind)
        params = {
            "subreddit": subreddit,
            "after": lower_ms - 1,
            "before": upper_ms,
            "limit": limit,
            "sort": "asc",
        }
        url = "{}?{}".format(endpoint, urlencode(params))
        headers = {"User-Agent": "CyberShield-Graph/1.0 (academic research; Arctic Shift API)"}
        attempts = 0
        for attempt in range(self.max_retries + 1):
            self._pace()
            attempts += 1
            try:
                response = self.transport(url, self.timeout, headers)
            except (OSError, socket.timeout, TimeoutError) as exc:
                if attempt >= self.max_retries:
                    raise TransientAPIError("Network request failed after retries: {}".format(exc), attempts) from exc
                self.sleeper(self._backoff(attempt, {}))
                continue
            self.last_request_at = self.monotonic()
            response_headers = sanitize_response_headers(response.headers)
            api_error_message = (
                _parsed_api_error_message(response.body)
                if response.status == 422
                else None
            )
            if response.status == 422 and _is_known_timeout_message(api_error_message):
                if (
                    api_error_message is not None
                    and "timeout. maybe slow down a bit" in api_error_message.casefold()
                ):
                    if attempt < self.max_retries:
                        self.sleeper(self._backoff(attempt, response.headers))
                        continue
                raise QueryTimeoutError(
                    "Arctic Shift query timed out; the time window must be narrowed.",
                    attempts=attempts,
                    http_status=response.status,
                    response_body=sanitize_error_body(response.body),
                    response_headers=response_headers,
                )
            if response.status == 429 or response.status >= 500 or response.status == 408:
                if attempt >= self.max_retries:
                    raise TransientAPIError(
                        "Arctic Shift returned HTTP {} after retries.".format(response.status),
                        attempts,
                        http_status=response.status,
                        response_body=sanitize_error_body(response.body),
                        response_headers=response_headers,
                    )
                self.sleeper(self._backoff(attempt, response.headers))
                continue
            if response.status >= 400:
                error_args = {
                    "attempts": attempts,
                    "http_status": response.status,
                    "response_body": sanitize_error_body(response.body),
                    "response_headers": response_headers,
                }
                raise APIError(
                    "Arctic Shift returned HTTP {}.".format(response.status),
                    **error_args
                )
            try:
                payload = json.loads(response.body.decode("utf-8"), parse_constant=_reject_json_constant)
            except (UnicodeDecodeError, ValueError) as exc:
                raise APIResponseError("Arctic Shift response was not valid UTF-8 JSON.") from exc
            if not isinstance(payload, dict):
                raise APIResponseError("Arctic Shift response JSON was not an object.")
            if payload.get("error"):
                error_args = {
                    "attempts": attempts,
                    "http_status": response.status,
                    "response_body": sanitize_error_body(response.body),
                    "response_headers": response_headers,
                }
                if _is_known_timeout_message(payload.get("error")):
                    raise QueryTimeoutError(
                        "Arctic Shift query timed out; the time window must be narrowed.",
                        **error_args
                    )
                raise APIError("Arctic Shift API returned an error response.", **error_args)
            records = payload.get("data")
            if not isinstance(records, list):
                raise APIResponseError("Arctic Shift response did not contain a data array.")
            if not all(isinstance(record, dict) for record in records):
                raise APIResponseError("Arctic Shift data array contains a non-object record.")
            return APIPage(records, attempts)
        raise AssertionError("Retry loop exited unexpectedly.")

    def _pace(self) -> None:
        if self.last_request_at is None or self.request_interval <= 0:
            return
        delay = self.request_interval - (self.monotonic() - self.last_request_at)
        if delay > 0:
            self.sleeper(delay)

    def _backoff(self, attempt: int, headers: Mapping[str, str]) -> float:
        delay = min(self.backoff_base * (2 ** attempt), self.max_backoff)
        lowered = {str(key).casefold(): str(value) for key, value in headers.items()}
        reset = lowered.get("x-ratelimit-reset")
        reset_at = lowered.get("x-ratelimit-reset-at")
        retry_after = lowered.get("retry-after")
        candidates: List[float] = []
        reset_seconds: Optional[float] = None
        if reset is not None:
            try:
                parsed_reset = float(reset)
                if math.isfinite(parsed_reset):
                    reset_seconds = max(0.0, parsed_reset)
            except ValueError:
                reset_seconds = None
        for value in (reset_seconds, retry_after):
            if value is not None:
                try:
                    candidates.append(max(0.0, float(value)))
                except ValueError:
                    pass
        # Prefer the documented relative countdown when both reset hints are present.
        if reset_seconds is None and reset_at is not None:
            try:
                reset_timestamp = float(reset_at)
                if not math.isfinite(reset_timestamp):
                    raise ValueError("Reset timestamp must be finite.")
                if abs(reset_timestamp) >= 100_000_000_000:
                    reset_timestamp /= 1000.0
                candidates.append(max(0.0, reset_timestamp - self.clock()))
            except ValueError:
                try:
                    reset_time = datetime.fromisoformat(reset_at.replace("Z", "+00:00"))
                    if reset_time.tzinfo is None:
                        reset_time = reset_time.replace(tzinfo=timezone.utc)
                    candidates.append(max(0.0, reset_time.timestamp() - self.clock()))
                except ValueError:
                    pass
        return max([delay] + candidates)


class ArchiveStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path))
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS windows (
                kind TEXT NOT NULL,
                lower_ms INTEGER NOT NULL,
                upper_ms INTEGER NOT NULL,
                status TEXT NOT NULL,
                PRIMARY KEY (kind, lower_ms, upper_ms)
            );
            CREATE TABLE IF NOT EXISTS records (
                kind TEXT NOT NULL,
                identifier TEXT NOT NULL,
                created_utc REAL NOT NULL,
                payload TEXT NOT NULL,
                canonical_sha256 TEXT NOT NULL,
                PRIMARY KEY (kind, identifier)
            );
            CREATE TABLE IF NOT EXISTS conflicting_ids (
                kind TEXT NOT NULL,
                identifier TEXT NOT NULL,
                PRIMARY KEY (kind, identifier)
            );
            CREATE TABLE IF NOT EXISTS stats (
                kind TEXT PRIMARY KEY,
                api_rows INTEGER NOT NULL DEFAULT 0,
                duplicate_records INTEGER NOT NULL DEFAULT 0,
                conflicting_duplicate_ids INTEGER NOT NULL DEFAULT 0,
                out_of_window_records INTEGER NOT NULL DEFAULT 0,
                malformed_records INTEGER NOT NULL DEFAULT 0,
                requests INTEGER NOT NULL DEFAULT 0,
                retries INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS records_by_time
                ON records(kind, created_utc, identifier);
            """
        )
        for kind in ("posts", "comments"):
            self.connection.execute("INSERT OR IGNORE INTO stats(kind) VALUES (?)", (kind,))
        self.connection.commit()

    def set_metadata(self, key: str, value: str) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def get_metadata(self, key: str) -> Optional[str]:
        row = self.connection.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def ensure_windows(self, kind: str, start_ms: int, end_ms: int, window_hours: int) -> None:
        existing = self.connection.execute("SELECT 1 FROM windows WHERE kind=? LIMIT 1", (kind,)).fetchone()
        if existing:
            return
        step = window_hours * 60 * 60 * 1000
        lower = start_ms
        with self.connection:
            while lower < end_ms:
                upper = min(lower + step, end_ms)
                self.connection.execute(
                    "INSERT INTO windows(kind, lower_ms, upper_ms, status) VALUES (?, ?, ?, 'pending')",
                    (kind, lower, upper),
                )
                lower = upper

    def next_window(self, kind: str) -> Optional[Tuple[int, int]]:
        row = self.connection.execute(
            "SELECT lower_ms, upper_ms FROM windows "
            "WHERE kind=? AND status='pending' ORDER BY lower_ms LIMIT 1",
            (kind,),
        ).fetchone()
        return (int(row[0]), int(row[1])) if row else None

    def record_request(self, kind: str, api_rows: int, attempts: int) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE stats SET api_rows=api_rows+?, requests=requests+?, retries=retries+? WHERE kind=?",
                (api_rows, attempts, max(0, attempts - 1), kind),
            )

    def split_window(self, kind: str, lower_ms: int, upper_ms: int) -> None:
        if upper_ms - lower_ms <= 1:
            with self.connection:
                self.connection.execute(
                    "UPDATE windows SET status='unresolved' WHERE kind=? AND lower_ms=? AND upper_ms=?",
                    (kind, lower_ms, upper_ms),
                )
            raise UnresolvedWindowError(
                "{} window {}-{} ms still reaches the result limit; records at this timestamp "
                "cannot be safely paginated.".format(kind, lower_ms, upper_ms)
            )
        middle = lower_ms + (upper_ms - lower_ms) // 2
        with self.connection:
            self.connection.execute(
                "UPDATE windows SET status='split' WHERE kind=? AND lower_ms=? AND upper_ms=?",
                (kind, lower_ms, upper_ms),
            )
            for child_lower, child_upper in ((lower_ms, middle), (middle, upper_ms)):
                self.connection.execute(
                    "INSERT OR IGNORE INTO windows(kind, lower_ms, upper_ms, status) "
                    "VALUES (?, ?, ?, 'pending')",
                    (kind, child_lower, child_upper),
                )

    def record_malformed(self, kind: str, count: int, api_rows: int, attempts: int) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE stats SET malformed_records=malformed_records+?, api_rows=api_rows+?, "
                "requests=requests+?, retries=retries+? WHERE kind=?",
                (count, api_rows, attempts, max(0, attempts - 1), kind),
            )

    def commit_window(
        self,
        kind: str,
        lower_ms: int,
        upper_ms: int,
        records: Sequence[ValidatedRecord],
        api_rows: int,
        out_of_window_records: int,
        attempts: int,
    ) -> None:
        conflicting_ids: List[str] = []
        duplicates = 0
        new_conflicts = 0
        with self.connection:
            self.connection.execute(
                "UPDATE stats SET api_rows=api_rows+?, out_of_window_records=out_of_window_records+?, "
                "requests=requests+?, retries=retries+? WHERE kind=?",
                (api_rows, out_of_window_records, attempts, max(0, attempts - 1), kind),
            )
            for record in records:
                existing = self.connection.execute(
                    "SELECT canonical_sha256 FROM records WHERE kind=? AND identifier=?",
                    (kind, record.identifier),
                ).fetchone()
                if existing:
                    duplicates += 1
                    if existing[0] != record.canonical_sha256:
                        conflicting_ids.append(record.identifier)
                    continue
                self.connection.execute(
                    "INSERT INTO records(kind, identifier, created_utc, payload, canonical_sha256) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (kind, record.identifier, record.created_utc, record.payload, record.canonical_sha256),
                )
            if duplicates or conflicting_ids:
                for identifier in set(conflicting_ids):
                    cursor = self.connection.execute(
                        "INSERT OR IGNORE INTO conflicting_ids(kind, identifier) VALUES (?, ?)",
                        (kind, identifier),
                    )
                    new_conflicts += cursor.rowcount
                self.connection.execute(
                    "UPDATE stats SET duplicate_records=duplicate_records+?, "
                    "conflicting_duplicate_ids=conflicting_duplicate_ids+? WHERE kind=?",
                    (duplicates, new_conflicts, kind),
                )
            if not conflicting_ids:
                self.connection.execute(
                    "UPDATE windows SET status='complete' WHERE kind=? AND lower_ms=? AND upper_ms=?",
                    (kind, lower_ms, upper_ms),
                )
        if conflicting_ids:
            raise DuplicateConflictError(
                "Duplicate {} identifier(s) returned with differing record contents; "
                "the affected time window remains incomplete.".format(len(set(conflicting_ids)))
            )

    def mark_unresolved(self, kind: str, lower_ms: int, upper_ms: int) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE windows SET status='unresolved' WHERE kind=? AND lower_ms=? AND upper_ms=?",
                (kind, lower_ms, upper_ms),
            )

    def kind_summary(self, kind: str) -> Dict[str, Any]:
        stats = self.connection.execute(
            "SELECT api_rows, duplicate_records, conflicting_duplicate_ids, out_of_window_records, "
            "malformed_records, requests, retries FROM stats WHERE kind=?",
            (kind,),
        ).fetchone()
        counts = dict(
            self.connection.execute(
                "SELECT status, COUNT(*) FROM windows WHERE kind=? GROUP BY status",
                (kind,),
            ).fetchall()
        )
        record_count = self.connection.execute(
            "SELECT COUNT(*) FROM records WHERE kind=?",
            (kind,),
        ).fetchone()[0]
        return {
            "unique_records": int(record_count),
            "api_rows_received": int(stats[0]),
            "duplicate_records": int(stats[1]),
            "conflicting_duplicate_ids": int(stats[2]),
            "out_of_window_records": int(stats[3]),
            "malformed_records": int(stats[4]),
            "requests": int(stats[5]),
            "retries": int(stats[6]),
            "windows": {status: int(count) for status, count in counts.items()},
        }

    def timestamp_range(self, kind: str) -> Tuple[Optional[float], Optional[float]]:
        row = self.connection.execute(
            "SELECT MIN(created_utc), MAX(created_utc) FROM records WHERE kind=?",
            (kind,),
        ).fetchone()
        return (row[0], row[1])

    def comment_relationship_diagnostics(self) -> Dict[str, Any]:
        diagnostics = {
            "records_checked": 0,
            "parent_id": {"missing": 0, "malformed": 0},
            "link_id": {"missing": 0, "malformed": 0},
        }
        for payload in self.iter_records("comments"):
            record = json.loads(payload)
            diagnostics["records_checked"] += 1
            for field, allowed_prefixes in (
                ("parent_id", ("t1", "t3")),
                ("link_id", ("t3",)),
            ):
                value = record.get(field)
                if value is None or (isinstance(value, str) and not value.strip()):
                    diagnostics[field]["missing"] += 1
                elif not is_valid_fullname(value, allowed_prefixes):
                    diagnostics[field]["malformed"] += 1
        return diagnostics

    def cross_type_identifier_collisions(self) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) FROM records p JOIN records c ON p.identifier=c.identifier "
            "WHERE p.kind='posts' AND c.kind='comments'"
        ).fetchone()
        return int(row[0])

    def iter_records(self, kind: str) -> Iterable[str]:
        cursor = self.connection.execute(
            "SELECT payload FROM records WHERE kind=? ORDER BY created_utc, identifier",
            (kind,),
        )
        for row in cursor:
            yield str(row[0])

    def all_windows_complete(self) -> bool:
        return not self.window_finalization_blockers()

    def conflicting_duplicate_count(self) -> int:
        recorded = self.connection.execute("SELECT COUNT(*) FROM conflicting_ids").fetchone()[0]
        stats = self.connection.execute(
            "SELECT COALESCE(SUM(conflicting_duplicate_ids), 0) FROM stats"
        ).fetchone()[0]
        return max(int(recorded), int(stats))

    def window_finalization_blockers(self) -> List[str]:
        blockers: List[str] = []
        for kind in ("posts", "comments"):
            counts = dict(
                self.connection.execute(
                    "SELECT status, COUNT(*) FROM windows WHERE kind=? GROUP BY status",
                    (kind,),
                ).fetchall()
            )
            if not counts:
                blockers.append("{} has no checkpointed collection windows".format(kind))
                continue
            incomplete = sum(
                int(count)
                for status, count in counts.items()
                if status not in ("complete", "split")
            )
            if incomplete:
                blockers.append("{} has {} pending, unresolved, or invalid window(s)".format(kind, incomplete))
            split_windows = self.connection.execute(
                "SELECT lower_ms, upper_ms FROM windows WHERE kind=? AND status='split'",
                (kind,),
            ).fetchall()
            for lower_ms, upper_ms in split_windows:
                middle_ms = int(lower_ms) + (int(upper_ms) - int(lower_ms)) // 2
                child_count = self.connection.execute(
                    "SELECT COUNT(*) FROM windows WHERE kind=? AND "
                    "((lower_ms=? AND upper_ms=?) OR (lower_ms=? AND upper_ms=?))",
                    (kind, lower_ms, middle_ms, middle_ms, upper_ms),
                ).fetchone()[0]
                if child_count != 2:
                    blockers.append("{} has a split window without both checkpointed children".format(kind))
                    break
        return blockers

    def assert_finalization_ready(self) -> None:
        conflicting_ids = self.conflicting_duplicate_count()
        if conflicting_ids:
            raise DuplicateConflictError(
                "Finalization blocked by {} previously recorded conflicting duplicate ID(s).".format(
                    conflicting_ids
                )
            )
        blockers = self.window_finalization_blockers()
        if blockers:
            raise UnresolvedWindowError(
                "Finalization blocked: {}.".format("; ".join(blockers))
            )

    def progress_summary(self) -> Dict[str, int]:
        window_counts = dict(
            self.connection.execute(
                "SELECT status, COUNT(*) FROM windows GROUP BY status"
            ).fetchall()
        )
        record_count = self.connection.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        requests = self.connection.execute("SELECT COALESCE(SUM(requests), 0) FROM stats").fetchone()[0]
        return {
            "completed_windows": int(window_counts.get("complete", 0)),
            "pending_windows": int(window_counts.get("pending", 0)),
            "unresolved_windows": int(window_counts.get("unresolved", 0)),
            "unique_records": int(record_count),
            "requests": int(requests),
        }

    def close(self) -> None:
        self.connection.close()


class ArchiveDownloader:
    def __init__(
        self,
        subreddit: str,
        start_ms: int,
        end_ms: int,
        window_hours: int,
        limit: int,
        store: ArchiveStore,
        client: Any,
        on_progress: Optional[Callable[[], None]] = None,
    ) -> None:
        self.subreddit = subreddit
        self.start_ms = start_ms
        self.end_ms = end_ms
        self.window_hours = window_hours
        self.limit = limit
        self.store = store
        self.client = client
        self.on_progress = on_progress or (lambda: None)

    def run(self) -> None:
        for kind in ("posts", "comments"):
            self.store.ensure_windows(kind, self.start_ms, self.end_ms, self.window_hours)
        for kind in ("posts", "comments"):
            while True:
                window = self.store.next_window(kind)
                if window is None:
                    break
                self._process_window(kind, window[0], window[1])
                self.on_progress()
        self.store.assert_finalization_ready()

    def _process_window(self, kind: str, lower_ms: int, upper_ms: int) -> None:
        try:
            page = self.client.search(kind, self.subreddit, lower_ms, upper_ms, self.limit)
        except QueryTimeoutError as exc:
            self.store.record_request(kind, 0, exc.attempts)
            try:
                self.store.split_window(kind, lower_ms, upper_ms)
            except UnresolvedWindowError:
                self.store.mark_unresolved(kind, lower_ms, upper_ms)
                raise
            return
        except TransientAPIError as exc:
            self.store.record_request(kind, 0, exc.attempts)
            raise
        except APIError as exc:
            self.store.record_request(kind, 0, exc.attempts)
            raise

        if len(page.records) >= self.limit:
            self.store.record_request(kind, len(page.records), page.attempts)
            try:
                self.store.split_window(kind, lower_ms, upper_ms)
            except UnresolvedWindowError:
                self.store.mark_unresolved(kind, lower_ms, upper_ms)
                raise
            return

        validated: List[ValidatedRecord] = []
        out_of_window = 0
        malformed = 0
        for row in page.records:
            try:
                record = validate_record(row, self.subreddit, kind)
            except RecordValidationError:
                malformed += 1
                continue
            if not is_in_window(record.created_utc, lower_ms, upper_ms):
                out_of_window += 1
                continue
            if not is_in_window(record.created_utc, self.start_ms, self.end_ms):
                out_of_window += 1
                continue
            validated.append(record)
        if malformed:
            self.store.record_malformed(kind, malformed, len(page.records), page.attempts)
            raise RecordValidationError(
                "{} malformed {} record(s) found; the affected time window was not committed.".format(
                    malformed, kind
                )
            )
        self.store.commit_window(
            kind,
            lower_ms,
            upper_ms,
            validated,
            len(page.records),
            out_of_window,
            page.attempts,
        )


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def sha256_file(path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def export_archive(store: ArchiveStore, kind: str, path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("xb") as handle:
        for payload in store.iter_records(kind):
            line = (payload + "\n").encode("utf-8")
            handle.write(line)
            digest.update(line)
            size += len(line)
        handle.flush()
        os.fsync(handle.fileno())
    return digest.hexdigest(), size


def validate_jsonl_file(
    path: Path,
    subreddit: str,
    kind: str,
    start_ms: int,
    end_ms: int,
    expected_count: int,
) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line, parse_constant=_reject_json_constant)
                record = validate_record(row, subreddit, kind)
            except (ValueError, RecordValidationError) as exc:
                raise RecordValidationError(
                    "Exported {} JSONL failed validation at line {}.".format(kind, line_number)
                ) from exc
            if not is_in_window(record.created_utc, start_ms, end_ms):
                raise RecordValidationError(
                    "Exported {} JSONL has an out-of-range timestamp at line {}.".format(kind, line_number)
                )
            count += 1
    if count != expected_count:
        raise RecordValidationError(
            "Exported {} JSONL has {} lines; expected {}.".format(kind, count, expected_count)
        )
    return count


def _new_manifest(
    subreddit: str,
    run_id: str,
    start_ms: int,
    end_ms: int,
    window_hours: int,
    limit: int,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {
        "schema_version": 1,
        "run_id": run_id,
        "subreddit": subreddit,
        "status": "downloading",
        "started_utc": now,
        "updated_utc": now,
        "collection_window_utc": {
            "start_inclusive": epoch_ms_to_utc(start_ms),
            "end_exclusive": epoch_ms_to_utc(end_ms),
        },
        "api": {
            "base_url": API_BASE,
            "endpoints": {
                "posts": "/api/posts/search",
                "comments": "/api/comments/search",
            },
            "documented_parameters": ["subreddit", "after", "before", "limit", "sort"],
            "sort": "asc",
            "limit": limit,
        },
        "request_plan": {
            "initial_window_hours": window_hours,
            "time_window_subdivision": "recursive to millisecond resolution when a response reaches limit",
        },
        "content": {},
        "cross_type_identifier_collisions": 0,
        "api_completeness_verified": False,
        "limitations": list(KNOWN_LIMITATIONS),
    }


def format_observed_utc(timestamp: Optional[float]) -> Optional[str]:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


class TerminalProgress:
    def __init__(
        self,
        store: ArchiveStore,
        stream: Any = None,
        monotonic: Callable[[], float] = time.monotonic,
        report_every: int = 25,
    ) -> None:
        self.store = store
        self.stream = stream or sys.stderr
        self.monotonic = monotonic
        self.started = monotonic()
        self.report_every = report_every
        self.updates = 0

    def _line(self) -> str:
        summary = self.store.progress_summary()
        elapsed = max(0, int(self.monotonic() - self.started))
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        return (
            "Progress: completed windows {completed_windows}; pending {pending_windows}; "
            "unresolved {unresolved_windows}; unique records {unique_records}; "
            "requests {requests}; elapsed {hours:02d}:{minutes:02d}:{seconds:02d}"
        ).format(hours=hours, minutes=minutes, seconds=seconds, **summary)

    def update(self) -> None:
        self.updates += 1
        if self.updates == 1 or self.updates % self.report_every == 0:
            print(self._line(), file=self.stream, flush=True)

    def finish(self) -> None:
        line = self._line()
        if self.updates == 0 or self.updates % self.report_every != 0:
            print(line, file=self.stream, flush=True)


def update_manifest(
    manifest: Dict[str, Any],
    store: ArchiveStore,
    manifest_path: Path,
    status: Optional[str] = None,
    error: Optional[BaseException] = None,
) -> None:
    if status:
        manifest["status"] = status
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["content"] = {kind: store.kind_summary(kind) for kind in ("posts", "comments")}
    manifest["cross_type_identifier_collisions"] = store.cross_type_identifier_collisions()
    if error is not None:
        last_error = {
            "type": type(error).__name__,
            "message": str(error)[:500],
        }
        if isinstance(error, APIError):
            if error.http_status is not None:
                last_error["http_status"] = error.http_status
            if error.response_body is not None:
                last_error["response_body"] = error.response_body
            if error.response_headers:
                last_error["response_headers"] = error.response_headers
        manifest["last_error"] = last_error
    atomic_write_json(manifest_path, manifest)


def _report_progress(
    progress: TerminalProgress,
    manifest: Dict[str, Any],
    store: ArchiveStore,
    manifest_path: Path,
) -> None:
    update_manifest(manifest, store, manifest_path)
    progress.update()


def find_resumable_run(staging_root: Path) -> Path:
    candidates: List[Path] = []
    if staging_root.exists():
        for manifest_path in staging_root.glob("*/manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if manifest.get("status") not in ("validated_api_completeness_unverified", "complete"):
                candidates.append(manifest_path.parent)
    if not candidates:
        raise DownloadError("No interrupted staging run was found for this subreddit.")
    if len(candidates) > 1:
        run_ids = [candidate.name for candidate in candidates]
        raise DownloadError(
            "More than one resumable run exists; resolve these staging run IDs before resuming: {}".format(
                ", ".join(run_ids)
            )
        )
    return candidates[0]


def load_resume_manifest(
    run_dir: Path,
    subreddit: str,
    start_ms: int,
    end_ms: int,
    window_hours: int,
    limit: int,
) -> Dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    requested_window = manifest.get("collection_window_utc", {})
    expected = (epoch_ms_to_utc(start_ms), epoch_ms_to_utc(end_ms))
    observed = (
        requested_window.get("start_inclusive"),
        requested_window.get("end_exclusive"),
    )
    if manifest.get("subreddit") != subreddit or observed != expected:
        raise DownloadError("Resume parameters do not match the saved subreddit and UTC interval.")
    if (
        manifest.get("request_plan", {}).get("initial_window_hours") != window_hours
        or manifest.get("api", {}).get("limit") != limit
    ):
        raise DownloadError("Resume window size and result limit must match the saved run.")
    return manifest


def _copy_without_overwrite(source: Path, destination: Path, expected_sha256: str) -> None:
    if destination.exists():
        existing_sha256, _ = sha256_file(destination)
        if existing_sha256 != expected_sha256:
            raise FileExistsError("Refusing to overwrite existing archive: {}".format(destination))
        return
    try:
        os.link(str(source), str(destination))
    except FileExistsError:
        existing_sha256, _ = sha256_file(destination)
        if existing_sha256 != expected_sha256:
            raise FileExistsError("Refusing to overwrite existing archive: {}".format(destination))
    except OSError as exc:
        raise DownloadError(
            "Could not atomically create {} without overwrite (hard-link promotion failed): {}".format(
                destination, exc
            )
        ) from exc


def finalize_run(
    run_dir: Path,
    output_root: Path,
    subreddit: str,
    store: ArchiveStore,
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    store.assert_finalization_ready()
    output_dir = output_root / subreddit
    output_dir.mkdir(parents=True, exist_ok=True)
    exports: Dict[str, Dict[str, Any]] = {}
    start_ms = datetime_to_epoch_ms(parse_utc(manifest["collection_window_utc"]["start_inclusive"]))
    end_ms = datetime_to_epoch_ms(parse_utc(manifest["collection_window_utc"]["end_exclusive"]))
    for kind in ("comments", "posts"):
        staged = run_dir / "{}.{}.jsonl.tmp".format(kind, uuid.uuid4().hex)
        try:
            checksum, size = export_archive(store, kind, staged)
            validated_lines = validate_jsonl_file(
                staged,
                subreddit,
                kind,
                start_ms,
                end_ms,
                store.kind_summary(kind)["unique_records"],
            )
            minimum, maximum = store.timestamp_range(kind)
            final_path = output_dir / "r_{}_{}.jsonl".format(subreddit, kind)
            _copy_without_overwrite(staged, final_path, checksum)
            exports[kind] = {
                "path": str(final_path.relative_to(output_root)),
                "sha256": checksum,
                "bytes": size,
                "unique_records": validated_lines,
                "jsonl_lines_validated": validated_lines,
                "observed_timestamps_utc": {
                    "minimum": format_observed_utc(minimum),
                    "maximum": format_observed_utc(maximum),
                },
            }
        finally:
            if staged.exists():
                staged.unlink()
    manifest["archives"] = exports
    manifest["comment_relationship_fields"] = store.comment_relationship_diagnostics()
    manifest["status"] = "validated_api_completeness_unverified"
    manifest["api_completeness_verified"] = False
    manifest_path = output_dir / "collection_manifest.json"
    staged_manifest = run_dir / "final_manifest.json"
    atomic_write_json(staged_manifest, manifest)
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_id") != manifest.get("run_id"):
            raise FileExistsError("Refusing to overwrite existing collection manifest: {}".format(manifest_path))
        if existing.get("archives") != exports:
            raise FileExistsError("Existing collection manifest does not match this run's archive checksums.")
    else:
        try:
            os.link(str(staged_manifest), str(manifest_path))
        except FileExistsError:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("run_id") != manifest.get("run_id"):
                raise FileExistsError("Refusing to overwrite existing collection manifest: {}".format(manifest_path))
    return manifest


def _initial_window_count(start_ms: int, end_ms: int, window_hours: int) -> int:
    step = window_hours * 60 * 60 * 1000
    return (end_ms - start_ms + step - 1) // step


def collection_plan(
    subreddit: str,
    start_ms: int,
    end_ms: int,
    window_hours: int,
    limit: int,
    output_root: Path,
) -> Dict[str, Any]:
    return {
        "subreddit": subreddit,
        "collection_window_utc": {
            "start_inclusive": epoch_ms_to_utc(start_ms),
            "end_exclusive": epoch_ms_to_utc(end_ms),
        },
        "endpoints": {
            "posts": API_BASE + "/api/posts/search",
            "comments": API_BASE + "/api/comments/search",
        },
        "documented_parameters": {
            "subreddit": subreddit,
            "after": "window start minus 1 millisecond (epoch milliseconds)",
            "before": "window end (epoch milliseconds)",
            "limit": limit,
            "sort": "asc",
        },
        "initial_time_windows_per_endpoint": _initial_window_count(start_ms, end_ms, window_hours),
        "automatic_subdivision": "split capped or timed-out windows until resolved or millisecond boundary risk is reported",
        "outputs": [
            str(output_root / subreddit / "r_{}_comments.jsonl".format(subreddit)),
            str(output_root / subreddit / "r_{}_posts.jsonl".format(subreddit)),
            str(output_root / subreddit / "collection_manifest.json"),
        ],
        "staging": str(output_root / ".staging" / subreddit),
        "existing_archive_policy": "never overwrite; matching existing files may only be reused during same-run recovery",
        "dry_run": True,
        "network_requests": 0,
        "api_completeness_verified": False,
        "limitations": list(KNOWN_LIMITATIONS),
    }


def run_collection(args: argparse.Namespace) -> int:
    subreddit = validate_subreddit(args.subreddit)
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    start_ms = datetime_to_epoch_ms(start)
    end_ms = datetime_to_epoch_ms(end)
    if end_ms <= start_ms:
        raise ValueError("--end must be later than --start.")
    if not 1 <= args.limit <= 100:
        raise ValueError("--limit must be between 1 and 100 according to Arctic Shift documentation.")
    if args.window_hours < 1:
        raise ValueError("--window-hours must be a positive integer.")
    if args.max_retries < 0:
        raise ValueError("--max-retries cannot be negative.")
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive.")
    if args.backoff_base <= 0 or args.max_backoff <= 0:
        raise ValueError("--backoff-base and --max-backoff must be positive.")
    if args.request_interval < 0:
        raise ValueError("--request-interval cannot be negative.")

    output_root = Path(args.output_dir).expanduser().resolve()
    final_dir = output_root / subreddit
    archive_paths = [
        final_dir / "r_{}_comments.jsonl".format(subreddit),
        final_dir / "r_{}_posts.jsonl".format(subreddit),
        final_dir / "collection_manifest.json",
    ]
    if args.dry_run:
        plan = collection_plan(
            subreddit, start_ms, end_ms, args.window_hours, args.limit, output_root
        )
        plan["existing_target_paths"] = [str(path) for path in archive_paths if path.exists()]
        print(json.dumps(plan, indent=2))
        return 0

    staging_root = output_root / ".staging" / subreddit
    if args.resume:
        run_dir = find_resumable_run(staging_root)
        manifest = load_resume_manifest(
            run_dir, subreddit, start_ms, end_ms, args.window_hours, args.limit
        )
    else:
        existing_targets = [path for path in archive_paths if path.exists()]
        if existing_targets:
            raise FileExistsError(
                "Refusing to download over existing output(s): {}".format(
                    ", ".join(str(path) for path in existing_targets)
                )
            )
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        run_dir = staging_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = _new_manifest(
            subreddit, run_id, start_ms, end_ms, args.window_hours, args.limit
        )

    checkpoint_path = run_dir / "checkpoint.sqlite3"
    store = ArchiveStore(checkpoint_path)
    manifest_path = run_dir / "manifest.json"
    if args.resume:
        checkpoint_subreddit = store.get_metadata("subreddit")
        if checkpoint_subreddit != subreddit:
            store.close()
            raise DownloadError("Staging checkpoint is missing its subreddit marker or belongs to another subreddit.")
    else:
        store.set_metadata("subreddit", subreddit)
    atomic_write_json(manifest_path, manifest)
    client = ArcticShiftClient(
        timeout=args.timeout,
        max_retries=args.max_retries,
        backoff_base=args.backoff_base,
        max_backoff=args.max_backoff,
        request_interval=args.request_interval,
    )
    progress = TerminalProgress(store)
    downloader = ArchiveDownloader(
        subreddit,
        start_ms,
        end_ms,
        args.window_hours,
        args.limit,
        store,
        client,
        on_progress=lambda: _report_progress(progress, manifest, store, manifest_path),
    )
    print("Run ID: {}".format(manifest["run_id"]))
    print("Staging checkpoint: {}".format(checkpoint_path))
    try:
        downloader.run()
        update_manifest(manifest, store, manifest_path, status="finalizing")
        finalize_run(run_dir, output_root, subreddit, store, manifest)
        progress.finish()
        final_manifest = output_root / subreddit / "collection_manifest.json"
        print("Collection locally validated; API completeness remains unverified.")
        print("Manifest: {}".format(final_manifest))
        for kind in ("comments", "posts"):
            print("{}: {}".format(kind, output_root / subreddit / "r_{}_{}.jsonl".format(subreddit, kind)))
    except (Exception, KeyboardInterrupt) as exc:
        progress.finish()
        update_manifest(manifest, store, manifest_path, status="incomplete", error=exc)
        print(
            "Collection incomplete. Resume with --resume; run ID: {}".format(manifest["run_id"]),
            file=sys.stderr,
        )
        raise
    finally:
        store.close()
    try:
        shutil.rmtree(run_dir)
    except OSError as exc:
        print("Warning: completed staging data could not be removed: {}".format(exc), file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and validate Arctic Shift posts and comments for one subreddit."
    )
    parser.add_argument("--subreddit", required=True, help="One subreddit name, without the r/ prefix.")
    parser.add_argument("--start", default=DEFAULT_START, help="Inclusive ISO-8601 start timestamp (default: %(default)s).")
    parser.add_argument("--end", default=DEFAULT_END, help="Exclusive ISO-8601 end timestamp (default: %(default)s).")
    parser.add_argument("--window-hours", type=int, default=DEFAULT_WINDOW_HOURS, help="Initial request window size.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Per-request result limit (1–100).")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="HTTP timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES, help="Retries after transient errors.")
    parser.add_argument("--backoff-base", type=float, default=DEFAULT_BACKOFF_BASE, help="Exponential backoff base seconds.")
    parser.add_argument("--max-backoff", type=float, default=DEFAULT_MAX_BACKOFF, help="Maximum exponential backoff seconds.")
    parser.add_argument("--request-interval", type=float, default=DEFAULT_REQUEST_INTERVAL, help="Minimum delay between requests.")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "raw" / "arctic_shift"),
        help="Output root (default: repository data/raw/arctic_shift).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the collection plan without network requests.")
    parser.add_argument("--resume", action="store_true", help="Resume the only incomplete staging run for this subreddit.")
    parser.add_argument("--version", action="version", version="%(prog)s 1.0")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and args.dry_run:
        parser.error("--resume and --dry-run cannot be combined.")
    try:
        return run_collection(args)
    except KeyboardInterrupt:
        print("Interrupted. Use --resume to continue the staging run.", file=sys.stderr)
        return 130
    except (DownloadError, OSError, ValueError, argparse.ArgumentTypeError, sqlite3.Error) as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
