"""Employers people applied to (D46, Abas "yes, add them", Desk #136): every open US job on their boards.

Recrutas only shows Fleet jobs that match someone's resume, so an employer a person applied to (Motorola
Solutions: 179 jobs read daily, 1 ever shown) stays unwatched, and the takedown alert for that application
can't fire. Recrutas sends the link keys of the postings people applied to (`applied_link_keys`: 16-hex
SHA-1 of the canonical link, server/lib/canonical-url.ts linkKey, the same as catalog.link_key here; no
link or id leaves the server). This finds those postings in the Fleet state (closed ones included), takes
the Fleet's own board for each (`board_id`, no guessing from the link), and returns the open US jobs on
those boards, so they are sent like matches.
Measured Dec 17 on the Dec 14 state: 128 of 164 application links found, on 110 boards.
"""
from __future__ import annotations

import re
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .catalog import link_key
from .match import first_cut

WORKDAY_HOST = re.compile(r"\.myworkdayjobs\.com$", re.IGNORECASE)
LOCALE = re.compile(r"^[a-z]{2}-[a-z]{2}$", re.IGNORECASE)


def workday_form(url: str | None) -> str | None:
    """A Workday job link in one form: locale segment dropped, site segment lowercased (people apply on
    ".../en-US/Careers/job/...", the Fleet stores ".../careers/job/..."). Same as Recrutas's
    server/lib/workday-link.ts workdayForm. Not a Workday link (or unreadable): None."""
    if not url:
        return None
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    if not WORKDAY_HOST.search(host):
        return None
    segs = [s for s in parts.path.split("/") if s]
    if segs and LOCALE.match(segs[0]):
        segs.pop(0)
    if segs:
        segs[0] = segs[0].lower()
    return f"{parts.scheme}://{host}/{'/'.join(segs)}"


MAX_PER_BOARD = 100  # newest first; a big employer has thousands
MAX_TOTAL = 3000     # all boards together: bounds the outbox (fleet-ingest memory, D74)


def applied_boards(state: Path, keys: set[str]) -> set[str]:
    """The Fleet boards of the postings with these link keys. A posting's own link decides; its apply link
    counts only for a key no posting link has and only when it names one board (a shared careers page used
    as the apply link on many boards must not pull them all in). Repeats marked duplicate_of are skipped."""
    by_url: dict[str, set[str]] = {}
    by_apply: dict[str, set[str]] = {}
    if not keys:
        return set()
    f = pq.ParquetFile(state)
    cols = [c for c in ("board_id", "url", "apply_url", "duplicate_of") if c in f.schema_arrow.names]
    for batch in f.iter_batches(batch_size=200_000, columns=cols):
        t = pa.Table.from_batches([batch])
        keep = pc.is_valid(t.column("board_id"))
        if "duplicate_of" in t.column_names:
            keep = pc.and_(keep, pc.is_null(t.column("duplicate_of")))
        for r in t.filter(keep).to_pylist():
            for link in (r.get("url"), workday_form(r.get("url"))):
                k = link_key(link) if link else None
                if k in keys:
                    by_url.setdefault(k, set()).add(r["board_id"])
            if r.get("apply_url"):
                k = link_key(r["apply_url"])
                if k in keys:
                    by_apply.setdefault(k, set()).add(r["board_id"])
    boards = set().union(*by_url.values()) if by_url else set()
    for k, found in by_apply.items():
        if k not in by_url and len(found) == 1:
            boards |= found
    return boards


def _when(v) -> datetime:
    """posted_at as a time for newest-first ordering; missing or unreadable sorts last."""
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=UTC)
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day, tzinfo=UTC)
    try:
        d = datetime.fromisoformat(str(v))
        return d if d.tzinfo else d.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return datetime.min.replace(tzinfo=UTC)


def board_job_ids(state: Path, keys: list, embedded: set[str] | None = None,
                  cap: int = MAX_PER_BOARD, total: int = MAX_TOTAL) -> tuple[set[str], dict]:
    """Open US job ids on the boards of the applied postings: only ids with a vector when `embedded` is
    given, at most `cap` per board (newest posted first) and `total` in all (boards in turn, in board order,
    so the same inbox always gives the same jobs), plus counts for the stats."""
    asked = {k.strip().lower() for k in keys if isinstance(k, str)}
    asked = {k for k in asked if len(k) == 16 and all(c in "0123456789abcdef" for c in k)}
    boards = applied_boards(state, asked)
    stats = {"asked": len(asked), "boards": len(boards), "jobs": 0, "boards_cut": 0, "capped": False}
    if not boards:
        return set(), stats
    f = pq.ParquetFile(state)
    want = ["job_id", "board_id", "url", "apply_url", "closed_at", "is_us", "duplicate_of", "posted_at"]
    cols = [c for c in want if c in f.schema_arrow.names]
    value_set = pa.array(sorted(boards), pa.string())
    found: dict[str, list[tuple[str, str]]] = {b: [] for b in boards}

    for batch in f.iter_batches(batch_size=200_000, columns=cols):
        t = pa.Table.from_batches([batch])
        t = t.filter(pc.fill_null(pc.is_in(t.column("board_id"), value_set=value_set), False))
        for r in t.to_pylist():
            if not r.get("job_id") or not first_cut(r) or (embedded is not None and r["job_id"] not in embedded):
                continue
            found[r["board_id"]].append((_when(r.get("posted_at")), r["job_id"]))
    stats["boards_cut"] = sum(1 for b in found if len(found[b]) > cap)
    lists = [sorted(found[b], reverse=True)[:cap] for b in sorted(found) if found[b]]
    order = [rows[depth][1] for depth in range(cap) for rows in lists if depth < len(rows)]  # boards in turn
    ids = set(order[:total])
    stats.update(jobs=len(ids), capped=len(order) > total)
    return ids, stats
