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

from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .catalog import link_key
from .match import first_cut

MAX_PER_BOARD = 100  # newest first; a big employer has thousands
MAX_TOTAL = 3000     # all boards together: bounds the outbox (fleet-ingest memory, D74)


def applied_boards(state: Path, keys: set[str]) -> set[str]:
    """The Fleet boards of the postings with these link keys (the posting link or its apply link)."""
    boards: set[str] = set()
    if not keys:
        return boards
    f = pq.ParquetFile(state)
    cols = [c for c in ("board_id", "url", "apply_url") if c in f.schema_arrow.names]
    for batch in f.iter_batches(batch_size=200_000, columns=cols):
        for r in pa.Table.from_batches([batch]).to_pylist():
            if r.get("board_id") and (link_key(r.get("url")) in keys or (r.get("apply_url") and link_key(r["apply_url"]) in keys)):
                boards.add(r["board_id"])
    return boards


def board_job_ids(state: Path, keys: list, embedded: set[str] | None = None,
                  cap: int = MAX_PER_BOARD, total: int = MAX_TOTAL) -> tuple[set[str], dict]:
    """Open US job ids on the boards of the applied postings: only ids with a vector when `embedded` is
    given, at most `cap` per board (newest posted first) and `total` in all (boards in turn, in board order,
    so the same inbox always gives the same jobs), plus counts for the stats."""
    asked = {k for k in keys if isinstance(k, str) and len(k) == 16}
    boards = applied_boards(state, asked)
    stats = {"asked": len(asked), "boards": len(boards), "jobs": 0, "capped": False}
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
            if not first_cut(r) or (embedded is not None and r["job_id"] not in embedded):
                continue
            posted = r.get("posted_at")
            found[r["board_id"]].append((posted.isoformat() if hasattr(posted, "isoformat") else str(posted or ""), r["job_id"]))
    lists = [sorted(found[b], reverse=True)[:cap] for b in sorted(found) if found[b]]
    ids: set[str] = set()
    for depth in range(cap):
        for rows in lists:
            if depth < len(rows):
                ids.add(rows[depth][1])
                if len(ids) >= total:
                    stats.update(jobs=len(ids), capped=True)
                    return ids, stats
    stats["jobs"] = len(ids)
    return ids, stats
