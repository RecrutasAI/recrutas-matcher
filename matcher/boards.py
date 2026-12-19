"""Employers people applied to (D46, Abas "yes, add them", Desk #136): every open US job on their boards.

Recrutas only shows Fleet jobs that match someone's resume, so an employer a person applied to (Motorola
Solutions: 179 jobs read daily, 1 ever shown) stays unwatched, and the takedown alert for that application
can't fire. Recrutas sends the link keys of the postings people applied to (`applied_link_keys`: 16-hex
SHA-1 of the canonical link, server/lib/canonical-url.ts linkKey, the same as catalog.link_key here; no
link or id leaves the server), plus, for a Workday posting, its `workday_key` (tenant and requisition, so
the job board link and the apply page link people actually saved meet). This finds those postings in the Fleet state (closed ones included), takes
the Fleet's own board for each (`board_id`, no guessing from the link), and returns the open US jobs on
those boards, so they are sent like matches.
Measured Dec 17 on the Dec 14 state: 128 of 164 application links found, on 110 boards.
"""
from __future__ import annotations

import hashlib
import re
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .catalog import link_key
from .match import first_cut

OWN_HOST = re.compile(r"^([a-z0-9-]+)\.wd\d+\.myworkdayjobs\.com$")
SITE_HOST = re.compile(r"^wd\d+\.myworkdaysite\.com$")
REQ = re.compile(r"[a-z0-9-]{3,}")


def workday_key(url: str | None) -> str | None:
    """One key for a Workday posting, whatever link reaches it: first 16 hex of SHA-1 of
    "wd|<tenant>|<requisition>", lowercase (tenant from the host, or after "recruiting/" on myworkdaysite.com;
    requisition after the last "_" of the last path segment carrying one, so apply pages such as
    ".../Analyst_R69033/apply/applyManually" count). Same as Recrutas's server/lib/workday-link.ts
    workdayKey (fixed test vectors in both). None when not a Workday posting link."""
    if not url or "myworkday" not in url.lower():
        return None
    try:
        # Like the server's WHATWG URL parse: outer spaces dropped, "\\" read as "/".
        parts = urlsplit(url.strip().replace("\\", "/"))
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    segs = [s for s in parts.path.split("/") if s]
    m = OWN_HOST.match(host)
    tenant = m.group(1) if m else None
    if not tenant and SITE_HOST.match(host):
        low = [s.lower() for s in segs]
        i = low.index("recruiting") if "recruiting" in low else -1
        tenant = low[i + 1] if i >= 0 and i + 1 < len(low) else None
    if not tenant:
        return None
    req = next((r for r in (s.rsplit("_", 1)[1].lower() if "_" in s else "" for s in reversed(segs))
                if REQ.fullmatch(r) and any(c.isdigit() for c in r)), None)
    if not req:
        return None
    return hashlib.sha1(f"wd|{tenant}|{req}".encode()).hexdigest()[:16]


def workday_site_key(board_id: str | None) -> str | None:
    """A Workday board's key: first 16 hex of SHA-1 of "wds|<tenant>|<site>" from its board id
    'workday:<tenant>/<site>' (lowercase). Same as Recrutas's server/lib/workday-link.ts workdaySiteKey
    of any link on that site (fixed test vectors in both). Recrutas sends it for every applied Workday link,
    so the board applied on is watched even when the posting itself is gone from the Fleet state
    (Motorola Solutions, Dec 18: closed before the Fleet first read it). The site, not the whole tenant:
    one tenant can host many companies (ghc: Framebridge, Kaplan, Dekko...)."""
    if not board_id or not board_id.startswith("workday:"):
        return None
    # The site is the slug's last part: two boards carry the data center in between
    # (workday:atmosenergy/wd108/external_career_site), which a link never names as a site.
    slug = board_id[len("workday:"):].lower()
    tenant, site = slug.split("/", 1)[0], slug.rpartition("/")[2]
    if "/" not in slug:
        site = ""
    return hashlib.sha1(f"wds|{tenant}|{site}".encode()).hexdigest()[:16] if tenant and site else None


MAX_PER_BOARD = 100  # newest first; a big employer has thousands
MAX_TOTAL = 3000     # all boards together: bounds the outbox (fleet-ingest memory, D74)


def applied_boards(state: Path, keys: set[str]) -> set[str]:
    """The Fleet boards of the postings with these link keys. A posting's own link decides; its apply link
    counts only for a key no posting link has and only when it names one board (a shared careers page used
    as the apply link on many boards must not pull them all in). A workday_key is looser than a link key
    (two boards of one tenant could share a requisition), so a key found only that way also needs one
    board. A workday_site_key adds the Workday board it names. Repeats marked duplicate_of are
    skipped."""
    by_url: dict[str, set[str]] = {}
    by_wd: dict[str, set[str]] = {}
    workday_boards: set[str] = set()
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
            if r["board_id"].startswith("workday:"):
                workday_boards.add(r["board_id"])
            k = link_key(r.get("url"))
            if k and k in keys:
                by_url.setdefault(k, set()).add(r["board_id"])
            k = workday_key(r.get("url"))
            if k and k in keys:
                by_wd.setdefault(k, set()).add(r["board_id"])
            if r.get("apply_url"):
                for k in (link_key(r["apply_url"]), workday_key(r["apply_url"])):
                    if k and k in keys:
                        by_apply.setdefault(k, set()).add(r["board_id"])
    boards = set().union(*by_url.values()) if by_url else set()
    # The Workday board applied on, by its site key, even when the posting is gone from the state.
    boards |= {b for b in workday_boards if workday_site_key(b) in keys}
    for k, found in by_wd.items():
        if k not in by_url and len(found) == 1:
            boards |= found
    for k, found in by_apply.items():
        if k not in by_url and k not in by_wd and len(found) == 1:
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
