"""Employers people applied to (D46, Abas "yes, add them", Desk #136): every open US job on their boards.

Recrutas only shows Fleet jobs that match someone's resume, so an employer a person applied to (Motorola
Solutions: 179 jobs read daily, 1 ever shown) stays unwatched, and the takedown alert for that application
can't fire. Recrutas sends the links people applied on (`boards` in the inbox: posting URLs only, no ids);
this returns the open US jobs on the same boards so they are sent like matches.

A board is the link's host, plus the company's part of the path on hosts many employers share
(job-boards.greenhouse.io/<company>, jobs.lever.co/<company>, recruiting2.ultipro.com/<code>).
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from .match import first_cut

# Hosts that carry many employers: the company is the first part of the path (SmartRecruiters: after
# "company" in its apply links).
SHARED_HOSTS = {
    "boards.greenhouse.io", "job-boards.greenhouse.io", "jobs.lever.co", "jobs.ashbyhq.com", "jobs.smartrecruiters.com",
    "careers.smartrecruiters.com", "ats.rippling.com", "apply.workable.com", "jobs.workable.com", "recruiting.ultipro.com",
    "recruiting2.ultipro.com", "jobs.jobvite.com", "app.dover.com", "jobs.gem.com", "www.amazon.jobs", "amazon.jobs",
}
SKIP_SEGMENTS = {"en-us", "en", "oneclick-ui", "company", "embed", "job_board", "job_app", "jobs", "j"}
MAX_PER_BOARD = 100  # newest first; a big employer has thousands. Bounds the outbox (fleet-ingest memory, D74)


def board_key(link: str | None) -> str | None:
    """The board a job link belongs to, or None. Lowercase, no "www." on employer hosts."""
    if not link or not link.startswith(("http://", "https://")):
        return None
    parts = urlsplit(link)
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        return None
    if host not in SHARED_HOSTS:
        return host.removeprefix("www.")
    if host in ("www.amazon.jobs", "amazon.jobs"):
        return "amazon.jobs"
    segs = [s for s in parts.path.lower().split("/") if s]
    # Greenhouse's embedded application form names the company in the query: .../embed/job_app?for=acme
    if host.endswith("greenhouse.io") and "job_app" in segs:
        company = (parse_qs(parts.query).get("for") or [""])[0].strip().lower()
        return f"{host}/{company}" if company else None
    if host.endswith("smartrecruiters.com") and "company" in segs:
        i = segs.index("company")
        return f"{host}/{segs[i + 1]}" if i + 1 < len(segs) else None
    for s in segs:
        if s not in SKIP_SEGMENTS:
            return f"{host}/{s}"
    return None


def board_job_ids(state: Path, links: list, cap: int = MAX_PER_BOARD) -> tuple[set[str], dict]:
    """Open US job ids on the boards of the given links (at most `cap` per board, newest posted first),
    and counts for the stats."""
    keys = {k for k in (board_key(l) for l in links if isinstance(l, str)) if k}
    if not keys:
        return set(), {"asked": len(links), "boards": 0, "jobs": 0}
    f = pq.ParquetFile(state)
    want = ["job_id", "url", "apply_url", "closed_at", "is_us", "duplicate_of", "posted_at"]
    cols = [c for c in want if c in f.schema_arrow.names]
    found: dict[str, list[tuple[str, str]]] = {k: [] for k in keys}
    for batch in f.iter_batches(batch_size=100_000, columns=cols):
        for r in pa.Table.from_batches([batch]).to_pylist():
            k = board_key(r.get("url") or r.get("apply_url"))
            if k in found and first_cut(r):
                posted = r.get("posted_at")
                found[k].append((posted.isoformat() if hasattr(posted, "isoformat") else str(posted or ""), r["job_id"]))
    ids: set[str] = set()
    for rows in found.values():
        rows.sort(reverse=True)
        ids.update(j for _, j in rows[:cap])
    return ids, {"asked": len(links), "boards": len(keys), "boards_found": sum(1 for v in found.values() if v), "jobs": len(ids)}
