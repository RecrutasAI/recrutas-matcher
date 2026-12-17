"""Employers people applied to (D46, Abas "yes, add them", Desk #136): every open US job on their boards.

Recrutas only shows Fleet jobs that match someone's resume, so an employer a person applied to (Motorola
Solutions: 179 jobs read daily, 1 ever shown) stays unwatched, and the takedown alert for that application
can't fire. Recrutas sends the links people applied on (`boards` in the inbox: host and path only, no
query string, no ids); this returns the open US jobs on the same boards so they are sent like matches.

A board is the link's host, plus the company's part of the path on hosts many employers share
(job-boards.greenhouse.io/<company>, jobs.lever.co/<company>, recruiting2.ultipro.com/<code>). On a shared
host whose company part can't be read, the link gives no board (never the whole host: that would pull in
other employers' jobs).
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .match import first_cut

# Hosts that carry many employers, and where the company sits in the path: the index of the path
# segment ("en-us" style locale segments are dropped first). SmartRecruiters apply links put it after
# "company"; Greenhouse embeds name it in ?for=; Dover after "apply".
SHARED_HOSTS: dict[str, int] = {
    "boards.greenhouse.io": 0, "job-boards.greenhouse.io": 0, "jobs.lever.co": 0, "jobs.ashbyhq.com": 0,
    "jobs.smartrecruiters.com": 0, "careers.smartrecruiters.com": 0, "ats.rippling.com": 0, "apply.workable.com": 0,
    "recruiting.ultipro.com": 0, "recruiting2.ultipro.com": 0, "jobs.jobvite.com": 0, "jobs.gem.com": 0,
    "jobs.dayforcehcm.com": 0, "myjobs.adp.com": 0, "recruiting.paylocity.com": 3, "app.dover.com": 1,
    "www.governmentjobs.com": 1, "wd1.myworkdaysite.com": 1, "wd3.myworkdaysite.com": 1, "wd5.myworkdaysite.com": 1,
}
# Shared hosts whose links carry no company we can read: never a board.
NO_BOARD_HOSTS = {"workforcenow.adp.com", "jobs.workable.com"}
LOCALE = re.compile(r"^[a-z]{2}(-[a-z]{2})?$")
MAX_PER_BOARD = 100  # newest first; a big employer has thousands
MAX_TOTAL = 3000     # all boards together: bounds the outbox (fleet-ingest memory, D74)


def board_key(link: object) -> str | None:
    """The board a job link belongs to, or None. Lowercase; no "www." on an employer's own host."""
    if not isinstance(link, str) or not link.startswith(("http://", "https://")):
        return None
    try:
        parts = urlsplit(link)
        host = (parts.hostname or "").lower().rstrip(".")
    except ValueError:
        return None  # a malformed link ("https://[foo/jobs") never stops a run
    if not host or host in NO_BOARD_HOSTS:
        return None
    if host in ("www.amazon.jobs", "amazon.jobs"):
        return "amazon.jobs"
    if host not in SHARED_HOSTS:
        return host.removeprefix("www.")
    segs = [s for s in parts.path.lower().split("/") if s]
    if host.endswith("greenhouse.io") and segs[:1] == ["embed"]:
        company = (parse_qs(parts.query).get("for") or [""])[0].strip().lower()
        return f"{host}/{company}" if company else None
    if host.endswith("smartrecruiters.com") and "company" in segs:
        i = segs.index("company")
        return f"{host}/{segs[i + 1]}" if i + 1 < len(segs) else None
    segs = [s for s in segs if not LOCALE.match(s)] if host != "jobs.lever.co" else segs
    i = SHARED_HOSTS[host]
    return f"{host}/{segs[i]}" if i < len(segs) else None


def _on_hosts(col, host_re: str):
    """Rows whose link is on one of the asked hosts (a column of nulls has no string type: cast first)."""
    return pc.fill_null(pc.match_substring_regex(pc.cast(col, pa.string()), host_re), False)


def board_job_ids(state: Path, links: list, embedded: set[str] | None = None,
                  cap: int = MAX_PER_BOARD, total: int = MAX_TOTAL) -> tuple[set[str], dict]:
    """Open US job ids on the boards of the given links: only ids with a vector when `embedded` is given,
    at most `cap` per board (newest posted first) and `total` in all (boards taken in turn), plus counts."""
    keys = {k for k in (board_key(link) for link in links) if k}
    stats = {"asked": len(links), "boards": len(keys), "boards_found": 0, "jobs": 0, "capped": False}
    if not keys:
        return set(), stats
    hosts = sorted({k.split("/", 1)[0] for k in keys})
    host_re = "(?i)^https?://(www\\.)?(" + "|".join(re.escape(h.removeprefix("www.")) for h in hosts) + ")([/:?#]|$)"
    f = pq.ParquetFile(state)
    want = ["job_id", "url", "apply_url", "closed_at", "is_us", "duplicate_of", "posted_at"]
    cols = [c for c in want if c in f.schema_arrow.names]
    found: dict[str, list[tuple[str, str]]] = {k: [] for k in keys}
    for batch in f.iter_batches(batch_size=100_000, columns=cols):
        t = pa.Table.from_batches([batch])
        # In Arrow first: open, US, and a link on one of the asked hosts; only those become Python rows.
        keep = pc.and_(pc.is_null(t.column("closed_at")), pc.fill_null(pc.equal(t.column("is_us"), True), False))
        on_host = _on_hosts(t.column("url"), host_re)
        if "apply_url" in t.column_names:
            on_host = pc.or_(on_host, _on_hosts(t.column("apply_url"), host_re))
        for r in t.filter(pc.and_(keep, on_host)).to_pylist():
            if not first_cut(r) or (embedded is not None and r["job_id"] not in embedded):
                continue
            row_keys = {board_key(r.get("url")), board_key(r.get("apply_url"))}
            posted = r.get("posted_at")
            when = posted.isoformat() if hasattr(posted, "isoformat") else str(posted or "")
            for k in row_keys & found.keys():
                found[k].append((when, r["job_id"]))
    lists = [sorted(rows, reverse=True)[:cap] for rows in found.values() if rows]
    stats["boards_found"] = len(lists)
    ids: set[str] = set()
    # Boards in turn, newest first in each, so one big employer can't take the whole total.
    for depth in range(cap):
        for rows in lists:
            if depth < len(rows):
                ids.add(rows[depth][1])
                if len(ids) >= total:
                    stats["capped"] = True
                    stats["jobs"] = len(ids)
                    return ids, stats
    stats["jobs"] = len(ids)
    return ids, stats
