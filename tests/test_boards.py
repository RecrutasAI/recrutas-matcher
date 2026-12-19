"""Employers people applied to (D46): the Fleet's own board of each applied posting, all its open US jobs."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from matcher import boards as B
from matcher import match as M
from matcher.catalog import link_key

DIM = 8


def write_vectors(path: Path, vecs: dict[str, list[float]]) -> Path:
    ids = list(vecs)
    flat = pa.array(np.array([vecs[i] for i in ids], dtype=np.float16).reshape(-1), type=pa.float16())
    pq.write_table(pa.table({"job_id": ids, "content_hash": ["h"] * len(ids),
                             "vector": pa.FixedSizeListArray.from_arrays(flat, DIM)}), path)
    return path


def write_state(path: Path, rows: list[dict]) -> Path:
    base = {c: None for c in M.JOB_COLUMNS}
    pq.write_table(pa.Table.from_pylist([{**base, "duplicate_of": None, "board_id": None, **r} for r in rows]), path)
    return path


def unit(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i % DIM] = 1.0
    return v


MOTO = "workday:moto/careers"
APPLIED = "https://moto.wd5.myworkdayjobs.com/Careers/job/Old_9"


def rows():
    return [
        # The posting the person applied to: closed since, still names its board.
        {"job_id": "m0", "board_id": MOTO, "url": APPLIED, "is_us": True, "title": "Old", "closed_at": "2026-12-01"},
        {"job_id": "m1", "board_id": MOTO, "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/A_1", "is_us": True, "title": "A"},
        {"job_id": "m2", "board_id": MOTO, "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/B_2", "is_us": False, "title": "B"},
        {"job_id": "m4", "board_id": MOTO, "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/D_4", "is_us": True, "title": "D"},  # no vector
        # Another employer on the same Workday data center: never pulled in.
        {"job_id": "x1", "board_id": "workday:other/jobs", "url": "https://other.wd5.myworkdayjobs.com/Jobs/job/E_5", "is_us": True, "title": "E"},
        # Found through its apply link.
        {"job_id": "g0", "board_id": "greenhouse:acme", "url": "https://acme.com/careers?gh_jid=1",
         "apply_url": "https://job-boards.greenhouse.io/acme/jobs/1", "is_us": True, "title": "G0", "closed_at": "2026-11-01"},
        {"job_id": "g1", "board_id": "greenhouse:acme", "url": "https://acme.com/careers?gh_jid=2", "is_us": True, "title": "G1"},
    ]


def test_run_sends_open_us_jobs_on_the_applied_boards_only(tmp_path: Path):
    vectors = write_vectors(tmp_path / "v.parquet", {"m1": unit(0), "m2": unit(1), "x1": unit(2), "g1": unit(3), "m0": unit(4)})
    state = write_state(tmp_path / "s.parquet", rows())
    keys = [link_key(APPLIED), link_key("https://job-boards.greenhouse.io/acme/jobs/1")]
    out = M.run(vectors, state, {"candidates": [], "held": [], "applied_link_keys": keys})
    assert sorted(j["job_id"] for j in out["jobs"]) == ["g1", "m1"]  # open, US, with a vector; not the other employer
    assert out["stats"]["applied_boards"] == {"asked": 2, "boards": 2, "jobs": 2, "boards_cut": 0, "capped": False}
    assert out["stats"]["picked"] == 0


def test_unknown_or_junk_keys_send_nothing(tmp_path: Path):
    vectors = write_vectors(tmp_path / "v.parquet", {"m1": unit(0)})
    state = write_state(tmp_path / "s.parquet", rows())
    out = M.run(vectors, state, {"candidates": [], "held": [], "applied_link_keys": ["0123456789abcdef", "nope", 5]})
    assert out["jobs"] == [] and out["stats"]["applied_boards"]["asked"] == 1 and out["stats"]["applied_boards"]["boards"] == 0
    out = M.run(vectors, state, {"candidates": [], "held": []})
    assert out["jobs"] == [] and out["stats"]["applied_boards"]["boards"] == 0


def test_caps_newest_first_boards_in_turn_and_unembedded_skipped(tmp_path: Path):
    big = [{"job_id": f"a{i}", "board_id": "workday:big/c", "url": f"https://big.example/job/{i}", "is_us": True, "title": "T",
            "posted_at": f"2026-12-{i + 1:02d}"} for i in range(5)]
    small = [{"job_id": f"b{i}", "board_id": "workday:small/c", "url": f"https://small.example/job/{i}", "is_us": True, "title": "T",
              "posted_at": f"2026-11-{i + 1:02d}"} for i in range(2)]
    state = write_state(tmp_path / "s.parquet", big + small)
    keys = [link_key("https://big.example/job/0"), link_key("https://small.example/job/0")]
    assert B.board_job_ids(state, keys, cap=2)[0] == {"a4", "a3", "b1", "b0"}
    ids, stats = B.board_job_ids(state, keys, cap=5, total=3)
    assert ids == {"a4", "a3", "b1"} and stats["capped"]  # boards in order, in turn, newest first
    assert B.board_job_ids(state, keys, embedded={"a0", "b0"})[0] == {"a0", "b0"}
    assert B.board_job_ids(state, keys, cap=5, total=7)[1]["capped"] is False  # exactly full is not capped
    assert B.board_job_ids(state, [k.upper() for k in keys], cap=2)[0] == {"a4", "a3", "b1", "b0"}


def test_duplicates_and_shared_apply_links_pull_in_no_other_board(tmp_path: Path):
    shared_apply = "https://careers.example.com/apply"
    state = write_state(tmp_path / "s.parquet", [
        {"job_id": "a1", "board_id": "lever:acme", "url": "https://jobs.lever.co/acme/1", "is_us": True, "title": "A1"},
        {"job_id": "d1", "board_id": "staffing:many", "url": "https://jobs.lever.co/acme/1", "is_us": True, "title": "copy", "duplicate_of": "a1"},
        {"job_id": "d2", "board_id": "staffing:many", "url": "https://staff.example/9", "is_us": True, "title": "other"},
        {"job_id": "s1", "board_id": "x:one", "url": "https://one.example/1", "apply_url": shared_apply, "is_us": True, "title": "S1"},
        {"job_id": "s2", "board_id": "x:two", "url": "https://two.example/2", "apply_url": shared_apply, "is_us": True, "title": "S2"},
    ])
    assert B.applied_boards(state, {link_key("https://jobs.lever.co/acme/1")}) == {"lever:acme"}
    assert B.applied_boards(state, {link_key(shared_apply)}) == set()


def test_workday_key_fixed_vectors_shared_with_recrutas():
    # The same hex strings as RecrutasAI/recrutas test/workday-link.test.ts.
    assert B.workday_key("https://motorolasolutions.wd5.myworkdayjobs.com/careers/job/Chicago-IL/Marketing-Business-Analyst_R69033") == "3ae4906693083fee"
    assert B.workday_key("https://wd3.myworkdaysite.com/en-US/recruiting/acme/External/job/Remote/Engineer_R42") == "914546b87338cd7e"
    for u in ["https://motorolasolutions.wd5.myworkdayjobs.com/en-US/Careers/job/Chicago-IL/Marketing-Business-Analyst_R69033",
              "https://motorolasolutions.wd5.myworkdayjobs.com/fr/careers/details/Marketing-Business-Analyst_R69033/",
              "https://MotorolaSolutions.wd5.myworkdayjobs.com/en-US/Careers/job/Montréal-QC/Marketing-Business-Analyst_R69033",
              "https://motorolasolutions.wd5.myworkdayjobs.com/en-US/Careers/job/Chicago-IL/Marketing-Business-Analyst_R69033/apply/applyManually",
              " https://motorolasolutions.wd5.myworkdayjobs.com/careers/job/Chicago-IL/Marketing-Business-Analyst_R69033 "]:
        assert B.workday_key(u) == "3ae4906693083fee", u
    assert B.workday_key("https://job-boards.greenhouse.io/x/jobs/1") is None
    assert B.workday_key("https://motorolasolutions.wd5.myworkdayjobs.com/en-US/Careers") is None


def test_a_workday_apply_link_finds_the_fleet_posting(tmp_path: Path):
    state = write_state(tmp_path / "s.parquet", [
        {"job_id": "w0", "board_id": "workday:motorolasolutions/careers", "is_us": True, "title": "Analyst",
         "url": "https://motorolasolutions.wd5.myworkdayjobs.com/careers/job/Chicago-IL/Marketing-Business-Analyst_R69033"}])
    applied = "https://motorolasolutions.wd5.myworkdayjobs.com/en-US/Careers/job/Chicago-IL/Marketing-Business-Analyst_R69033"
    assert B.applied_boards(state, {B.workday_key(applied)}) == {"workday:motorolasolutions/careers"}


def test_a_workday_key_alone_adds_a_board_only_when_it_names_one(tmp_path: Path):
    wd = "https://acme.wd1.myworkdayjobs.com/{}/job/X/Engineer_R42"
    applied = B.workday_key("https://acme.wd1.myworkdayjobs.com/en-US/Ext/job/Y/Engineer_R42/apply")
    one = write_state(tmp_path / "one.parquet", [
        {"job_id": "a", "board_id": "workday:acme/ext", "is_us": True, "title": "E", "url": "https://other.example/1",
         "apply_url": wd.format("Ext")}])
    assert B.applied_boards(one, {applied}) == {"workday:acme/ext"}
    two = write_state(tmp_path / "two.parquet", [
        {"job_id": "a", "board_id": "workday:acme/ext", "is_us": True, "title": "E", "url": wd.format("Ext")},
        {"job_id": "b", "board_id": "workday:acme/int", "is_us": True, "title": "E", "url": wd.format("Int")}])
    assert B.applied_boards(two, {applied}) == set()


def test_workday_site_key_fixed_vectors_shared_with_recrutas():
    # The same hex strings as RecrutasAI/recrutas test/workday-link.test.ts.
    assert B.workday_site_key("workday:motorolasolutions/careers") == "4f5fa5f7d44036db"
    assert B.workday_site_key("workday:acme/External") == "5053f71e58616e6c"
    assert B.workday_site_key("greenhouse:acme") is None
    # A data-center part in the slug: the site is still its last part.
    assert B.workday_site_key("workday:atmosenergy/wd108/external_career_site") == B.workday_site_key("workday:atmosenergy/external_career_site")
    assert B.workday_site_key("workday:acme") is None


def test_a_site_key_adds_only_that_board_when_the_posting_is_gone(tmp_path: Path):
    state = write_state(tmp_path / "s.parquet", [
        {"job_id": "a", "board_id": "workday:ghc/framebridge_careers", "is_us": True, "title": "A", "url": "https://ghc.wd1.myworkdayjobs.com/Framebridge_Careers/job/X/A_R1"},
        {"job_id": "b", "board_id": "workday:ghc/kaplan_dbs_career", "is_us": True, "title": "B", "url": "https://ghc.wd1.myworkdayjobs.com/Kaplan_DBS_Career/job/X/B_R2"}])
    key = B.workday_site_key("workday:ghc/framebridge_careers")
    assert B.applied_boards(state, {key}) == {"workday:ghc/framebridge_careers"}
