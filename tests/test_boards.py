"""Employers people applied to (D46): their boards' open US jobs are sent like matches."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from matcher import boards as B
from matcher import match as M

DIM = 8


def write_vectors(path: Path, vecs: dict[str, list[float]]) -> Path:
    ids = list(vecs)
    flat = pa.array(np.array([vecs[i] for i in ids], dtype=np.float16).reshape(-1), type=pa.float16())
    pq.write_table(pa.table({"job_id": ids, "content_hash": ["h"] * len(ids),
                             "vector": pa.FixedSizeListArray.from_arrays(flat, DIM)}), path)
    return path


def write_state(path: Path, rows: list[dict]) -> Path:
    base = {c: None for c in M.JOB_COLUMNS}
    pq.write_table(pa.Table.from_pylist([{**base, "duplicate_of": None, **r} for r in rows]), path)
    return path


def unit(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i % DIM] = 1.0
    return v


def test_board_key_on_real_application_links():
    cases = {
        "https://motorolasolutions.wd5.myworkdayjobs.com/en-US/Careers/job/Chicago-IL/Analyst_R69033": "motorolasolutions.wd5.myworkdayjobs.com",
        "https://recruiting2.ultipro.com/HUS1001HUSCH/JobBoard/b6637591-8c8d/OpportunityApply": "recruiting2.ultipro.com/hus1001husch",
        "https://job-boards.greenhouse.io/olipop/jobs/8235056003": "job-boards.greenhouse.io/olipop",
        "https://jobs.lever.co/wpromote/0ff8aaeb": "jobs.lever.co/wpromote",
        "https://jobs.smartrecruiters.com/oneclick-ui/company/BoschGroup/publication/3ed0cbf6": "jobs.smartrecruiters.com/boschgroup",
        "https://www.amazon.jobs/en-US/applicant/jobs/10437000": "amazon.jobs",
        "https://uscareers-docusign.icims.com/jobs/30698/x": "uscareers-docusign.icims.com",
        "https://job-boards.greenhouse.io/embed/job_app?for=Cleo&token=1": "job-boards.greenhouse.io/cleo",
        "https://boards.greenhouse.io/embed/job_board?for=acme": "boards.greenhouse.io/acme",
        "https://jobs.dayforcehcm.com/en-US/asicsuf/CANDIDATEPORTAL/jobs/590": "jobs.dayforcehcm.com/asicsuf",
        "https://app.dover.com/apply/acme/123": "app.dover.com/acme",
        "https://wd1.myworkdaysite.com/en-US/recruiting/acme/External/job/X": "wd1.myworkdaysite.com/acme",
        "https://www.acme.com/careers/job/1": "acme.com",
    }
    for link, key in cases.items():
        assert B.board_key(link) == key, link


def test_board_key_never_the_whole_shared_host():
    for link in ["https://job-boards.greenhouse.io/embed/job_app?token=1", "https://jobs.lever.co/",
                 "https://workforcenow.adp.com/mascsr/default/mdf/recruitment/recruitment.html?cid=x", "https://jobs.workable.com/view/abc"]:
        assert B.board_key(link) is None, link


def test_board_key_rejects_junk_and_malformed():
    for link in [None, 12, "not a link", "https://[foo/jobs/1"]:
        assert B.board_key(link) is None


def test_same_board_for_posting_and_apply_link():
    assert B.board_key("https://stryker.wd1.myworkdayjobs.com/StrykerCareers/job/Irvine/M_R1") == \
        B.board_key("https://stryker.wd1.myworkdayjobs.com/en-US/StrykerCareers/job/Chicago/S_R2/apply")
    assert B.board_key("https://boards.greenhouse.io/acme/jobs/1") != B.board_key("https://boards.greenhouse.io/other/jobs/2")


def test_run_adds_applied_boards_jobs_open_us_with_vectors(tmp_path: Path):
    vectors = write_vectors(tmp_path / "v.parquet", {"m1": unit(0), "m2": unit(1), "x1": unit(2), "m3": unit(3), "g1": unit(4)})
    state = write_state(tmp_path / "s.parquet", [
        {"job_id": "m1", "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/A_1", "is_us": True, "title": "A"},
        {"job_id": "m2", "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/B_2", "is_us": False, "title": "B"},
        {"job_id": "m3", "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/C_3", "is_us": True, "title": "C", "closed_at": "2026-12-01"},
        {"job_id": "m4", "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/D_4", "is_us": True, "title": "D"},  # no vector
        {"job_id": "x1", "url": "https://other.wd1.myworkdayjobs.com/Jobs/job/E_5", "is_us": True, "title": "E"},
        # The Fleet's link is the employer's site; people applied on the Greenhouse apply link.
        {"job_id": "g1", "url": "https://acme.com/careers?gh_jid=1", "apply_url": "https://job-boards.greenhouse.io/embed/job_app?for=acme", "is_us": True, "title": "G"},
    ])
    inbox = {"candidates": [], "held": [], "boards": ["https://moto.wd5.myworkdayjobs.com/en-US/Careers/job/Z_9/apply",
                                                         "https://job-boards.greenhouse.io/acme/jobs/7"]}
    out = M.run(vectors, state, inbox)
    assert sorted(j["job_id"] for j in out["jobs"]) == ["g1", "m1"]
    assert out["stats"]["applied_boards"]["jobs"] == 2 and out["stats"]["picked"] == 0


def test_run_without_boards_is_unchanged(tmp_path: Path):
    vectors = write_vectors(tmp_path / "v.parquet", {"j1": unit(0)})
    state = write_state(tmp_path / "s.parquet", [{"job_id": "j1", "url": "https://a.com/j/1", "is_us": True, "title": "A"}])
    out = M.run(vectors, state, {"candidates": [], "held": []})
    assert out["jobs"] == [] and out["stats"]["applied_boards"]["boards"] == 0


def test_caps_keep_the_newest_and_share_the_total(tmp_path: Path):
    rows = [{"job_id": f"a{i}", "url": f"https://big.wd1.myworkdayjobs.com/C/job/{i}", "is_us": True, "title": "T",
             "posted_at": f"2026-12-{i + 1:02d}"} for i in range(5)]
    rows += [{"job_id": f"b{i}", "url": f"https://small.wd1.myworkdayjobs.com/C/job/{i}", "is_us": True, "title": "T",
              "posted_at": f"2026-11-{i + 1:02d}"} for i in range(2)]
    state = write_state(tmp_path / "s.parquet", rows)
    links = ["https://big.wd1.myworkdayjobs.com/C/job/x", "https://small.wd1.myworkdayjobs.com/C/job/y"]
    ids, _ = B.board_job_ids(state, links, cap=2)
    assert ids == {"a4", "a3", "b1", "b0"}
    ids, stats = B.board_job_ids(state, links, cap=5, total=3)
    assert len(ids) == 3 and stats["capped"] and {"a4", "b1"} <= ids  # boards in turn, newest first
    ids, _ = B.board_job_ids(state, links, embedded={"a0", "b0"})
    assert ids == {"a0", "b0"}  # unembedded jobs never use up the cap
