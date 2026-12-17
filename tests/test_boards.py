"""Employers people applied to (D46): their boards' open US jobs are sent like matches."""
from pathlib import Path

from matcher import boards as B
from matcher import match as M
from tests.test_match import unit, write_state, write_vectors


def test_board_key_on_real_application_links():
    assert B.board_key("https://motorolasolutions.wd5.myworkdayjobs.com/en-US/Careers/job/Chicago-IL/Marketing-Business-Analyst_R69033") == "motorolasolutions.wd5.myworkdayjobs.com"
    assert B.board_key("https://recruiting2.ultipro.com/HUS1001HUSCH/JobBoard/b6637591-8c8d/OpportunityApply?opportunityId=1") == "recruiting2.ultipro.com/hus1001husch"
    assert B.board_key("https://job-boards.greenhouse.io/olipop/jobs/8235056003") == "job-boards.greenhouse.io/olipop"
    assert B.board_key("https://jobs.lever.co/wpromote/0ff8aaeb") == "jobs.lever.co/wpromote"
    assert B.board_key("https://jobs.smartrecruiters.com/oneclick-ui/company/BoschGroup/publication/3ed0cbf6") == "jobs.smartrecruiters.com/boschgroup"
    assert B.board_key("https://www.amazon.jobs/en-US/applicant/jobs/10437000") == "amazon.jobs"
    assert B.board_key("https://uscareers-docusign.icims.com/jobs/30698/x") == "uscareers-docusign.icims.com"
    assert B.board_key("https://job-boards.greenhouse.io/embed/job_app?for=Cleo&token=123") == "job-boards.greenhouse.io/cleo"
    assert B.board_key("https://job-boards.greenhouse.io/embed/job_app?token=123") is None


def test_board_key_same_board_for_the_fleet_link_and_the_apply_link():
    # The Fleet stores the posting link; people apply on a deeper link of the same board.
    assert B.board_key("https://stryker.wd1.myworkdayjobs.com/StrykerCareers/job/Irvine/Manager_R1") == \
        B.board_key("https://stryker.wd1.myworkdayjobs.com/en-US/StrykerCareers/job/Chicago/Sales_R2/apply")
    assert B.board_key("https://boards.greenhouse.io/acme/jobs/1") != B.board_key("https://boards.greenhouse.io/other/jobs/2")


def test_board_key_rejects_junk():
    assert B.board_key(None) is None
    assert B.board_key("not a link") is None
    assert B.board_key("https://jobs.lever.co/") is None


def test_run_adds_applied_boards_jobs_open_us_only_with_vectors(tmp_path: Path):
    vectors = write_vectors(tmp_path / "v.parquet", {"m1": unit(0), "m2": unit(1), "x1": unit(2), "m3": unit(3)})
    state = write_state(tmp_path / "s.parquet", [
        {"job_id": "m1", "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/A_1", "is_us": True, "title": "A"},
        {"job_id": "m2", "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/B_2", "is_us": False, "title": "B"},
        {"job_id": "m3", "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/C_3", "is_us": True, "title": "C", "closed_at": "2026-12-01"},
        {"job_id": "m4", "url": "https://moto.wd5.myworkdayjobs.com/Careers/job/D_4", "is_us": True, "title": "D"},  # no vector
        {"job_id": "x1", "url": "https://other.wd1.myworkdayjobs.com/Jobs/job/E_5", "is_us": True, "title": "E"},
    ])
    inbox = {"candidates": [], "held": [], "boards": ["https://moto.wd5.myworkdayjobs.com/en-US/Careers/job/Z_9/apply"]}
    out = M.run(vectors, state, inbox)
    assert [j["job_id"] for j in out["jobs"]] == ["m1"]  # open, US, has a vector; not the other employer
    assert out["stats"]["applied_boards"] == {"asked": 1, "boards": 1, "boards_found": 1, "jobs": 2}


def test_run_without_boards_is_unchanged(tmp_path: Path):
    vectors = write_vectors(tmp_path / "v.parquet", {"j1": unit(0)})
    state = write_state(tmp_path / "s.parquet", [{"job_id": "j1", "url": "https://a.com/j/1", "is_us": True, "title": "A"}])
    out = M.run(vectors, state, {"candidates": [], "held": []})
    assert out["jobs"] == [] and out["stats"]["applied_boards"]["boards"] == 0


def test_cap_keeps_the_newest(tmp_path: Path):
    state = write_state(tmp_path / "s.parquet", [
        {"job_id": f"j{i}", "url": f"https://big.wd1.myworkdayjobs.com/C/job/{i}", "is_us": True, "title": "T",
         "posted_at": f"2026-12-{i + 1:02d}"} for i in range(5)])
    ids, _ = B.board_job_ids(state, ["https://big.wd1.myworkdayjobs.com/C/job/x"], cap=2)
    assert ids == {"j4", "j3"}
