"""era5._Reusing against a fake CDS account: reuse an identical job, submit otherwise, wait out a full queue."""

from typing import Any

import pytest

from ingest import era5

REQ = {
    "product_type": ["reanalysis"],
    "variable": ["10m_v_component_of_wind", "10m_u_component_of_wind"],
    "year": ["2026"],
    "month": ["09"],
    "day": ["01", "02"],
    "time": ["00:00", "01:00"],
    "area": [51.95, -10.6, 51.1, -7.9],
    "data_format": "netcdf",
    "download_format": "unarchived",
}
QUEUE_FULL = (
    "The job has been rejected\nMaximum number queued requests for this dataset has been reached."
)


class Remote:
    def __init__(self, account: Any, rid, dataset, request, outcome):
        self.account, self.request_id, self.collection_id = account, rid, dataset
        self.request, self.outcome = request, outcome  # outcome: "ok" or an error message

    def download(self, target):
        self.account.downloads.append(self.request_id)
        if self.outcome == "http-queue-full":  # seen live: the refusal comes as requests' HTTPError
            raise OSError(f"400 Client Error: Bad Request\n{QUEUE_FULL}")
        if self.outcome != "ok":
            raise RuntimeError(self.outcome)  # the client's ProcessingFailedError is a RuntimeError
        return target


class Jobs:
    def __init__(self, ids):
        self.request_ids = ids


class Account:
    """The ecmwf.datastores.Client calls _Reusing makes, over a list of jobs (newest first)."""

    def __init__(self, jobs=(), submits=()):
        self.jobs = {r.request_id: r for r in jobs}
        self.order = [r.request_id for r in jobs]
        self.submit_outcomes = list(submits)  # outcome of each successive submit
        self.submitted, self.downloads, self.statuses = [], [], []

    def get_jobs(self, limit=None, sortby=None, status=None):
        self.statuses = status
        return Jobs(self.order[:limit])

    def get_remote(self, rid):
        return self.jobs[rid]

    def submit(self, dataset, request):
        rid = f"new{len(self.submitted)}"
        self.submitted.append((dataset, request))
        remote = Remote(self, rid, dataset, request, self.submit_outcomes.pop(0))
        self.jobs[rid] = remote
        return remote


@pytest.fixture
def sleeps(monkeypatch):
    slept = []
    monkeypatch.setattr(era5.time, "sleep", slept.append)
    return slept


def _cds_form(request):
    """How CDS echoes a request back (seen on real jobs): lists of strings in its own order; area as numbers."""
    return {
        k: v if k == "area" else sorted(str(x) for x in v) if isinstance(v, list) else [str(v)]
        for k, v in request.items()
    }


def test_identical_job_on_the_account_is_reused_not_resubmitted(sleeps):
    acc = Account(jobs=[Remote(None, "old", era5._DATASET, _cds_form(REQ), "ok")])
    acc.jobs["old"].account = acc
    era5._Reusing(acc).retrieve(era5._DATASET, REQ, "t.nc")
    assert acc.submitted == [] and acc.downloads == ["old"]
    assert set(acc.statuses or []) == {
        "accepted",
        "running",
        "successful",
    }  # never failed or rejected jobs


@pytest.mark.parametrize(
    "change",
    [
        {"month": ["10"]},
        {"area": [52.0, -10.6, 51.1, -7.9]},
        {"variable": ["10m_u_component_of_wind"]},
    ],
)
def test_a_different_job_is_not_reused(sleeps, change):
    other = Remote(None, "old", era5._DATASET, _cds_form({**REQ, **change}), "ok")
    acc = Account(jobs=[other], submits=["ok"])
    other.account = acc
    era5._Reusing(acc).retrieve(era5._DATASET, REQ, "t.nc")
    assert acc.submitted == [(era5._DATASET, REQ)] and acc.downloads == ["new0"]


def test_same_request_on_another_dataset_is_not_reused(sleeps):
    other = Remote(None, "old", "reanalysis-era5-land", _cds_form(REQ), "ok")
    acc = Account(jobs=[other], submits=["ok"])
    other.account = acc
    era5._Reusing(acc).retrieve(era5._DATASET, REQ, "t.nc")
    assert acc.downloads == ["new0"]


def test_full_queue_waits_and_resubmits(sleeps):
    acc = Account(submits=[QUEUE_FULL, "http-queue-full", "ok"])
    era5._Reusing(acc).retrieve(era5._DATASET, REQ, "t.nc")
    assert len(acc.submitted) == 3 and acc.downloads[-1] == "new2"
    assert sleeps == [era5._QUEUE_RETRY_S] * 2


def test_full_queue_gives_up_after_the_wait_limit(sleeps, monkeypatch):
    clock = iter(range(0, 10**9, era5._QUEUE_RETRY_S))
    monkeypatch.setattr(era5.time, "monotonic", lambda: next(clock))
    acc = Account(submits=[QUEUE_FULL] * 10**4)
    with pytest.raises(RuntimeError, match="Maximum number queued"):
        era5._Reusing(acc).retrieve(era5._DATASET, REQ, "t.nc")
    assert (
        len(sleeps) == era5._QUEUE_WAIT_S // era5._QUEUE_RETRY_S - 1
    )  # the last refusal is raised


def test_any_other_failure_is_raised_at_once(sleeps):
    acc = Account(submits=["required licences not accepted"])
    with pytest.raises(RuntimeError, match="licences"):
        era5._Reusing(acc).retrieve(era5._DATASET, REQ, "t.nc")
    assert sleeps == []


def test_no_grid_is_not_the_quarter_degree_grid(sleeps):
    """Without `grid`, CDS gives wave height on 0.5° and wind on 0.25° (seen 29 Nov): a different request."""
    old = Remote(None, "old", era5._DATASET, _cds_form(REQ), "ok")
    acc = Account(jobs=[old], submits=["ok"])
    old.account = acc
    era5._Reusing(acc).retrieve(era5._DATASET, {**REQ, "grid": [0.25, 0.25]}, "t.nc")
    assert acc.downloads == ["new0"]


def test_submit_all_queues_every_month_without_a_job(sleeps):
    done = Remote(None, "aug", era5._DATASET, _cds_form({**REQ, "month": ["08"]}), "ok")
    acc = Account(jobs=[done], submits=["ok", "ok"])
    done.account = acc
    months = [{**REQ, "month": [m]} for m in ("08", "09", "10")]
    era5._Reusing(acc).submit_all(era5._DATASET, months)
    assert [r["month"] for _, r in acc.submitted] == [["09"], ["10"]]  # August already has a job


def test_submit_all_stops_quietly_at_a_full_queue(sleeps):
    class Full(Account):
        def submit(self, dataset, request):
            self.submitted.append((dataset, request))
            raise RuntimeError(QUEUE_FULL)

    acc = Full()
    era5._Reusing(acc).submit_all(era5._DATASET, [{**REQ, "month": [m]} for m in ("09", "10")])
    assert len(acc.submitted) == 1  # stopped at the first refusal, no exception


def test_a_coarser_grid_is_a_different_request(sleeps):
    old = Remote(None, "old", era5._DATASET, _cds_form({**REQ, "grid": [1.0, 1.0]}), "ok")
    acc = Account(jobs=[old], submits=["ok"])
    old.account = acc
    era5._Reusing(acc).retrieve(era5._DATASET, REQ, "t.nc")
    assert acc.downloads == ["new0"]
