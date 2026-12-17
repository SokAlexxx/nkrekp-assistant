"""Тести перевірки редакцій T13 (без мережі)."""

import json
from datetime import datetime
from pathlib import Path

from requests.structures import CaseInsensitiveDict

from src import updates
from src.loader import KYIV, Act, OpenDataSource, Throttle

FIXTURES = Path(__file__).parent / "fixtures"
ACT_HTML = (FIXTURES / "act_sample.html").read_text(encoding="utf-8")

A13 = Act("A13", "https://zakon.rada.gov.ua/laws/show/v1468874-17", "v1468874-17", "sprint1", "2026-07-30", "opendata")
A10 = Act("A10", "https://zakon.rada.gov.ua/laws/show/v1466874-17", "v1466874-17", "sprint1", "2026-07-30", "opendata")
A07 = Act("A07", "https://zakon.rada.gov.ua/rada/show/v1887874-25", "v1887874-25", "sprint1", "2026-04-07", "local")
ROWS = {a.id: {"id": a.id, "rada_url": a.rada_url, "title": a.id, "market": "е/е", "activity": "трейдер"}
        for a in (A13, A10, A07)}
META = {"source": "stub", "nreg": "x", "redaction_date": "2026-07-30", "future_redaction_date": None,
        "future_redaction_undetermined": False, "last_modified": None}
NOW = lambda: datetime(2026, 12, 18, 2, 30, tzinfo=KYIV)


class StubSource:
    name = "stub"

    def __init__(self, html_by_id):
        self.html_by_id = html_by_id

    def get(self, act):
        return self.html_by_id[act.id], dict(META)


def run_check(tmp_path, html_by_id, acts, reindex=None):
    return updates.check_updates(
        StubSource(html_by_id), acts, ROWS,
        raw_dir=tmp_path / "raw", redactions_csv=tmp_path / "redactions.csv",
        chunks_dir=tmp_path / "chunks", reindex=reindex, now=NOW,
    )


def test_first_run_marks_new_and_chunks(tmp_path):
    calls = []
    res = run_check(tmp_path, {"A13": ACT_HTML}, [A13], reindex=calls.append)
    assert res.checked == ["A13"] and res.changed == ["A13"] and res.rechunked == ["A13"]
    assert (tmp_path / "chunks" / "A13.jsonl").exists()
    assert calls == [["A13"]] and res.reindexed is True


def test_unchanged_act_not_reindexed(tmp_path):
    run_check(tmp_path, {"A13": ACT_HTML}, [A13])
    calls = []
    res = run_check(tmp_path, {"A13": ACT_HTML}, [A13], reindex=calls.append)
    assert res.changed == [] and res.rechunked == [] and calls == [] and res.reindexed is None


def test_changed_hash_triggers_rechunk_and_reindex(tmp_path):
    run_check(tmp_path, {"A13": ACT_HTML, "A10": ACT_HTML}, [A13, A10])
    calls = []
    changed_html = ACT_HTML.replace("Ще один", "Змінений")
    assert changed_html != ACT_HTML
    res = run_check(tmp_path, {"A13": changed_html, "A10": ACT_HTML}, [A13, A10], reindex=calls.append)
    assert res.changed == ["A13"]
    assert calls == [["A13"]]


def test_without_reindex_function_only_warns(tmp_path, caplog):
    res = run_check(tmp_path, {"A13": ACT_HTML}, [A13], reindex=None)
    assert res.rechunked == ["A13"] and res.reindexed is None
    assert "T7" in caplog.text


def test_skipped_act_reported(tmp_path):
    class Failing(StubSource):
        def get(self, act):
            from src.loader import SkipAct
            raise SkipAct("HTTP 429 після 3 повторів")

    res = updates.check_updates(Failing({}), [A13], ROWS, raw_dir=tmp_path, redactions_csv=tmp_path / "r.csv",
                                chunks_dir=tmp_path / "c", now=NOW)
    assert res.skipped == ["A13"] and res.checked == []


def test_nregs_from_payload_any_shape():
    payload = {"list": [{"nreg": "v1468874-17", "datred": 20261217}, {"nreg": "2019-19"}],
                "v1466874-17": {"x": 1}, "count": 3, "title": "Список змін"}
    assert updates.nregs_from_payload(payload) == {"v1468874-17", "2019-19", "v1466874-17"}
    assert updates.nregs_from_payload([]) == set()


def test_filter_by_change_list_keeps_local():
    keep, rest = updates.filter_by_change_list([A13, A10, A07], {"v1468874-17"})
    assert [a.id for a in keep] == ["A13", "A07"]
    assert [a.id for a in rest] == ["A10"]
    keep, rest = updates.filter_by_change_list([A13, A10], None)
    assert [a.id for a in keep] == ["A13", "A10"] and rest == []


class FakeResponse:
    def __init__(self, status_code=200, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = CaseInsensitiveDict(headers or {})


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, dict(headers or {})))
        return self.responses.pop(0)


def make_opendata(tmp_path, responses):
    session = FakeSession(responses)
    src = OpenDataSource(session=session, raw_dir=tmp_path, throttle=Throttle(sleep=lambda s: None))
    return src, session


def test_fetch_change_list_json(tmp_path):
    body = json.dumps([{"nreg": "v1468874-17"}]).encode("utf-8")
    src, session = make_opendata(tmp_path, [FakeResponse(200, body, {"Content-Type": "application/json"})])
    assert updates.fetch_change_list(src) == {"v1468874-17"}
    url, headers = session.calls[0]
    assert url == "https://data.rada.gov.ua/laws/main/r.json"
    assert headers["User-Agent"] == "OpenData"


def test_fetch_change_list_maintenance_html_is_error(tmp_path):
    html = (FIXTURES / "maintenance.html").read_bytes()
    src, _ = make_opendata(tmp_path, [FakeResponse(200, html, {"Content-Type": "text/html; charset=utf-8"})])
    assert updates.fetch_change_list(src) is None


def test_fetch_change_list_http_error(tmp_path):
    src, _ = make_opendata(tmp_path, [FakeResponse(500)])
    assert updates.fetch_change_list(src) is None


def test_github_outputs(tmp_path):
    res = updates.UpdateResult(checked=["A13", "A10"], changed=["A13"], skipped=["A07"], rechunked=["A13"])
    summary, output = tmp_path / "summary.md", tmp_path / "out.txt"
    updates.write_github_outputs(res, {"GITHUB_STEP_SUMMARY": str(summary), "GITHUB_OUTPUT": str(output)})
    assert "| Змінено або нові (1) | A13 |" in summary.read_text(encoding="utf-8")
    assert "data.rada.gov.ua" in summary.read_text(encoding="utf-8")
    assert output.read_text(encoding="utf-8") == "changed=A13\nskipped=A07\n"
