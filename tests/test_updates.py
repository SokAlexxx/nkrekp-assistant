"""Тести перевірки редакцій T13 (без мережі)."""

from datetime import datetime
from pathlib import Path

from src import updates
from src.loader import KYIV, Act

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


def test_check_caption_formats_dates(tmp_path):
    checks = {
        "A13": {"redaction_date": "2026-07-30", "checked_at": "2026-12-18T03:00:05+02:00",
                "future_redaction_date": "", "future_redaction_undetermined": "false"},
        "A10": {"redaction_date": "2026-07-30", "checked_at": "2026-12-18T01:00:05+00:00",
                "future_redaction_date": "", "future_redaction_undetermined": "true"},
        "A06": {"redaction_date": "2026-07-30", "checked_at": "2026-12-18T03:00:05+02:00",
                "future_redaction_date": "2027-03-01", "future_redaction_undetermined": "true"},
    }
    assert updates.check_caption("A13", checks) == "Редакція від 30.07.2026 · перевірено 18.12.2026 03:00"
    assert updates.check_caption("A10", checks) == (
        "Редакція від 30.07.2026 · перевірено 18.12.2026 03:00 · є зміни, дату набрання чинності не визначено")
    assert updates.check_caption("A06", checks).endswith("нова редакція з 01.03.2027")
    assert updates.check_caption("A99", checks) == "Редакцію ще не перевірено"


def test_last_checks_reads_journal(tmp_path):
    run_check(tmp_path, {"A13": ACT_HTML}, [A13])
    checks = updates.last_checks(tmp_path / "redactions.csv")
    assert checks["A13"]["checked_at"] == "2026-12-18T02:30:00+02:00"
    assert "3000" not in updates.check_caption("A13", checks)


def test_github_outputs(tmp_path):
    res = updates.UpdateResult(checked=["A13", "A10"], changed=["A13"], skipped=["A07"], rechunked=["A13"])
    summary, output = tmp_path / "summary.md", tmp_path / "out.txt"
    updates.write_github_outputs(res, {"GITHUB_STEP_SUMMARY": str(summary), "GITHUB_OUTPUT": str(output)})
    assert "| Змінено або нові (1) | A13 |" in summary.read_text(encoding="utf-8")
    assert "data.rada.gov.ua" in summary.read_text(encoding="utf-8")
    assert output.read_text(encoding="utf-8") == "changed=A13\nskipped=A07\n"


def test_find_reindex_uses_reindex_act_per_act(tmp_path, monkeypatch):
    import sys
    import types

    calls = []
    fake = types.ModuleType("src.index")
    fake.INDEX_DIR = tmp_path / "index"
    fake.get_client = lambda d: ("client", d)
    fake.get_embed_model = lambda: "embed"
    fake.reindex_act = lambda act_id, chunks_dir, client, embed: calls.append((act_id, chunks_dir, client, embed))
    monkeypatch.setitem(sys.modules, "src.index", fake)
    monkeypatch.setattr(updates.importlib.util, "find_spec", lambda name: object())

    assert updates.find_reindex(tmp_path / "chunks") is None  # індексу ще немає
    fake.INDEX_DIR.mkdir()
    fn = updates.find_reindex(tmp_path / "chunks")
    fn(["A13", "A10"])
    assert [c[0] for c in calls] == ["A13", "A10"]
    assert calls[0][1:] == (tmp_path / "chunks", ("client", fake.INDEX_DIR), "embed")


# ---------------------------------------------------------------- T14a: список змін Ради (r.json)

import json  # noqa: E402

import pytest  # noqa: E402

from src.loader import MaintenanceError, OpenDataSource, Throttle  # noqa: E402
from test_loader import FakeClock, FakeResponse, FakeSession  # noqa: E402

DOCS = Path(__file__).parent.parent / "docs"
# Скорочений реальний r.json (data.rada.gov.ua/laws/main/r.json, 18.12.2026): 5 з 638 записів.
SAMPLE_R = DOCS / "api-sample-r.json"
A03 = Act("A03", "https://zakon.rada.gov.ua/laws/show/2019-19", "2019-19", "sprint2", "2026-10-01", "opendata")
A20 = Act("A20", "https://zakon.rada.gov.ua/laws/show/v0309874-18", "v0309874-18", "sprint2", None, "opendata")
ROWS_CR = {**ROWS, **{a.id: {"id": a.id, "rada_url": a.rada_url, "title": a.id, "market": "е/е", "activity": "усі"}
                      for a in (A03, A20)}}
LATER = lambda: datetime(2026, 12, 19, 3, 0, tzinfo=KYIV)


def test_changed_nregs_from_sample():
    nregs = updates.changed_nregs(json.loads(SAMPLE_R.read_text(encoding="utf-8")))
    assert {"2019-19", "v0309874-18", "n0502500-26"} <= nregs
    assert len(nregs) == 5  # кириличні номери інших органів теж у множині, але з реєстром не перетнуться
    assert A13.nreg not in nregs


def test_changed_nregs_fallback_unknown_structure():
    data = {"items": [{"doc": {"id": "v0309874-18"}}, "2019-19", "не номер", 42]}
    assert updates.changed_nregs(data) == {"v0309874-18", "2019-19"}


def journal_with(tmp_path, *acts):
    csv_path = tmp_path / "redactions.csv"
    for a in acts:
        updates.loader._append_redaction(csv_path, {
            "act_id": a.id, "source": "opendata", "redaction_date": "2026-07-30",
            "future_redaction_undetermined": False, "text_sha256": "old", "checked_at": "2026-12-18T01:00:00+02:00",
            "changed": "false"})
    return csv_path


def test_plan_changes(tmp_path):
    journal = updates.loader._last_rows(journal_with(tmp_path, A13, A10, A03))
    plan = updates.plan_changes([A13, A10, A07, A03, A20], {"2019-19", "v0309874-18"}, journal)
    assert [a.id for a in plan.to_update] == ["A03"]
    assert [a.id for a in plan.unlisted] == ["A13", "A10"]
    assert [a.id for a in plan.not_opendata] == ["A07"]
    assert [a.id for a in plan.not_loaded] == ["A20"]


def test_dry_run_changes_nothing(tmp_path):
    csv_path = journal_with(tmp_path, A13, A03)
    before = csv_path.read_text(encoding="utf-8")
    source = StubSource({})  # будь-який get() упав би з KeyError
    plan, res = updates.update_from_changes(
        updates.load_changes_file(SAMPLE_R), source, [A13, A03, A07], ROWS_CR, dry_run=True,
        raw_dir=tmp_path / "raw", redactions_csv=csv_path, chunks_dir=tmp_path / "chunks")
    assert res is None
    assert [a.id for a in plan.to_update] == ["A03"]
    assert csv_path.read_text(encoding="utf-8") == before
    assert not (tmp_path / "chunks").exists()
    text = updates.render_plan(plan, updates.load_changes_file(SAMPLE_R), updates.loader._last_rows(csv_path))
    assert "Було б оновлено (loader → chunker → index --act): 1" in text and "A03 2019-19" in text
    assert "локальний файл" in text


class CountingSource(StubSource):
    def __init__(self, html_by_id):
        super().__init__(html_by_id)
        self.calls = []

    def get(self, act):
        self.calls.append(act.id)
        return super().get(act)


def test_only_listed_acts_reloaded_and_reindexed(tmp_path):
    csv_path = journal_with(tmp_path, A13, A10, A03, A20)
    source = CountingSource({"A03": ACT_HTML, "A20": ACT_HTML})
    reindexed = []
    plan, res = updates.update_from_changes(
        updates.load_changes_file(SAMPLE_R), source, [A13, A10, A07, A03, A20], ROWS_CR,
        raw_dir=tmp_path / "raw", redactions_csv=csv_path, chunks_dir=tmp_path / "chunks",
        reindex=reindexed.extend, now=LATER)
    assert source.calls == ["A03", "A20"]  # A13, A10 (немає у списку) і A07 (local) не завантажуються
    assert res.changed == ["A03", "A20"]  # хеш тексту змінився
    assert res.rechunked == ["A03", "A20"] and reindexed == ["A03", "A20"]
    assert (tmp_path / "chunks" / "A03.jsonl").exists() and not (tmp_path / "chunks" / "A13.jsonl").exists()
    last = updates.last_checks(csv_path)
    assert last["A03"]["changed"] == "true"
    # акти без змін за списком: нова дата перевірки, ті ж редакція й хеш
    assert last["A13"] == {**last["A13"], "changed": "false", "text_sha256": "old",
                           "redaction_date": "2026-07-30", "checked_at": "2026-12-19T03:00:00+02:00"}
    assert "A07" not in last


def test_listed_but_unchanged_text_not_rechunked(tmp_path):
    csv_path = tmp_path / "redactions.csv"
    source = CountingSource({"A03": ACT_HTML})
    updates.check_updates(source, [A03], ROWS_CR, raw_dir=tmp_path / "raw", redactions_csv=csv_path,
                          chunks_dir=tmp_path / "chunks", now=NOW)  # перше завантаження
    reindexed = []
    _, res = updates.update_from_changes(
        updates.load_changes_file(SAMPLE_R), source, [A03], ROWS_CR, raw_dir=tmp_path / "raw",
        redactions_csv=csv_path, chunks_dir=tmp_path / "chunks", reindex=reindexed.extend, now=LATER)
    assert res.checked == ["A03"] and res.changed == [] and reindexed == []
    assert updates.last_checks(csv_path)["A03"]["changed"] == "false"


# ---------------------------------------------------------------- запит r.json


def r_resp(body: bytes, lm="Fri, 18 Dec 2026 00:05:15 GMT", ctype="application/json; charset=utf-8"):
    return FakeResponse(200, body, {"Content-Type": ctype, "Last-Modified": lm})


def opendata(tmp_path, responses, sleeps=None):
    session = FakeSession(responses)
    sleeps = sleeps if sleeps is not None else []
    src = OpenDataSource(session=session, raw_dir=tmp_path / "raw",
                         throttle=Throttle(clock=FakeClock(10), sleep=sleeps.append))
    return src, session


def test_fetch_changes_caches_and_uses_if_modified_since(tmp_path):
    body = SAMPLE_R.read_bytes()
    src, session = opendata(tmp_path, [r_resp(body), FakeResponse(304)])
    first = updates.fetch_changes(src, tmp_path / "raw")
    assert "2019-19" in first.nregs and not first.from_cache
    url, headers = session.calls[0]
    assert url == "https://data.rada.gov.ua/laws/main/r.json"
    assert headers["User-Agent"] == "OpenData" and "If-Modified-Since" not in headers
    assert (tmp_path / "raw" / "r.json").exists()

    second = updates.fetch_changes(src, tmp_path / "raw")
    assert session.calls[1][1]["If-Modified-Since"] == "Fri, 18 Dec 2026 00:05:15 GMT"
    assert second.from_cache and second.nregs == first.nregs


def test_fetch_changes_html_is_error(tmp_path):
    page = "<html><body>Профілактичні роботи</body></html>".encode("utf-8")
    src, _ = opendata(tmp_path, [r_resp(page, ctype="text/html; charset=utf-8")])
    with pytest.raises(MaintenanceError):
        updates.fetch_changes(src, tmp_path / "raw")
    assert not (tmp_path / "raw" / "r.json").exists()


def test_fetch_changes_429_retries_with_pause(tmp_path):
    sleeps = []
    src, session = opendata(tmp_path, [FakeResponse(429), r_resp(SAMPLE_R.read_bytes())], sleeps)
    assert "2019-19" in updates.fetch_changes(src, tmp_path / "raw").nregs
    assert len(session.calls) == 2 and 60 in sleeps


def test_cli_dry_run_requires_changes():
    with pytest.raises(SystemExit):
        updates.main(["--dry-run"])


def test_cli_changes_dry_run_from_file(tmp_path, capsys, monkeypatch):
    reg = tmp_path / "registry"
    reg.mkdir()
    (reg / "acts.csv").write_text(
        "id,title,market,activity,mvp_group,rada_url,source\n"
        f"A03,Закон,е/е,усі,sprint2,{A03.rada_url},opendata\n"
        f"A13,ЛУ,е/е,трейдер,sprint1,{A13.rada_url},opendata\n", encoding="utf-8")
    csv_path = journal_with(tmp_path, A03, A13)
    before = csv_path.read_text(encoding="utf-8")
    monkeypatch.setattr(updates, "LOG_FILE", tmp_path / "updates.log")
    code = updates.main(["--changes", "--dry-run", "--changes-file", str(SAMPLE_R), "--registry-dir", str(reg),
                         "--redactions", str(csv_path), "--raw-dir", str(tmp_path / "raw")])
    out = capsys.readouterr().out
    assert code == 0 and out.startswith("[dry-run]") and "A03 2019-19" in out
    assert csv_path.read_text(encoding="utf-8") == before
