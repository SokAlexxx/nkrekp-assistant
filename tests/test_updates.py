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
