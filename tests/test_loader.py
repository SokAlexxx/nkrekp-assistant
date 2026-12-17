import copy
import csv
import hashlib
import json
import logging
from datetime import date, datetime
from pathlib import Path

import pytest
from requests.structures import CaseInsensitiveDict

from src import loader
from src.loader import (
    KYIV,
    Act,
    LocalFileSource,
    MaintenanceError,
    OpenDataSource,
    SkipAct,
    Throttle,
    UNDETERMINED,
    api_date,
    extract_act_body,
    find_act_container,
    parse_html_header,
    pick_source,
    load_registry,
    nreg_from_url,
    normalize_text,
    parse_card,
    run,
    select_acts,
    text_sha256,
)

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TODAY = date(2026, 12, 17)

CARD = json.loads((DOCS / "api-sample-card.json").read_text(encoding="utf-8"))
CARD_FUTURE = json.loads((DOCS / "api-sample-card-future.json").read_text(encoding="utf-8"))
ACT_HTML = (FIXTURES / "act_sample.html").read_text(encoding="utf-8")
RADA_HEADER_HTML = (FIXTURES / "act_rada_header.html").read_text(encoding="utf-8")
MAINTENANCE_HTML = (FIXTURES / "maintenance.html").read_text(encoding="utf-8")

A13 = Act("A13", "https://zakon.rada.gov.ua/laws/show/v1468874-17", "v1468874-17", "sprint1", "2026-07-30", "opendata")
A10 = Act("A10", "https://zakon.rada.gov.ua/laws/show/v1466874-17", "v1466874-17", "sprint1", "2026-07-30", "opendata")
A07 = Act("A07", "https://zakon.rada.gov.ua/rada/show/v1887874-25", "v1887874-25", "sprint1", "2026-04-07", "local")


# ---------------------------------------------------------------- картка


def test_api_date():
    assert api_date(20260730) == date(2026, 7, 30)
    assert api_date(30000101) is UNDETERMINED
    assert api_date(None) is None
    assert api_date("bad") is None


def test_parse_card_current_only():
    info = parse_card(CARD, TODAY)
    assert info.redaction_date == "2026-07-30"
    assert info.adopted == "2017-12-27"
    assert info.future_redaction_date is None
    assert info.future_redaction_undetermined is False
    assert info.history[0] == "2017-12-27"
    assert info.history[-1] == "2026-07-30"


def test_parse_card_undetermined_future():
    info = parse_card(CARD_FUTURE, TODAY)
    assert info.redaction_date == "2026-07-30"
    assert info.future_redaction_date is None
    assert info.future_redaction_undetermined is True
    assert "3000-01-01" not in json.dumps(info.__dict__)


def test_parse_card_dated_future():
    card = copy.deepcopy(CARD)
    card["hist"].append({"podid": 0, "pidstava": "v9999874-26", "poddat": 20270101})
    info = parse_card(card, TODAY)
    assert info.future_redaction_date == "2027-01-01"
    assert info.future_redaction_undetermined is False


def test_parse_card_ignores_status():
    card = dict(CARD, status=1)
    assert parse_card(card, TODAY) == parse_card(CARD, TODAY)


# ---------------------------------------------------------------- реєстр і текст


def test_nreg_from_url():
    assert nreg_from_url("https://zakon.rada.gov.ua/laws/show/v1468874-17") == "v1468874-17"
    assert nreg_from_url("https://zakon.rada.gov.ua/laws/show/1540-19/") == "1540-19"


def test_load_registry_sprint1():
    acts = load_registry(ROOT / "data" / "registry")
    sprint1 = select_acts(acts, group="sprint1")
    assert len(sprint1) == 12
    by_id = {a.id: a for a in sprint1}
    assert by_id["A13"].nreg == "v1468874-17"
    assert by_id["A10"].nreg == "v1466874-17"
    assert len(select_acts(acts, all_acts=True)) == len(acts)


def test_registry_source_column():
    acts = load_registry(ROOT / "data" / "registry")
    assert {a.source for a in acts} <= {"opendata", "local"}
    local_ids = {a.id for a in acts if a.source == "local"}
    assert local_ids == {"A07", "A15", "A16", "A17"}
    for a in acts:
        if a.source == "local":
            assert "/rada/show/" in a.rada_url
    assert {a.id: a for a in acts}["A07"].nreg == "v1887874-25"


def test_normalize_text_whitespace_stable():
    a = "<p>Пункт   1.</p>\n\n<p>Текст&nbsp;тут</p>"
    b = "<div><p>Пункт 1.</p><p>  Текст тут  </p></div>"
    assert normalize_text(a) == normalize_text(b) == "Пункт 1.\nТекст тут"
    assert ".rvps2" not in normalize_text(ACT_HTML)


# ---------------------------------------------------------------- Throttle


class FakeClock:
    def __init__(self, hour):
        self.hour = hour

    def __call__(self):
        return datetime(2026, 12, 17, self.hour, 0, tzinfo=KYIV)


def test_throttle_day_night_and_first_request():
    sleeps = []
    t = Throttle(clock=FakeClock(10), sleep=sleeps.append)
    t.wait()
    assert sleeps == []
    t.wait()
    assert 5 <= sleeps[-1] <= 7

    t.clock = FakeClock(22)
    t.wait()
    assert sleeps[-1] == pytest.approx(1.1)


# ---------------------------------------------------------------- OpenDataSource


class FakeResponse:
    def __init__(self, status_code=200, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = CaseInsensitiveDict(headers or {})


def json_resp(card, lm="Wed, 30 Jul 2026 10:00:00 GMT"):
    return FakeResponse(
        200,
        json.dumps(card, ensure_ascii=False).encode("utf-8"),
        {"Content-Type": "application/json; charset=utf-8", "Last-Modified": lm},
    )


def html_resp(html, lm="Wed, 30 Jul 2026 11:00:00 GMT"):
    return FakeResponse(
        200, html.encode("utf-8"), {"Content-Type": "text/html; charset=utf-8", "Last-Modified": lm}
    )


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, dict(headers or {})))
        return self.responses.pop(0)


def make_source(tmp_path, responses):
    sleeps = []
    session = FakeSession(responses)
    src = OpenDataSource(
        session=session,
        raw_dir=tmp_path,
        throttle=Throttle(clock=FakeClock(10), sleep=sleeps.append),
        today=lambda: TODAY,
    )
    return src, session, sleeps


def test_opendata_urls_headers_and_meta(tmp_path):
    src, session, _ = make_source(tmp_path, [json_resp(CARD), html_resp(ACT_HTML)])
    html, meta = src.get(A13)
    assert [c[0] for c in session.calls] == [
        "https://data.rada.gov.ua/laws/card/v1468874-17.json",
        "https://data.rada.gov.ua/laws/show/v1468874-17",
    ]
    assert all(c[1]["User-Agent"] == "OpenData" for c in session.calls)
    assert all("If-Modified-Since" not in c[1] for c in session.calls)
    assert html == ACT_HTML
    assert meta["redaction_date"] == "2026-07-30"
    assert meta["future_redaction_date"] is None
    assert meta["future_redaction_undetermined"] is False
    assert meta["last_modified"] == "Wed, 30 Jul 2026 11:00:00 GMT"
    assert (tmp_path / "A13.card.json").exists()


def test_opendata_future_undetermined(tmp_path):
    src, _, _ = make_source(tmp_path, [json_resp(CARD_FUTURE), html_resp(ACT_HTML)])
    _, meta = src.get(A10)
    assert meta["redaction_date"] == "2026-07-30"
    assert meta["future_redaction_date"] is None
    assert meta["future_redaction_undetermined"] is True


def test_opendata_if_modified_since_and_304(tmp_path):
    src, session, _ = make_source(tmp_path, [json_resp(CARD), html_resp(ACT_HTML)])
    run(src, [A13], raw_dir=tmp_path, redactions_csv=tmp_path / "r.csv",
        now=lambda: datetime(2026, 12, 17, 10, tzinfo=KYIV))

    src2, session2, _ = make_source(tmp_path, [FakeResponse(304), FakeResponse(304)])
    html, meta = src2.get(A13)
    assert session2.calls[0][1]["If-Modified-Since"] == "Wed, 30 Jul 2026 10:00:00 GMT"
    assert session2.calls[1][1]["If-Modified-Since"] == "Wed, 30 Jul 2026 11:00:00 GMT"
    assert html == ACT_HTML
    assert meta["redaction_date"] == "2026-07-30"


def test_opendata_429_retries_then_skip(tmp_path):
    src, session, sleeps = make_source(tmp_path, [FakeResponse(429)] * 4)
    with pytest.raises(SkipAct):
        src.get(A13)
    assert len(session.calls) == 4
    assert sleeps.count(60) == 3


def test_opendata_403_then_success(tmp_path):
    src, _, sleeps = make_source(tmp_path, [FakeResponse(403), json_resp(CARD), html_resp(ACT_HTML)])
    _, meta = src.get(A13)
    assert meta["redaction_date"] == "2026-07-30"
    assert sleeps.count(60) == 1


def test_opendata_html_instead_of_json(tmp_path):
    src, _, _ = make_source(tmp_path, [html_resp(MAINTENANCE_HTML)])
    with pytest.raises(MaintenanceError):
        src.get(A13)
    assert not (tmp_path / "A13.card.json").exists()


def test_opendata_maintenance_text(tmp_path):
    src, _, _ = make_source(tmp_path, [json_resp(CARD), html_resp(MAINTENANCE_HTML)])
    with pytest.raises(MaintenanceError):
        src.get(A13)


def test_run_skips_maintenance_without_writing(tmp_path):
    src, _, _ = make_source(tmp_path, [html_resp(MAINTENANCE_HTML)])
    result = run(src, [A13], raw_dir=tmp_path, redactions_csv=tmp_path / "r.csv")
    assert result == {"ok": [], "skipped": ["A13"]}
    assert not (tmp_path / "A13.html").exists()
    assert not (tmp_path / "r.csv").exists()


# ---------------------------------------------------------------- run


class StubSource:
    name = "stub"

    def __init__(self, html, meta):
        self.html, self.meta = html, meta

    def get(self, act):
        return self.html, dict(self.meta)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_run_writes_files_and_changed(tmp_path):
    meta = {"source": "stub", "nreg": "v1468874-17", "redaction_date": "2026-07-30",
            "future_redaction_date": None, "future_redaction_undetermined": False,
            "last_modified": None}
    csv_path = tmp_path / "redactions.csv"
    now = lambda: datetime(2026, 12, 17, 10, 30, tzinfo=KYIV)

    run(StubSource(ACT_HTML, meta), [A13], raw_dir=tmp_path, redactions_csv=csv_path, now=now)
    assert (tmp_path / "A13.html").read_text(encoding="utf-8") == ACT_HTML
    saved = json.loads((tmp_path / "A13.json").read_text(encoding="utf-8"))
    assert saved["text_sha256"] == text_sha256(ACT_HTML)
    assert saved["fetched_at"] == "2026-12-17T10:30:00+02:00"
    assert set(saved) >= {"source", "nreg", "fetched_at", "redaction_date", "future_redaction_date",
                          "future_redaction_undetermined", "text_sha256", "last_modified"}

    run(StubSource(ACT_HTML, meta), [A13], raw_dir=tmp_path, redactions_csv=csv_path, now=now)
    run(StubSource(ACT_HTML.replace("Ще один", "Змінений"), meta), [A13],
        raw_dir=tmp_path, redactions_csv=csv_path, now=now)

    rows = read_csv(csv_path)
    assert list(rows[0]) == loader.REDACTIONS_FIELDS
    assert [r["changed"] for r in rows] == ["new", "false", "true"]
    assert rows[0]["future_redaction_undetermined"] == "false"
    assert rows[0]["future_redaction_date"] == ""


def test_run_registry_mismatch_warns_and_keeps_registry(tmp_path, caplog):
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir()
    reg_csv = reg_dir / "acts.csv"
    reg_csv.write_text(
        "id,rada_url,mvp_group,redaction_date\n"
        "A13,https://zakon.rada.gov.ua/laws/show/v1468874-17,sprint1,2025-01-01\n",
        encoding="utf-8",
    )
    before = reg_csv.read_bytes()
    acts = load_registry(reg_dir)
    meta = {"source": "stub", "nreg": "v1468874-17", "redaction_date": "2026-07-30",
            "future_redaction_date": None, "future_redaction_undetermined": False}

    with caplog.at_level(logging.WARNING, logger="loader"):
        run(StubSource(ACT_HTML, meta), acts, raw_dir=tmp_path / "raw",
            redactions_csv=tmp_path / "r.csv")
    assert any("2025-01-01" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
    assert reg_csv.read_bytes() == before


# ---------------------------------------------------------------- LocalFileSource


def local(tmp_path):
    return LocalFileSource(raw_dir=tmp_path, today=lambda: TODAY)


def test_local_with_card(tmp_path):
    (tmp_path / "A13.html").write_text(ACT_HTML, encoding="utf-8")
    (tmp_path / "A13.card.json").write_text(json.dumps(CARD), encoding="utf-8")
    (tmp_path / "A10.html").write_text(ACT_HTML, encoding="utf-8")
    (tmp_path / "A10.card.json").write_text(json.dumps(CARD_FUTURE), encoding="utf-8")

    _, m13 = local(tmp_path).get(A13)
    assert m13["source"] == "local"
    assert m13["redaction_date_from"] == "card"
    assert (m13["redaction_date"], m13["future_redaction_date"], m13["future_redaction_undetermined"]) == (
        "2026-07-30", None, False)
    _, m10 = local(tmp_path).get(A10)
    assert (m10["redaction_date"], m10["future_redaction_date"], m10["future_redaction_undetermined"]) == (
        "2026-07-30", None, True)


def test_local_date_from_html_future_unknown(tmp_path):
    (tmp_path / "A13.html").write_text(ACT_HTML, encoding="utf-8")
    _, meta = local(tmp_path).get(A13)
    assert meta["redaction_date"] == "2026-07-30"
    assert meta["redaction_date_from"] == "html"
    assert meta["future_redaction_date"] is None
    assert meta["future_redaction_undetermined"] is None

    csv_path = tmp_path / "r.csv"
    run(local(tmp_path), [A13], raw_dir=tmp_path, redactions_csv=csv_path)
    assert read_csv(csv_path)[0]["future_redaction_undetermined"] == ""


def test_local_no_date_never_uses_registry(tmp_path, caplog):
    (tmp_path / "A13.html").write_text("<p>1. Текст без дати редакції.</p>", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="loader"):
        _, meta = local(tmp_path).get(A13)
    assert meta["redaction_date"] is None
    assert meta["redaction_date_from"] is None
    assert A13.registry_redaction_date not in json.dumps(meta)
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_local_missing_file(tmp_path):
    with pytest.raises(SkipAct):
        local(tmp_path).get(A13)


def test_same_text_same_hash_from_both_sources(tmp_path):
    od_dir, local_dir = tmp_path / "od", tmp_path / "local"
    src, _, _ = make_source(od_dir, [json_resp(CARD), html_resp(ACT_HTML)])
    run(src, [A13], raw_dir=od_dir, redactions_csv=tmp_path / "r.csv")
    local_dir.mkdir()
    (local_dir / "A13.html").write_text(ACT_HTML, encoding="utf-8")
    run(local(local_dir), [A13], raw_dir=local_dir, redactions_csv=tmp_path / "r.csv")
    rows = read_csv(tmp_path / "r.csv")
    assert rows[0]["redaction_date"] == rows[1]["redaction_date"] == "2026-07-30"
    assert rows[0]["text_sha256"] == rows[1]["text_sha256"]
    assert rows[1]["changed"] == "false"


# ---------------------------------------------------------------- вибір джерела за реєстром


def test_pick_source():
    od, lf = object(), object()
    sources = {"opendata": od, "local": lf}
    assert pick_source(A13, sources) is od
    assert pick_source(A07, sources) is lf
    assert pick_source(A13, sources, override="local") is lf
    assert pick_source(A07, sources, override="opendata") is od
    with pytest.raises(SkipAct):
        pick_source(Act("X", "u", "n", "sprint1", None, "rada"), sources)


def test_run_mixed_sources_from_registry(tmp_path, caplog):
    (tmp_path / "A07.html").write_text(
        ACT_HTML.replace("30.07.2026", "07.04.2026"), encoding="utf-8")
    od, session, _ = make_source(tmp_path, [json_resp(CARD), html_resp(ACT_HTML)])
    sources = {"opendata": od, "local": local(tmp_path)}

    with caplog.at_level(logging.INFO, logger="loader"):
        result = run(sources, [A13, A07], raw_dir=tmp_path, redactions_csv=tmp_path / "r.csv")
    assert result == {"ok": ["A13", "A07"], "skipped": []}
    # до API звертались лише по opendata-акт
    assert all("v1468874-17" in url for url, _ in session.calls)

    m07 = json.loads((tmp_path / "A07.json").read_text(encoding="utf-8"))
    assert m07["source"] == "local"
    assert m07["redaction_date"] == "2026-04-07"
    assert m07["redaction_date_from"] == "html"
    assert m07["future_redaction_undetermined"] is None
    m13 = json.loads((tmp_path / "A13.json").read_text(encoding="utf-8"))
    assert (m13["source"], m13["redaction_date_from"]) == ("opendata", "card")

    msgs = [r.getMessage() for r in caplog.records]
    assert any("A07: source=local" in m and "з HTML" in m for m in msgs)
    assert any("A13: source=opendata" in m and "з картки" in m for m in msgs)

    rows = read_csv(tmp_path / "r.csv")
    assert [(r["act_id"], r["source"]) for r in rows] == [("A13", "opendata"), ("A07", "local")]


def test_run_override_forces_all_local(tmp_path):
    (tmp_path / "A13.html").write_text(ACT_HTML, encoding="utf-8")
    (tmp_path / "A07.html").write_text(ACT_HTML, encoding="utf-8")
    od, session, _ = make_source(tmp_path, [])
    sources = {"opendata": od, "local": local(tmp_path)}
    result = run(sources, [A13, A07], raw_dir=tmp_path, redactions_csv=tmp_path / "r.csv",
                 override="local")
    assert result["ok"] == ["A13", "A07"]
    assert session.calls == []
    assert {r["source"] for r in read_csv(tmp_path / "r.csv")} == {"local"}


def test_run_unknown_registry_source_skipped(tmp_path):
    bad = Act("X1", "https://zakon.rada.gov.ua/laws/show/v1-26", "v1-26", "sprint1", None, "rada")
    result = run({"opendata": None, "local": None}, [bad], raw_dir=tmp_path,
                 redactions_csv=tmp_path / "r.csv")
    assert result == {"ok": [], "skipped": ["X1"]}


# ---------------------------------------------------------------- рядок-заголовок у HTML


def test_parse_html_header_fixture():
    h = parse_html_header(RADA_HEADER_HTML)
    assert h.nreg == "v1887874-25"
    assert h.doc_status == "чинний"
    assert h.redaction_date == "2026-04-07"
    assert h.redaction_basis == "v0519874-26"


def test_parse_html_header_word_split_by_tags():
    html = ("<div>Документ <abbr>v1</abbr><abbr>887874-25</abbr>, <span>не</span><span>чинний</span>, "
            "поточна редакція — <b>Ред</b><i>акція</i> від <b>07.04.</b><b>2026</b>, "
            "підстава - <a>v0989874-22</a>, <a>v1223874-26</a></div>")
    h = parse_html_header(html)
    assert h.nreg == "v1887874-25"
    assert h.doc_status == "нечинний"
    assert h.redaction_date == "2026-04-07"
    assert h.redaction_basis == "v0989874-22,v1223874-26"


def test_parse_html_header_fallback_without_document_line():
    h = parse_html_header(ACT_HTML)
    assert h.redaction_date == "2026-07-30"
    assert h.redaction_basis == "v1223874-26"
    assert h.doc_status is None


def test_parse_html_header_nothing():
    assert parse_html_header("<p>1. Текст.</p>").redaction_date is None


def test_local_rada_page_meta_and_log(tmp_path, caplog):
    (tmp_path / "A07.html").write_text(RADA_HEADER_HTML, encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="loader"):
        run({"opendata": None, "local": local(tmp_path)}, [A07],
            raw_dir=tmp_path, redactions_csv=tmp_path / "r.csv")
    meta = json.loads((tmp_path / "A07.json").read_text(encoding="utf-8"))
    assert meta["source"] == "local"
    assert meta["redaction_date"] == "2026-04-07"
    assert meta["redaction_date_from"] == "html"
    assert meta["doc_status"] == "чинний"
    assert meta["redaction_basis"] == "v0519874-26"
    assert meta["future_redaction_date"] is None
    assert meta["future_redaction_undetermined"] is None
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("A07: source="))
    assert "source=local" in line and "з HTML" in line and "v0519874-26" in line and "чинний" in line
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)  # дата = реєстр


def test_local_html_nreg_mismatch_warns(tmp_path, caplog):
    (tmp_path / "A13.html").write_text(RADA_HEADER_HTML, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="loader"):
        local(tmp_path).get(A13)
    assert any("v1887874-25" in r.getMessage() for r in caplog.records)


def test_opendata_meta_has_basis_from_card(tmp_path):
    src, _, _ = make_source(tmp_path, [json_resp(CARD), html_resp(ACT_HTML)])
    _, meta = src.get(A13)
    assert meta["redaction_basis"] == "v1223874-26"
    assert meta["doc_status"] is None


# ---------------------------------------------------------------- тіло акта


BODY_API_HTML = (FIXTURES / "body_api.html").read_text(encoding="utf-8")
BODY_SITE_HTML = (FIXTURES / "body_site.html").read_text(encoding="utf-8")


def test_extract_act_body_same_in_api_and_site_wrappers():
    api = extract_act_body(BODY_API_HTML)
    site = extract_act_body(BODY_SITE_HTML)
    assert api == site
    assert api.split("\n") == [
        "НАЦІОНАЛЬНА КОМІСІЯ, ЩО ЗДІЙСНЮЄ ДЕРЖАВНЕ РЕГУЛЮВАННЯ У СФЕРАХ ЕНЕРГЕТИКИ ТА КОМУНАЛЬНИХ ПОСЛУГ",
        "ПОСТАНОВА",
        "{Із змінами, внесеними згідно з Постановою Національної комісії, що здійснює "
        "державне регулювання у сферах енергетики та комунальних послуг № 4 від 10.01.2024}",
        "{Пункт доповнено згідно з Постановою № 270 від 24.02.2021, № 1515 від 27.08.2024}",
        "1. Ліцензіат зобов’язаний дотримуватися цих умов.",
        "2. Ця постанова набирає чинності з дня її прийняття.",
        "Голова НКРЕКП",
        "Ім’я ПРІЗВИЩЕ",
    ]


def test_same_body_different_wrapper_same_hash():
    assert text_sha256(BODY_API_HTML) == text_sha256(BODY_SITE_HTML)
    assert normalize_text(BODY_API_HTML) != normalize_text(BODY_SITE_HTML)  # обгортки різні


def test_extract_act_body_excludes_site_chrome():
    body = extract_act_body(BODY_SITE_HTML)
    for chrome in ["Головна", "Пошук", "Документ v9999874-24", "Порівняти", "Виберіть формат",
                   "Facebook", "cookie", "скрипт", "Герб"]:
        assert chrome not in body
    api_body = extract_act_body(BODY_API_HTML)
    for chrome in ["Стан: Чинний", "Ідентифікатор", "Текст документа від", "Офіційний вебпортал", "[ image ]"]:
        assert chrome not in api_body


def test_body_change_changes_hash():
    changed = BODY_SITE_HTML.replace("цих умов", "цих Ліцензійних умов")
    assert text_sha256(changed) != text_sha256(BODY_API_HTML)


def test_extract_act_body_without_container(caplog):
    html = "<html><body><p>1. Текст без контейнера.</p></body></html>"
    assert find_act_container(html) is None
    assert extract_act_body(html) is None
    with caplog.at_level(logging.WARNING, logger="loader"):
        assert text_sha256(html) == hashlib.sha256(normalize_text(html).encode("utf-8")).hexdigest()
    assert any("div#article" in r.getMessage() for r in caplog.records)
