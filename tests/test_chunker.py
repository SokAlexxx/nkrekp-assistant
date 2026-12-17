import csv
import json
import logging
from pathlib import Path

import pytest

from src import chunker
from src.chunker import (
    MAX_POINT_CHARS,
    Item,
    Para,
    Piece,
    build_chunks,
    chunk_paras,
    clean_form_line,
    load_registry_rows,
    parent_lead,
    read_paras,
    split_point,
)
from src.loader import extract_act_body, find_act_container, iter_act_blocks

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RADA_URL = "https://zakon.rada.gov.ua/laws/show/v7777874-24"


def _html(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _pieces(name: str):
    result = chunk_paras(read_paras(_html(name)), name)
    return result


ROW = {
    "id": "X01",
    "title": "Штучний порядок",
    "number": "7777",
    "date": "2024-03-01",
    "market": "е/е",
    "activity": "постачання; розподіл",
    "mvp_group": "test",
    "rada_url": RADA_URL,
    "source": "opendata",
}
META = {
    "source": "opendata",
    "redaction_date": "2026-07-30",
    "future_redaction_date": None,
    "future_redaction_undetermined": True,
}


# ---------------------------------------------------------------- спільна основа з loader


@pytest.mark.parametrize(
    "name", ["body_api.html", "body_site.html", "act_chapters.html", "act_numbered_chapters.html"]
)
def test_blocks_match_extract_act_body(name):
    html = _html(name)
    texts = [t for _, t in iter_act_blocks(find_act_container(html)) if t]
    assert "\n".join(texts) == extract_act_body(html)
    assert [p.text for p in read_paras(html)] == texts


def test_api_and_site_give_same_chunks():
    api = _pieces("body_api.html")
    site = _pieces("body_site.html")
    assert not api.fallback and not site.fallback
    assert [(p.point, p.text) for p in api.pieces] == [(p.point, p.text) for p in site.pieces]
    assert [p.point for p in api.pieces] == ["постанова п. 1", "постанова п. 2"]


def test_amendments_and_preamble_not_in_text():
    pieces = _pieces("body_api.html").pieces
    for p in pieces:
        assert "{" not in p.text
        assert "НАЦІОНАЛЬНА КОМІСІЯ" not in p.text
        assert "Голова НКРЕКП" not in p.text  # підпис відкинуто


# ---------------------------------------------------------------- розділи, глави, повторювана нумерація


def test_points_with_sections_and_restarting_numbering():
    res = _pieces("act_chapters.html")
    assert not res.fallback
    points = [p.point for p in res.pieces]
    assert points == [
        "постанова п. 1",
        "постанова п. 2",
        "розд. I гл. 1 п. 1",
        "розд. I гл. 1 п. 2",
        "розд. I гл. 2 п. 1",
        "розд. I гл. 2 п. 2, пп. 1–4",
        "розд. I гл. 2 п. 2, пп. 5",
        "розд. II гл. 1 п. 1",
        "додаток 1",
    ]
    by_point = {p.point: p for p in res.pieces}
    assert by_point["розд. I гл. 1 п. 1"].section == "Розділ I. Загальні засади / Глава 1. Загальні положення"
    assert by_point["розд. II гл. 1 п. 1"].section == "Розділ II. Прикінцеві положення / Глава 1. Контроль"
    assert by_point["розд. I гл. 2 п. 1"].text == "1. Звітність подається в електронній формі."
    assert by_point["постанова п. 1"].section == "Постанова"


def test_subpoints_stay_with_point_and_amendment_moved():
    p = next(x for x in _pieces("act_chapters.html").pieces if x.point == "розд. I гл. 1 п. 2")
    assert p.text == "2. Ліцензіат зобов’язаний:\n1) дотримуватися цього Порядку;\n2) подавати звітність щокварталу."
    assert p.amendments == [
        "{Пункт 2 глави 1 розділу I із змінами, внесеними згідно з Постановою НКРЕКП № 5 від 10.01.2025}"
    ]


def test_signature_dropped_before_appendix():
    for p in _pieces("act_chapters.html").pieces:
        assert "Начальник Управління" not in p.text
        assert "ПРІЗВИЩЕ" not in p.text


def test_numbered_chapters_like_licence_conditions():
    res = _pieces("act_numbered_chapters.html")
    assert not res.fallback
    assert [p.point for p in res.pieces] == [
        "постанова п. 1", "постанова п. 2", "п. 1.1", "п. 1.2", "п. 1.3", "п. 2.1", "додаток 1",
    ]
    p12 = res.pieces[3]
    assert p12.section == "1. Загальні положення"
    assert p12.text.endswith("У разі наявності інших ліцензій ліцензіат дотримується також їхніх умов.")
    assert len(p12.amendments) == 1 and p12.amendments[0].startswith("{Абзац другий пункту 1.2")
    assert res.pieces[5].section == "2. Вимоги до провадження ліцензіатом штучної діяльності"
    assert res.pieces[5].text == "2.1. Ліцензіат повинен:\n1) мати персонал;\n2) мати приміщення."
    # «1.1» у таблиці додатка — не пункт
    assert sum(p.point == "п. 1.1" for p in res.pieces) == 1


# ---------------------------------------------------------------- поділ довгого пункту


LEAD_22 = "розд. I гл. 2 п. 2. Ліцензіат при поданні звітності повинен: …"


def _without_lead(p) -> str:
    return p.text[len(p.lead) + 1:] if p.lead else p.text


def test_long_point_split_by_subpoints():
    parts = [p for p in _pieces("act_chapters.html").pieces if p.point.startswith("розд. I гл. 2 п. 2")]
    assert [p.point for p in parts] == ["розд. I гл. 2 п. 2, пп. 1–4", "розд. I гл. 2 п. 2, пп. 5"]
    assert all(len(p.text) <= MAX_POINT_CHARS for p in parts)
    assert parts[0].lead is None
    assert parts[0].text.startswith("2. Ліцензіат при поданні звітності повинен:")
    assert parts[1].lead == LEAD_22
    assert parts[1].text.startswith(LEAD_22 + "\n5) ")
    assert parts[0].anchor != parts[1].anchor
    # примітка лишається в частині з абзацом, після якого стоїть
    assert parts[0].amendments == [] and len(parts[1].amendments) == 1
    whole = "\n".join(_without_lead(p) for p in parts)
    assert whole.count("підпункт") == 5


def test_split_point_oversized_subpoint_falls_back_to_paragraphs():
    long = "а" * 900
    piece = Piece("s", "п. 1", [
        Item("1. Вступ", "n1"),
        Item("1) " + long, "n2", is_sub=True),
        Item(long, "n3"),
        Item("2) коротко", "n4", is_sub=True),
    ])
    parts = split_point(piece)
    assert [p.anchor for p in parts] == ["n1", "n3"]
    # друга частина: продовження підпункту 1 і підпункт 2
    assert [p.point for p in parts] == ["п. 1, пп. 1", "п. 1, пп. 1–2"]
    assert [p.lead for p in parts] == [None, "п. 1. Вступ …"]
    assert all(len(p.text) <= MAX_POINT_CHARS for p in parts)
    assert "\n".join(_without_lead(p) for p in parts) == piece.text


def _long_point(subs: list[str], intro: str = "2.2. Ліцензіат зобов’язаний:") -> Piece:
    items = [Item(intro, "n1")]
    items += [Item(f"{s} " + "д" * 400 + ";", f"n{i + 2}", is_sub=True) for i, s in enumerate(subs)]
    return Piece(None, "п. 2.2", items)


def test_letter_subpoints_and_single_subpoint_label():
    parts = split_point(_long_point(["а)", "б)", "в)", "г)"]))
    assert [p.point for p in parts] == ["п. 2.2, пп. а–в", "п. 2.2, пп. г"]
    assert parts[1].text.startswith("п. 2.2. Ліцензіат зобов’язаний: …\nг) ")


def test_nested_subpoints_not_in_label():
    items = [Item("2.2. Ліцензіат зобов’язаний:", "n1")]
    for k in range(1, 4):
        items.append(Item(f"2.2.{k}. " + "е" * 300 + ":", f"a{k}", is_sub=True))
        items += [Item(f"{j}) " + "є" * 100 + ";", f"a{k}{j}", is_sub=True) for j in (1, 2)]
    parts = split_point(Piece(None, "п. 2.2", items))
    assert len(parts) == 2
    # «1)», «2)» усередині 2.2.3 належать до підпункту 2.2.3, а не стають «пп. 1–2»
    assert [p.point for p in parts] == ["п. 2.2, пп. 2.2.1–2.2.3", "п. 2.2, пп. 2.2.3"]


@pytest.mark.parametrize(
    "intro, expected",
    [
        ("2.2. Ліцензіат зобов’язаний:", "п. 2.2. Ліцензіат зобов’язаний: …"),
        ("2.2. Ліцензіат відповідно до п. 3.2 цих Правил і постанови № 5 від 10.01.2025 подає звіт. Далі інше.",
         "п. 2.2. Ліцензіат відповідно до п. 3.2 цих Правил і постанови № 5 від 10.01.2025 подає звіт. …"),
        ("2.2 Без крапки після номера; Далі інше", "п. 2.2. Без крапки після номера; …"),
        ("2.2. Ліцензіат подає звіт; щокварталу", "п. 2.2. Ліцензіат подає звіт; щокварталу …"),
    ],
)
def test_parent_lead_first_sentence(intro, expected):
    assert parent_lead(Piece(None, "п. 2.2", [Item(intro, "n1")])) == expected


def test_parent_lead_truncated():
    lead = parent_lead(Piece(None, "п. 2.2", [Item("2.2. " + "слово " * 100, "n1")]))
    assert len(lead) <= len("п. 2.2. ") + chunker.MAX_LEAD_CHARS + 2
    assert lead.endswith("слово …")


def test_short_point_not_split():
    piece = Piece(None, "п. 1", [Item("1. Коротко", "n1")])
    assert split_point(piece) == [piece]


# ---------------------------------------------------------------- якорі


def test_anchor_inherited_from_previous_block():
    paras = read_paras(_html("act_chapters.html"))
    p1 = next(p for p in paras if p.text.startswith("1) дотримуватися"))
    p2 = next(p for p in paras if p.text.startswith("2) подавати"))
    assert p2.anchor == p1.anchor  # у блоці «2)» власного якоря немає


def test_source_url_points_to_anchor():
    chunks, _ = build_chunks("X01", _html("act_chapters.html"), META, ROW)
    c = next(c for c in chunks if c["point"] == "розд. I гл. 1 п. 1")
    assert c["anchor"] == "n110"
    assert c["source_url"] == f"{RADA_URL}#n110"


# ---------------------------------------------------------------- додатки


def test_appendix_blocks_start_with_title_and_drop_blanks():
    app = [p for p in _pieces("act_chapters.html").pieces if p.point == "додаток 1"]
    assert app and all(not p.fallback for p in app)
    for p in app:
        assert p.section == "Додаток 1. ЗАЯВА про отримання ліцензії"
        assert p.text.startswith("Додаток 1. ЗАЯВА про отримання ліцензії\n")
        for junk in ("___", "(підпис)", "(П.І.Б.)", "№ з/п", "20__"):
            assert junk not in p.text
    text = app[0].text
    assert "Найменування заявника" in text
    assert "Обсяг діяльності, МВт·год" in text
    assert app[0].amendments == ["{Додаток 1 із змінами, внесеними згідно з Постановою НКРЕКП № 5 від 10.01.2025}"]


def test_appendix_split_into_blocks_each_with_title():
    paras = [Para("Додаток 2 до Порядку", "n1"), Para("ЗАЯВА про щось", "n2")]
    paras += [Para(f"Рядок бланка {i}: " + "б" * 300, f"n{i + 3}") for i in range(8)]
    pre = [Para("ПОСТАНОВА", "n0"), Para("1. Затвердити.", "n0")]
    res = chunk_paras(pre + paras)
    app = [p for p in res.pieces if p.point == "додаток 2"]
    assert len(app) > 1
    assert all(p.text.startswith("Додаток 2. ЗАЯВА про щось\n") for p in app)
    assert all(len(p.text) <= chunker.BLOCK_CHARS for p in app)


@pytest.mark.parametrize(
    "line, expected",
    [
        ("Керівник ____________ (підпис) ____________ (П.І.Б.)", "Керівник"),
        ("« __ » ________ 20__ р.", ""),
        ("(підпис здобувача ліцензії/ліцензіата)", ""),
        ("№ з/п", ""),
        ("1.1", ""),
        ("М.П.", ""),
        ("Обсяг, кВт", "Обсяг, кВт"),
    ],
)
def test_clean_form_line(line, expected):
    assert clean_form_line(line) == expected


# ---------------------------------------------------------------- фолбек


def test_fallback_when_no_points(caplog):
    paras = [Para(f"Абзац {i} без номера. " + "в" * 300, f"n{i}") for i in range(10)]
    paras.insert(3, Para("{Із змінами згідно з Постановою № 1}", "n99"))
    with caplog.at_level(logging.WARNING, logger="chunker"):
        res = chunk_paras(paras, "X")
    assert res.fallback
    assert all(p.fallback for p in res.pieces)
    assert all(len(p.text) <= chunker.BLOCK_CHARS for p in res.pieces)
    assert all("{" not in p.text for p in res.pieces)
    assert sum(len(p.amendments) for p in res.pieces) == 1
    assert any("фолбек" in r.message for r in caplog.records)


def test_fallback_when_low_coverage_keeps_nearest_point():
    paras = [Para("1. Перший пункт.", "n1")] + [
        Para("Таблиця", "n2", in_table=True),
    ]
    # пункт є, але більшість тексту — преамбула поза пунктами
    paras = [Para("Преамбула " + "г" * 2000, "n0")] + paras
    res = chunk_paras(paras, "X")
    assert res.fallback
    assert [p.point for p in res.pieces] == [None, "п. 1"]


# ---------------------------------------------------------------- метадані, JSONL, CLI


def test_chunk_metadata_from_registry_and_meta():
    chunks, _ = build_chunks("X01", _html("act_chapters.html"), META, ROW)
    assert [c["chunk_id"] for c in chunks] == [f"X01:{i}" for i in range(1, len(chunks) + 1)]
    c = chunks[0]
    assert c["act_id"] == "X01"
    assert c["title"] == "Штучний порядок"
    assert c["number"] == "7777" and c["date"] == "2024-03-01"
    assert c["market"] == "е/е" and c["activity"] == "постачання; розподіл"
    assert c["redaction_date"] == "2026-07-30"
    assert c["future_redaction_date"] is None
    assert c["future_redaction_undetermined"] is True
    assert c["source"] == "opendata"
    assert c["fallback"] is False
    assert isinstance(c["amendments"], list)
    assert set(c) == {
        "chunk_id", "act_id", "title", "number", "date", "market", "activity", "section", "point",
        "anchor", "source_url", "redaction_date", "future_redaction_date",
        "future_redaction_undetermined", "source", "fallback", "amendments", "parent_lead", "text",
    }
    split = [c for c in chunks if c["parent_lead"]]
    assert [c["point"] for c in split] == ["розд. I гл. 2 п. 2, пп. 5"]
    assert split[0]["text"].startswith(split[0]["parent_lead"] + "\n5) ")
    assert all(c["parent_lead"] is None for c in chunks if c not in split)
    assert "3000" not in json.dumps(chunks, ensure_ascii=False)


def _write_registry(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with (path / "acts_test.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ROW))
        w.writeheader()
        w.writerow(ROW)


def test_load_registry_rows(tmp_path):
    _write_registry(tmp_path)
    rows = load_registry_rows(tmp_path)
    assert rows["X01"]["activity"] == "постачання; розподіл"


def test_cli_writes_jsonl_and_summary(tmp_path, caplog):
    reg, raw, out = tmp_path / "registry", tmp_path / "raw", tmp_path / "chunks"
    _write_registry(reg)
    raw.mkdir()
    (raw / "X01.html").write_text(_html("act_chapters.html"), encoding="utf-8")
    (raw / "X01.json").write_text(json.dumps(META, ensure_ascii=False), encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="chunker"):
        code = chunker.main([
            "--act", "X01", "--registry-dir", str(reg), "--raw-dir", str(raw),
            "--out-dir", str(out), "--log-file", str(tmp_path / "chunker.log"),
        ])
    assert code == 0
    lines = (out / "X01.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 9
    assert json.loads(lines[0])["point"] == "постанова п. 1"
    log_text = (tmp_path / "chunker.log").read_text(encoding="utf-8")
    assert "X01: 9 чанків, fallback 0%" in log_text


def test_cli_skips_act_without_raw(tmp_path):
    reg = tmp_path / "registry"
    _write_registry(reg)
    code = chunker.main([
        "--act", "X01", "--registry-dir", str(reg), "--raw-dir", str(tmp_path / "raw"),
        "--out-dir", str(tmp_path / "chunks"), "--log-file", str(tmp_path / "chunker.log"),
    ])
    assert code == 1
    assert not (tmp_path / "chunks" / "X01.jsonl").exists()
