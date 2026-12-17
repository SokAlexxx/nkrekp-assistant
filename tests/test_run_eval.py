"""Тести скрипта оцінки (без мережі й без src.rag)."""

from pathlib import Path

import pytest

from eval import run_eval as ev

FIX = Path(__file__).parent / "fixtures"

CHUNKS = [
    {"act_id": "A06", "point": "п. 4.5", "activity": "усі", "parent_lead": None,
     "text": "4.5. За видачу ліцензії справляється разова плата в розмірі одного прожиткового мінімуму."},
    {"act_id": "A06", "point": "п. 4.6", "activity": "усі", "parent_lead": None,
     "text": "4.6. Рішення про видачу ліцензії приймається протягом тридцяти календарних днів."},
    {"act_id": "A08", "point": "п. 2.2, пп. 31–35", "activity": "постачання",
     "parent_lead": "п. 2.2. Ліцензіат зобов’язаний:",
     "text": "п. 2.2. Ліцензіат зобов’язаний:\n33) забезпечувати зміну постачальника у строки, визначені правилами;"},
    {"act_id": "A09", "point": "п. 2.2", "activity": "розподіл", "parent_lead": None,
     "text": "2.2. Ліцензіат зобов'язаний забезпечувати зміну постачальника."},
]


@pytest.mark.parametrize(
    "chunk_point, gold_point, ok",
    [
        ("п. 4.5", "п. 4.5", True),
        ("п. 4.5", "п. 4.6", False),
        ("п. 2.2", "п. 2.2, пп. 33", True),  # нерозбитий пункт містить підпункт
        ("п. 2.2, пп. 31–35", "п. 2.2, пп. 33", True),
        ("п. 2.2, пп. 1–4", "п. 2.2, пп. 33", False),
        ("п. 2.2, пп. 33", "п. 2.2, пп. 33", True),
        ("п. 2.2, пп. 1–4", "п. 2.2", True),  # підпункт в еталоні не вказано
        ("постанова п. 1, пп. 2", "п. 1, пп. 2, абз. 4", True),
        ("розд. I гл. 1 п. 4", "п. 4", True),
        ("п. 1.5, пп. а–в", "п. 1.5, пп. б", True),
        ("додаток 1", "п. 1", False),
        (None, "п. 1", False),
    ],
)
def test_point_matches(chunk_point, gold_point, ok):
    assert ev.point_matches(chunk_point, gold_point) is ok


def test_parse_point_range():
    assert ev.parse_point("п. 2.2, пп. 20–24") == ev.PointRef("2.2", "20", "24")
    assert ev.parse_point("п. 4.5") == ev.PointRef("4.5")


def test_load_gold():
    gold = ev.load_gold(FIX / "gold_sample.csv")
    assert [g.id for g in gold] == ["Q01", "Q06", "Q19"]
    assert gold[0].in_base and not gold[2].in_base
    assert gold[1].activity == "постачання"


def test_quote_normalization():
    text = "Ліцензіат зобов’язаний  надавати «інформацію» — щомісяця."
    assert ev.quote_in_text("Ліцензіат зобов'язаний надавати \"інформацію\" - щомісяця", text)
    assert not ev.quote_in_text("Ліцензіат не зобов'язаний", text)
    assert not ev.quote_in_text("", text)


def test_activity_filter():
    assert ev.activity_allowed("постачання; трейдер", "трейдер")
    assert ev.activity_allowed("усі", "розподіл")
    assert not ev.activity_allowed("розподіл", "постачання")
    assert ev.activity_allowed("розподіл", "усі")


def test_keyword_retriever_respects_role():
    retrieve = ev.keyword_retriever(CHUNKS)
    found = retrieve("зміна постачальника", "постачання", 5)
    assert found and all(c["act_id"] != "A09" for c in found)
    assert found[0]["act_id"] == "A08"


def test_recall_with_fake_retriever():
    gold = ev.load_gold(FIX / "gold_sample.csv")
    order = {"Q01": [CHUNKS[1], CHUNKS[0]], "Q06": [CHUNKS[3]], "Q19": []}
    by_question = {g.question: order[g.id] for g in gold}
    rows = ev.evaluate(gold, lambda q, a, k=5: by_question[q])
    ranks = {r.gold.id: r.rank for r in rows}
    assert ranks == {"Q01": 2, "Q06": None, "Q19": None}
    s = ev.summary(rows)
    assert s["Recall@1"] == "0% (0/2)"
    assert s["Recall@5"] == "50% (1/2)"
    assert "Цитати дослівні" not in s  # відповідей не було


def test_citation_metrics():
    gold = ev.load_gold(FIX / "gold_sample.csv")
    answers = {
        "Q01": {"citations": [{"act_id": "A06", "point": "п. 4.5", "redaction_date": "2026-07-30",
                               "quote": "За видачу ліцензії справляється разова плата"}]},
        "Q06": {"citations": [{"act_id": "A08", "point": "п. 2.2, пп. 33", "redaction_date": "3000-01-01x",
                               "quote": "вигадана цитата"}]},
        "Q19": {"refused": True, "citations": []},
    }
    qid = {g.question: g.id for g in gold}
    rows = ev.evaluate(
        gold,
        lambda q, a, k=5: CHUNKS[:1],
        answer=lambda q, a: answers[qid[q]],
        act_texts=ev.act_texts_from_chunks(CHUNKS),
    )
    by = {r.gold.id: r for r in rows}
    assert by["Q01"].quotes_verbatim and by["Q01"].citation_point_ok and by["Q01"].dates_ok
    assert by["Q06"].quotes_verbatim is False and by["Q06"].citation_point_ok and by["Q06"].dates_ok is False
    assert by["Q19"].refused is True
    s = ev.summary(rows)
    assert s["Цитати дослівні"] == "50% (1/2)"
    assert s["Відмова поза базою"] == "100% (1/1)"


def test_act_texts_strip_parent_lead():
    texts = ev.act_texts_from_chunks(CHUNKS)
    assert not texts["A08"].startswith("п. 2.2. Ліцензіат")
    assert "33) забезпечувати" in texts["A08"]


def test_errors_do_not_break_report():
    gold = ev.load_gold(FIX / "gold_sample.csv")

    def broken(q, a, k=5):
        raise RuntimeError("індекс не зібрано")

    rows = ev.evaluate(gold, broken)
    report = ev.render_report(rows, "test", {})
    assert "помилка: retrieve: індекс не зібрано" in report
    assert ev.summary(rows)["Помилки виконання"] == "3"


def test_cli_keyword_and_notebooklm(tmp_path):
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    import json
    (chunks_dir / "A06.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in CHUNKS), encoding="utf-8"
    )
    nlm = tmp_path / "nlm.csv"
    nlm.write_text(
        "id,question,expected_act_number,expected_point_norm,nlm_answer_short,nlm_act_number,nlm_point,"
        "nlm_point_norm,act_match,point_match,score,comment\n"
        "Q01,x,548,4.5,,548,п. 4.5,4.5,так,так,1,\nQ06,x,1469,2.2.33,,1469,п. 2.3,2.3,так,ні,0,\n",
        encoding="utf-8",
    )
    out = tmp_path / "report.md"
    code = ev.main(["--retriever", "keyword", "--gold", str(FIX / "gold_sample.csv"),
                    "--chunks-dir", str(chunks_dir), "--notebooklm", str(nlm), "--out", str(out)])
    assert code == 0
    report = out.read_text(encoding="utf-8")
    assert "| Recall@5 | 100% (2/2) | — |" in report  # Recall@5 лише для асистента
    assert "| Точність цитування | — | 50% (1/2) |" in report  # NotebookLM: акт і пункт разом
    rows = ev.evaluate(ev.load_gold(FIX / "gold_sample.csv"), lambda q, a, k=5: [],
                       answer=lambda q, a: {"citations": [{"act_id": "A06", "point": "п. 4.5",
                                                           "quote": "x", "redaction_date": "2026-07-30"}]})
    full = ev.render_report(rows, "test", ev.load_notebooklm(nlm))
    assert "| Точність цитування | 50% (1/2) | 50% (1/2) |" in full
    assert "data.rada.gov.ua" in report


def test_index_retriever_maps_role():
    calls = []

    class FakeIndex:
        get_client = staticmethod(lambda: "client")
        get_embed_model = staticmethod(lambda: "embed")

        @staticmethod
        def search(q, role, k, client=None, embed_model=None):
            calls.append((q, role, k, client, embed_model))
            return CHUNKS[:1]

    retrieve = ev.index_retriever(FakeIndex)
    assert retrieve("питання", "усі", 5) == CHUNKS[:1]
    retrieve("питання", "трейдер", 5)
    assert calls == [("питання", None, 5, "client", "embed"), ("питання", "трейдер", 5, "client", "embed")]
