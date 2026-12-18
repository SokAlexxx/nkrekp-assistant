"""Тести src.rag: без мережі і без живих запитів — фейковий клієнт Claude, пошук-заглушка
або Chroma в пам'яті з фейковими ембедінгами (з tests/test_index.py)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import index, rag

TODAY = date(2026, 12, 18)

CHUNKS = [
    {
        "chunk_id": "A13:7",
        "act_id": "A13",
        "title": "Ліцензійні умови з перепродажу",
        "number": "1469",
        "point": "п. 2.2",
        "source_url": "https://zakon.rada.gov.ua/laws/show/v1469874-17#n40",
        "redaction_date": "2026-07-30",
        "text": "2.2. Ліцензіат не має права здійснювати\u00a0постачання   електричної енергії\nспоживачам.",
    },
    {
        "chunk_id": "A06:3",
        "act_id": "A06",
        "title": "Порядок ліцензування",
        "number": "548",
        "point": "п. 4.8",
        "source_url": "https://zakon.rada.gov.ua/laws/show/v0548874-20#n90",
        "redaction_date": "2026-07-30",
        "text": "4.8. Ліцензія видається на необмежений строк.",
    },
    {
        "chunk_id": "A10:1",
        "act_id": "A10",
        "title": "Ліцензійні умови з розподілу",
        "number": "1470",
        "point": "п. 1.1",
        "source_url": "https://zakon.rada.gov.ua/laws/show/x#n1",
        "redaction_date": "2026-07-30",
        "text": "1.1. Загальні вимоги.",
    },
]

REDACTIONS = """act_id,source,redaction_date,future_redaction_date,future_redaction_undetermined,text_sha256,checked_at,changed
A13,opendata,2026-07-30,,false,h,2026-12-17T21:15:22+02:00,new
A13,opendata,2026-07-30,,false,h,2026-12-18T01:31:35+02:00,false
A06,opendata,2026-07-30,2027-03-01,false,h,2026-12-18T01:30:18+02:00,false
A10,opendata,2026-07-30,,true,h,2026-12-18T01:31:03+02:00,false
"""


class FakeMessages:
    def __init__(self, payload, stop_reason="end_turn", extra_blocks=()):
        self.payload = payload
        self.stop_reason = stop_reason
        self.extra_blocks = list(extra_blocks)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text = self.payload if isinstance(self.payload, str) else json.dumps(self.payload, ensure_ascii=False)
        content = [*self.extra_blocks, SimpleNamespace(type="text", text=text)]
        return SimpleNamespace(content=content, stop_reason=self.stop_reason, model=kwargs["model"])


class FakeClient:
    def __init__(self, payload, **kw):
        self.beta = SimpleNamespace(messages=FakeMessages(payload, **kw))

    @property
    def calls(self):
        return self.beta.messages.calls


class FakeSearch:
    def __init__(self, chunks=CHUNKS):
        self.chunks = chunks
        self.calls: list[tuple] = []

    def __call__(self, question, role, k):
        self.calls.append((question, role, k))
        return list(self.chunks)


@pytest.fixture
def redactions_csv(tmp_path: Path) -> Path:
    p = tmp_path / "redactions.csv"
    p.write_text(REDACTIONS, encoding="utf-8")
    return p


def run(payload, redactions_csv, role="трейдер", search=None, **kw):
    client = kw.pop("client", None) or FakeClient(payload)
    search = search or FakeSearch()
    r = rag.answer(
        "Чи може трейдер продавати електроенергію побутовим споживачам?",
        role,
        client=client,
        search_fn=search,
        redactions_csv=redactions_csv,
        system_prompt="тест",
        today=TODAY,
        **kw,
    )
    return r, client, search


GOOD = {
    "answer": "Ні, трейдер не має права постачати електроенергію споживачам (п. 2.2).",
    "claims": [
        {
            "text": "Трейдер не може постачати споживачам",
            # пробіли й перенос рядка відрізняються від тексту чанка
            "quote": "не має права здійснювати постачання електричної енергії споживачам",
            "chunk_id": "A13:7",
        }
    ],
    "missing": "",
}


# ---------------------------------------------------------------- пошук і модель


def test_search_top5_with_role(redactions_csv):
    _, client, search = run(GOOD, redactions_csv)
    assert search.calls == [("Чи може трейдер продавати електроенергію побутовим споживачам?", "трейдер", 5)]
    call = client.calls[0]
    assert call["model"] == rag.MODEL == "claude-sonnet-5-5"
    assert call["output_config"]["format"]["schema"] == rag.RESPONSE_SCHEMA
    msg = call["messages"][0]["content"]
    assert 'chunk_id="A13:7"' in msg and "Роль користувача: трейдер" in msg


@pytest.mark.parametrize("role", [None, "", "усі"])
def test_no_role_means_no_filter(role, redactions_csv):
    _, _, search = run(GOOD, redactions_csv, role=role)
    assert search.calls[0][1] is None


def test_system_prompt_contains_rules(tmp_path):
    p = tmp_path / "system.md"
    p.write_text("Базовий промпт.", encoding="utf-8")
    s = rag.load_system_prompt(p)
    assert s.startswith("Базовий промпт.") and "ЛИШЕ за наданими фрагментами" in s
    assert "chunk_id" in s and "Не вигадуй" in s
    assert "ЛИШЕ за наданими фрагментами" in rag.load_system_prompt(tmp_path / "немає.md")


def test_repo_system_prompt_exists():
    assert rag.PROMPT_FILE.exists()


# ---------------------------------------------------------------- перевірка цитат


def test_verified_quote_with_whitespace_normalization(redactions_csv):
    r, _, _ = run(GOOD, redactions_csv)
    assert r["confirmed"] is True and r["refused"] is False and r["error"] is None
    assert r["answer"] == GOOD["answer"]
    (c,) = r["claims"]
    assert c["verified"] is True
    assert c["act_id"] == "A13" and c["point"] == "п. 2.2"
    assert c["source_url"].endswith("#n40")
    assert c["redaction_date"] == "2026-07-30"
    assert r["citations"] == [
        {
            "act_id": "A13",
            "point": "п. 2.2",
            "quote": GOOD["claims"][0]["quote"],
            "redaction_date": "2026-07-30",
            "source_url": c["source_url"],
        }
    ]


def test_quote_verified_unit():
    assert rag.quote_verified("«строк  дії\nліцензії»", "Строк дії ліцензії — строк дії ліцензії")
    assert not rag.quote_verified("Строк дії", "строк дії")  # регістр не змінюється
    assert not rag.quote_verified("", "будь-що")
    assert not rag.quote_verified("   ", "будь-що")


def test_unverified_quote_and_foreign_chunk(redactions_csv):
    payload = {
        "answer": "Відповідь",
        "claims": [
            {"text": "вигадка", "quote": "трейдер може постачати побутовим споживачам", "chunk_id": "A13:7"},
            {"text": "чужий чанк", "quote": "Ліцензія видається на необмежений строк", "chunk_id": "A99:1"},
            {"text": "чужий текст", "quote": "Ліцензія видається на необмежений строк", "chunk_id": "A13:7"},
        ],
        "missing": "",
    }
    r, _, _ = run(payload, redactions_csv)
    assert [c["verified"] for c in r["claims"]] == [False, False, False]
    assert r["confirmed"] is False and r["refused"] is True
    assert r["answer"] == rag.NOT_CONFIRMED
    assert r["missing"]  # пояснення, чому не підтверджено
    assert r["citations"] == []


def test_partially_verified(redactions_csv):
    payload = dict(GOOD)
    payload["claims"] = GOOD["claims"] + [{"text": "x", "quote": "немає такого", "chunk_id": "A06:3"}]
    r, _, _ = run(payload, redactions_csv)
    assert r["confirmed"] is True
    assert [c["verified"] for c in r["claims"]] == [True, False]
    assert len(r["citations"]) == 1


def test_no_claims_not_confirmed_with_missing(redactions_csv):
    payload = {"answer": "Тарифи на воду не регулюються цими актами.", "claims": [],
               "missing": "У фрагментах немає даних про тарифи на воду в Києві."}
    r, _, _ = run(payload, redactions_csv, role=None)
    assert r["answer"] == rag.NOT_CONFIRMED
    assert r["missing"] == payload["missing"]
    assert r["confirmed"] is False and r["citations"] == [] and r["acts"] == []


def test_no_chunks_skips_model(redactions_csv):
    client = FakeClient(GOOD)
    r, _, _ = run(GOOD, redactions_csv, client=client, search=FakeSearch([]))
    assert client.calls == []
    assert r["answer"] == rag.NOT_CONFIRMED and r["missing"]


# ---------------------------------------------------------------- редакції


def test_acts_redaction_and_checked_at(redactions_csv):
    payload = dict(GOOD)
    payload["claims"] = GOOD["claims"] + [
        {"text": "строк", "quote": "Ліцензія видається на необмежений строк", "chunk_id": "A06:3"},
        {"text": "розподіл", "quote": "Загальні вимоги", "chunk_id": "A10:1"},
    ]
    r, _, _ = run(payload, redactions_csv)
    acts = {a["act_id"]: a for a in r["acts"]}
    assert set(acts) == {"A13", "A06", "A10"}
    a13 = acts["A13"]
    # останній рядок журналу для акта
    assert a13["checked_at"] == "2026-12-18T01:31:35+02:00"
    assert a13["checked_at_display"] == "18.12.2026 01:31"
    assert a13["redaction_date"] == "2026-07-30"
    assert a13["points"] == [{"point": "п. 2.2", "source_url": CHUNKS[0]["source_url"]}]
    assert a13["future_warning"] is None
    assert acts["A06"]["future_warning"] == "Очікується нова редакція акта з 01.03.2027."
    assert "не визначено" in acts["A10"]["future_warning"]


def test_future_warning_never_shows_3000():
    w = rag.future_warning({"future_redaction_date": "3000-01-01", "future_redaction_undetermined": "true"}, TODAY)
    assert "3000" not in w and "не визначено" in w
    assert rag.future_warning({"future_redaction_date": "3000-01-01"}, TODAY) is None
    assert rag.future_warning({}, TODAY) is None
    assert rag.future_warning(None, TODAY) is None
    assert "застарілим" in rag.future_warning({"future_redaction_date": "2026-12-01"}, TODAY)


def test_act_without_journal_row_uses_chunk_date(tmp_path):
    empty = tmp_path / "r.csv"
    r, _, _ = run(GOOD, empty)
    (a,) = r["acts"]
    assert a["redaction_date"] == "2026-07-30" and a["checked_at"] is None


# ---------------------------------------------------------------- атрибуція і помилки


def test_attribution_and_disclaimer(redactions_csv):
    r, _, _ = run(GOOD, redactions_csv)
    assert r["attribution"] == "Джерело: Портал відкритих даних Верховної Ради України (data.rada.gov.ua)"
    assert "юридичною консультацією" in r["disclaimer"]


@pytest.mark.parametrize("raw", ["не json", '{"answer": "x", "claims": [', "[1, 2]", '{"claims": "x"}',
                                 '{"answer": "x", "claims": ["рядок"], "missing": ""}'])
def test_broken_json_is_controlled_error(raw, redactions_csv):
    r, _, _ = run(raw, redactions_csv)
    assert r["error"] and "JSON" in r["error"]
    assert r["answer"] == rag.NOT_CONFIRMED and r["confirmed"] is False
    assert r["attribution"]


def test_json_in_code_fence_is_accepted(redactions_csv):
    r, _, _ = run("```json\n" + json.dumps(GOOD, ensure_ascii=False) + "\n```", redactions_csv)
    assert r["confirmed"] is True


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_bad_stop_reason_is_controlled_error(stop, redactions_csv):
    r, _, _ = run(GOOD, redactions_csv, client=FakeClient(GOOD, stop_reason=stop))
    assert r["error"] and r["confirmed"] is False


def test_text_after_fallback_block_is_used(redactions_csv):
    client = FakeClient(GOOD, extra_blocks=[SimpleNamespace(type="text", text='{"answer": "обірвано'),
                                            SimpleNamespace(type="fallback")])
    r, _, _ = run(GOOD, redactions_csv, client=client)
    assert r["confirmed"] is True and r["error"] is None


def test_api_error_is_controlled(redactions_csv):
    import anthropic
    import httpx2

    class Boom:
        def create(self, **kw):
            req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            raise anthropic.APIStatusError(
                "credit balance is too low", response=httpx2.Response(400, request=req), body=None
            )

    r, _, _ = run(GOOD, redactions_csv, client=SimpleNamespace(beta=SimpleNamespace(messages=Boom())))
    assert r["error"].startswith("Claude API: помилка 400")
    assert r["answer"] == rag.NOT_CONFIRMED


def test_unknown_role_is_controlled(redactions_csv):
    def search(q, role, k):
        raise ValueError(f"роль {role!r} не знайдена в реєстрі")

    r, client, _ = run(GOOD, redactions_csv, role="пілот", search=search)
    assert "не знайдена" in r["error"] and client.calls == []


# ---------------------------------------------------------------- ключ


def test_api_key_only_from_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "з-середовища")
    with pytest.raises(rag.RagError):
        rag.load_api_key(tmp_path / ".env")
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=з-файла\n", encoding="utf-8")
    assert rag.load_api_key(env) == "з-файла"
    env.write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")
    with pytest.raises(rag.RagError):
        rag.load_api_key(env)


def test_missing_key_is_controlled(tmp_path, redactions_csv, monkeypatch):
    monkeypatch.setattr(rag, "ENV_FILE", tmp_path / ".env")
    r = rag.answer("питання", None, search_fn=FakeSearch(), redactions_csv=redactions_csv,
                   system_prompt="тест", today=TODAY)
    assert "ANTHROPIC_API_KEY" in r["error"] and r["confirmed"] is False


def test_no_key_in_code():
    src = Path(rag.__file__).read_text(encoding="utf-8")
    assert "sk-ant" not in src and "os.environ" not in src and "getenv" not in src


# ---------------------------------------------------------------- фільтр ролі на справжньому індексі


def test_role_filter_includes_acts_for_all(registry_dir, built, redactions_csv):
    """Пошук src.index у Chroma (в пам'яті): трейдер бачить свої акти й акти «усі», але не чужі."""
    client, emb = built
    seen: list[dict] = []

    def search(question, role, k):
        hits = index.search(question, role, 100, client=client, embed_model=emb, registry_dir=registry_dir)
        seen.extend(hits)
        return hits[:k]

    run(GOOD, redactions_csv, search=search)
    acts = {h["act_id"] for h in seen}
    assert {"A06", "A07", "A13"} <= acts
    assert not acts & {"A08", "A14", "G03"}


def test_retrieve_contract_for_eval(monkeypatch):
    calls = []
    monkeypatch.setattr(index, "search", lambda q, role, k, **kw: calls.append((q, role, k)) or [])
    rag.retrieve("q", "усі")
    rag.retrieve("q", "трейдер", 3)
    assert calls == [("q", None, 5), ("q", "трейдер", 3)]


# фікстури Chroma в пам'яті й реєстру — з тестів індексу
from test_index import built, client, chunks_dir, registry_dir  # noqa: E402,F401
