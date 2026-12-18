"""Тести Streamlit-чату: чисті функції src.ui і прогін app.py через AppTest
без мережі (індекс, модель ембедінгів і src.rag.answer підмінено)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import index, rag, ui
from src.index import Role

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")

CLAIM_OK = {
    "text": "t",
    "quote": "До заяви про отримання ліцензії здобувачем ліцензії додаються документи",
    "chunk_id": "A13:10",
    "verified": True,
    "act_id": "A13",
    "title": "Ліцензійні умови з перепродажу",
    "point": "п. 1.7",
    "source_url": "https://zakon.rada.gov.ua/laws/show/v1468874-17#n101",
    "redaction_date": "2026-07-30",
}
CLAIM_BAD = {**CLAIM_OK, "quote": "вигадана цитата", "verified": False}

RESULT = {
    "question": "Які документи?",
    "role": None,
    "answer": "Додаються документи за вичерпним переліком (п. 1.7).",
    "confirmed": True,
    "claims": [CLAIM_OK, CLAIM_BAD],
    "missing": "",
    "acts": [
        {
            "act_id": "A13",
            "title": "Ліцензійні умови з перепродажу",
            "redaction_date": "2026-07-30",
            "checked_at": "2026-12-18T01:31:35+02:00",
            "checked_at_display": "18.12.2026 01:31",
            "future_warning": "До акта внесено зміни, дату набрання ними чинності не визначено.",
            "points": [],
        }
    ],
    "chunks": [{"chunk_id": "A13:10", "act_id": "A13", "point": "п. 1.7", "source_url": CLAIM_OK["source_url"],
                "title": "ЛУ", "score": 0.87}],
    "attribution": rag.ATTRIBUTION,
    "disclaimer": rag.DISCLAIMER,
    "error": None,
}

REGISTRY = """id,title,market,activity,rada_url
A06,Порядок,усі,усі,https://zakon.rada.gov.ua/laws/show/a
A13,ЛУ трейдер,е/е,трейдер,https://zakon.rada.gov.ua/laws/show/b
A08,ЛУ постачання,е/е,постачання; агрегація,https://zakon.rada.gov.ua/laws/show/c
G03,ЛУ газ,газ,зберігання газу,https://zakon.rada.gov.ua/laws/show/d
"""


@pytest.fixture
def registry_dir(tmp_path):
    d = tmp_path / "registry"
    d.mkdir()
    (d / "acts.csv").write_text(REGISTRY, encoding="utf-8")
    return d


# ---------------------------------------------------------------- ролі


def test_role_options_from_registry(registry_dir):
    opts = ui.role_options(None, registry_dir)
    assert list(opts)[0] == ui.NO_ROLE and opts[ui.NO_ROLE] is None
    assert opts["е/е: трейдер"] == Role("е/е", "трейдер")
    assert "газ: зберігання газу" in opts
    assert not any("усі" in k for k in opts if k != ui.NO_ROLE)


def test_role_options_only_indexed_markets(registry_dir):
    opts = ui.role_options({"е/е", "усі"}, registry_dir)
    assert set(opts) == {ui.NO_ROLE, "агрегація", "постачання", "трейдер"}
    assert opts["трейдер"] == Role("е/е", "трейдер")


def test_indexed_markets():
    col = SimpleNamespace(get=lambda include: {"metadatas": [{"market": "е/е"}, {"market": "усі"}, {}, None]})
    assert ui.indexed_markets(col) == {"е/е", "усі"}


# ---------------------------------------------------------------- ключ


class Secrets(dict):
    pass


class BrokenSecrets:
    def get(self, key):
        raise FileNotFoundError("немає secrets.toml")


def test_api_key_env_file_first(tmp_path):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=з-файла\n", encoding="utf-8")
    assert ui.get_api_key(Secrets(ANTHROPIC_API_KEY="з-secrets"), env) == "з-файла"


def test_api_key_from_secrets_when_no_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "з-середовища")
    missing = tmp_path / ".env"
    assert ui.get_api_key(Secrets(ANTHROPIC_API_KEY="з-secrets"), missing) == "з-secrets"
    assert ui.get_api_key(Secrets(), missing) is None
    assert ui.get_api_key(BrokenSecrets(), missing) is None
    assert ui.get_api_key(None, missing) is None


# ---------------------------------------------------------------- Markdown


def test_citation_md_verified_and_not():
    ok = ui.citation_md(CLAIM_OK)
    assert ok.startswith("✓ [A13 п. 1.7](https://zakon.rada.gov.ua/laws/show/v1468874-17#n101)")
    assert "редакція від 30.07.2026" in ok and "> До заяви" in ok
    bad = ui.citation_md(CLAIM_BAD)
    assert bad.startswith("✗ ") and "не знайдено" in bad


def test_citation_md_without_chunk():
    md = ui.citation_md({"quote": "x", "chunk_id": "A99:1", "verified": False})
    assert md.startswith("✗ A99:1")


def test_act_caption():
    cap = ui.act_caption(RESULT["acts"][0])
    assert "редакція від 30.07.2026" in cap and "перевірено 18.12.2026 01:31" in cap
    assert "ще не перевірено" in ui.act_caption({"act_id": "A07", "redaction_date": None})


def test_attribution_md():
    assert "Портал відкритих даних Верховної Ради України" in ui.ATTRIBUTION_MD
    assert "https://data.rada.gov.ua" in ui.ATTRIBUTION_MD


# ---------------------------------------------------------------- app.py (AppTest)


@pytest.fixture
def app(monkeypatch, registry_dir):
    calls: list[dict] = []

    def fake_answer(question, role=None, **kw):
        calls.append({"question": question, "role": role, **kw})
        return {**RESULT, "question": question}

    fake_collection = SimpleNamespace(get=lambda include: {"metadatas": [{"market": "е/е"}]})
    monkeypatch.setattr(index, "get_client", lambda *a, **k: "INDEX")
    monkeypatch.setattr(index, "get_embed_model", lambda: "EMB")
    monkeypatch.setattr(index, "get_collection", lambda client: fake_collection)
    monkeypatch.setattr(ui, "ensure_index", lambda client, factory, act_ids=None: None)
    monkeypatch.setattr(ui, "REGISTRY_DIR", registry_dir)
    monkeypatch.setattr(rag, "answer", fake_answer)
    monkeypatch.setattr(rag, "get_client", lambda api_key: f"LLM:{api_key}")
    monkeypatch.setattr(rag, "load_api_key", lambda env_file=None: "test-key")
    st.cache_resource.clear()
    yield calls
    st.cache_resource.clear()


def _all_markdown(at) -> str:
    return "\n".join(m.value for m in at.markdown) + "\n" + "\n".join(c.value for c in at.caption)


def test_app_initial_page(app):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "НКРЕКП-асистент"
    opts = at.sidebar.selectbox[0].options
    assert opts[0] == ui.NO_ROLE and "трейдер" in opts and not any("газ" in o for o in opts)
    text = _all_markdown(at)
    assert "Не є юридичною консультацією" in text
    assert "Портал відкритих даних Верховної Ради України" in text


def test_app_answer_with_citations(app):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.selectbox[0].select("трейдер").run()
    at.chat_input[0].set_value("Які документи подаються?").run()
    assert not at.exception
    (call,) = app
    assert call["role"] == Role("е/е", "трейдер")
    assert call["client"] == "LLM:test-key" and call["index_client"] == "INDEX" and call["embed_model"] == "EMB"
    text = _all_markdown(at)
    assert RESULT["answer"] in text
    assert "✓ [A13 п. 1.7](https://zakon.rada.gov.ua/laws/show/v1468874-17#n101)" in text
    assert "✗ " in text
    assert "перевірено 18.12.2026 01:31" in text
    assert any("не визначено" in w.value for w in at.warning)
    assert "Портал відкритих даних Верховної Ради України" in text and rag.DISCLAIMER in text


def test_app_not_confirmed(app, monkeypatch):
    monkeypatch.setattr(rag, "answer", lambda q, role=None, **kw: {
        **RESULT, "confirmed": False, "answer": rag.NOT_CONFIRMED, "claims": [], "acts": [],
        "missing": "Про тарифи на воду в актах нічого немає."})
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("Які тарифи на воду в Києві?").run()
    assert not at.exception
    assert any(w.value == rag.NOT_CONFIRMED for w in at.warning)
    assert "тарифи на воду" in _all_markdown(at)


def test_app_error_shown(app, monkeypatch):
    monkeypatch.setattr(rag, "answer", lambda q, role=None, **kw: {
        **RESULT, "confirmed": False, "claims": [], "acts": [], "error": "модель повернула некоректний JSON"})
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("питання").run()
    assert not at.exception
    assert any("некоректний JSON" in e.value for e in at.error)


def test_app_without_key(app, monkeypatch):
    monkeypatch.setattr(ui, "get_api_key", lambda secrets: None)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("питання").run()
    assert not at.exception
    assert any("ANTHROPIC_API_KEY" in e.value for e in at.error)
    assert app == []


# ---------------------------------------------------------------- індекс при першому старті (T19)


class CountCollection:
    def __init__(self, n):
        self.n = n

    def count(self):
        return self.n


@pytest.fixture
def index_env(tmp_path, monkeypatch):
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    (chunks / "A01.jsonl").write_text('{"chunk_id": "A01:1"}\n{"chunk_id": "A01:2"}\n', encoding="utf-8")
    (chunks / "A02.jsonl").write_text('{"chunk_id": "A02:1"}\n', encoding="utf-8")
    state = {"count": 0, "rebuilds": 0, "factory_calls": 0}
    monkeypatch.setattr(index, "get_collection", lambda client: CountCollection(state["count"]))

    def rebuild(chunks_dir, client, emb, act_ids=None):
        assert emb == "EMB"
        state["rebuilds"] += 1
        state["act_ids"] = act_ids
        state["count"] = 3 if act_ids is None else 2
        return state["count"]

    monkeypatch.setattr(index, "rebuild", rebuild)

    def factory():
        state["factory_calls"] += 1
        return "EMB"

    def ensure():
        return ui.ensure_index("CLIENT", factory, chunks, tmp_path / "index")

    return state, ensure, chunks, tmp_path / "index"


def test_ensure_index_builds_on_clean_clone(index_env):
    state, ensure, _, index_dir = index_env
    assert ensure() == 3
    assert state["rebuilds"] == 1 and (index_dir / ui.FINGERPRINT_FILE).exists()
    assert ensure() is None  # другий старт: індекс актуальний, модель не потрібна
    assert state["rebuilds"] == 1 and state["factory_calls"] == 1


def test_ensure_index_rebuilds_when_chunks_change(index_env):
    state, ensure, chunks, _ = index_env
    ensure()
    (chunks / "A02.jsonl").write_text('{"chunk_id": "A02:1", "text": "нова редакція"}\n', encoding="utf-8")
    assert ensure() == 3  # кількість та сама, вміст інший
    assert state["rebuilds"] == 2


def test_ensure_index_accepts_manual_index_without_marker(index_env):
    state, ensure, _, index_dir = index_env
    state["count"] = 3  # зібрано вручну: python -m src.index --rebuild
    assert ensure() is None and state["rebuilds"] == 0
    assert (index_dir / ui.FINGERPRINT_FILE).exists()


def test_ensure_index_without_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "get_collection", lambda client: CountCollection(0))
    with pytest.raises(FileNotFoundError):
        ui.ensure_index("C", lambda: "EMB", tmp_path / "немає", tmp_path / "index")


def test_app_builds_index_with_spinner_text():
    src = Path(APP).read_text(encoding="utf-8")
    assert 'show_spinner="Будую індекс…"' in src and "ui.ensure_index(" in src


def test_chunks_are_committed():
    import subprocess

    out = subprocess.run(["git", "check-ignore", "-q", "data/chunks/A06.jsonl"], cwd=ROOT)
    assert out.returncode == 1  # не в .gitignore


def test_requirements_torch_cpu_via_find_links():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "--find-links https://download.pytorch.org/whl/cpu/torch/" in req
    assert not any(line.startswith("--extra-index-url") for line in req.splitlines())
    assert "+cpu" in req


# ---------------------------------------------------------------- акти в індексі застосунку

DEPLOY_REGISTRY = """id,title,market,activity,mvp_group,rada_url
A01,Закон,усі,усі,sprint2,https://zakon.rada.gov.ua/laws/show/x
A06,Порядок,усі,усі,sprint1,https://zakon.rada.gov.ua/laws/show/a
A13,ЛУ трейдер,е/е,трейдер,sprint1,https://zakon.rada.gov.ua/laws/show/b
G01,Закон газ,газ,усі,T14b,https://zakon.rada.gov.ua/laws/show/g
"""


@pytest.fixture
def deploy_registry(tmp_path):
    d = tmp_path / "deploy_registry"
    d.mkdir()
    (d / "acts.csv").write_text(DEPLOY_REGISTRY, encoding="utf-8")
    return d


def test_deploy_act_ids_default_sprint1(deploy_registry, monkeypatch):
    monkeypatch.delenv(ui.INDEX_GROUPS_ENV, raising=False)
    assert ui.deploy_act_ids(registry_dir=deploy_registry) == {"A06", "A13"}


def test_deploy_act_ids_from_env_and_all(deploy_registry, monkeypatch):
    monkeypatch.setenv(ui.INDEX_GROUPS_ENV, "sprint1, sprint2")
    assert ui.deploy_act_ids(registry_dir=deploy_registry) == {"A01", "A06", "A13"}
    assert ui.deploy_act_ids("all", deploy_registry) is None
    assert ui.deploy_act_ids("", deploy_registry) is None


def test_fingerprint_counts_only_selected_acts(index_env):
    _, _, chunks, _ = index_env
    assert ui.chunks_fingerprint(chunks)[1] == 3
    assert ui.chunks_fingerprint(chunks, {"A01"})[1] == 2
    assert ui.chunks_fingerprint(chunks, {"A01"})[0] != ui.chunks_fingerprint(chunks)[0]


def test_ensure_index_passes_act_ids_and_ignores_other_acts(index_env):
    state, _, chunks, index_dir = index_env
    assert ui.ensure_index("CLIENT", lambda: "EMB", chunks, index_dir, act_ids={"A01"}) == 2
    assert state["act_ids"] == {"A01"}
    # зміна чанків акта поза індексом не викликає перебудови
    (chunks / "A02.jsonl").write_text('{"chunk_id": "A02:1", "text": "інше"}\n', encoding="utf-8")
    assert ui.ensure_index("CLIENT", lambda: "EMB", chunks, index_dir, act_ids={"A01"}) is None


def test_app_indexes_deploy_acts():
    src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert "act_ids=ui.deploy_act_ids()" in src
