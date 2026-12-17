"""Тести індексу: без мережі й без моделі (фейкова ембедінг-функція, Chroma в пам'яті)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import chromadb
import pytest
from llama_index.core.embeddings import BaseEmbedding

from src import index
from src.index import Role

DIM = 64

REGISTRY_FIELDS = ["id", "title", "market", "activity", "rada_url"]
REGISTRY = [
    ("A06", "Порядок ліцензування", "усі", "усі"),
    ("A07", "Ліцензування у воєнний стан", "усі", "усі"),
    ("A08", "ЛУ з постачання", "е/е", "постачання"),
    ("A13", "ЛУ з перепродажу (трейдер)", "е/е", "трейдер"),
    ("A14", "ЛУ з передачі", "е/е", "передача (ОСП)"),
    ("G03", "ЛУ на ринку газу", "газ", "зберігання газу; постачання газу"),
]


class FakeEmbedding(BaseEmbedding):
    """Детермінований bag-of-words: хеш слова -> координата, вектор нормований."""

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vec(text)


def make_chunk(act_id: str, n: int, text: str, **extra) -> dict:
    _, title, market, activity = next(r for r in REGISTRY if r[0] == act_id)
    chunk = {
        "chunk_id": f"{act_id}:{n}",
        "act_id": act_id,
        "title": title,
        "market": market,
        "activity": activity,
        "section": "1. Загальні положення",
        "point": f"п. 1.{n}",
        "anchor": f"n{n}",
        "source_url": f"https://zakon.rada.gov.ua/laws/show/x#n{n}",
        "redaction_date": "2026-07-30",
        "future_redaction_date": None,
        "future_redaction_undetermined": False,
        "source": "opendata",
        "fallback": False,
        "amendments": [],
        "parent_lead": None,
        "text": text,
    }
    chunk.update(extra)
    return chunk


def write_chunks(chunks_dir: Path, chunks: list[dict]) -> None:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    by_act: dict[str, list[dict]] = {}
    for c in chunks:
        by_act.setdefault(c["act_id"], []).append(c)
    for act_id, items in by_act.items():
        with (chunks_dir / f"{act_id}.jsonl").open("w", encoding="utf-8") as f:
            for c in items:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")


TEXT = "ліцензіат повинен мати фінансову спроможність і строк дії ліцензії"

CHUNKS = [
    make_chunk("A06", 1, "Строк дії ліцензії необмежений. " + TEXT),
    make_chunk("A06", 2, "Заява про отримання ліцензії. " + TEXT),
    make_chunk("A07", 1, "У період воєнного стану ліцензіат. " + TEXT),
    make_chunk("A08", 1, "Постачальник повинен мати фінансову спроможність. " + TEXT),
    make_chunk("A08", 2, "Постачальник універсальних послуг. " + TEXT),
    make_chunk("A13", 1, "Трейдер повинен мати фінансову спроможність. " + TEXT),
    make_chunk("A13", 2, "Трейдер подає звітність. " + TEXT),
    make_chunk("A14", 1, "ОСП забезпечує передачу. " + TEXT),
    make_chunk(
        "G03",
        1,
        "Оператор газосховища. " + TEXT,
        amendments=["{Пункт 1.1 із змінами, внесеними згідно з Постановою № 1 від 01.01.2024}"],
        parent_lead="п. 1.1. Загальні вимоги: …",
        future_redaction_undetermined=True,
    ),
]


@pytest.fixture
def registry_dir(tmp_path: Path) -> Path:
    d = tmp_path / "registry"
    d.mkdir()
    with (d / "acts.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(REGISTRY_FIELDS)
        for act_id, title, market, activity in REGISTRY:
            w.writerow([act_id, title, market, activity, f"https://zakon.rada.gov.ua/laws/show/{act_id}"])
    return d


@pytest.fixture
def chunks_dir(tmp_path: Path) -> Path:
    d = tmp_path / "chunks"
    write_chunks(d, CHUNKS)
    return d


@pytest.fixture
def client():
    c = chromadb.EphemeralClient()
    # EphemeralClient спільний у межах процесу — прибираємо колекції після тесту
    yield c
    for col in c.list_collections():
        c.delete_collection(getattr(col, "name", col))


@pytest.fixture
def built(client, chunks_dir):
    emb = FakeEmbedding()
    index.rebuild(chunks_dir, client, emb)
    return client, emb


def all_hits(client, emb, registry_dir, role, query=TEXT):
    return index.search(query, role, k=100, client=client, embed_model=emb, registry_dir=registry_dir)


def ids_in_collection(client) -> set[str]:
    return set(index.get_collection(client).get()["ids"])


# ---------------------------------------------------------------- ролі


def test_list_roles_from_registry(registry_dir):
    roles = index.list_roles(registry_dir)
    assert Role("е/е", "трейдер") in roles
    assert Role("газ", "зберігання газу") in roles
    assert Role("газ", "постачання газу") in roles
    assert all(r.market != "усі" and r.activity != "усі" for r in roles)


def test_resolve_role(registry_dir):
    assert index.resolve_role("трейдер", registry_dir) == Role("е/е", "трейдер")
    assert index.resolve_role("е/е:трейдер", registry_dir) == Role("е/е", "трейдер")
    with pytest.raises(ValueError):
        index.resolve_role("пілот", registry_dir)
    with pytest.raises(ValueError):
        index.resolve_role("газ:трейдер", registry_dir)


def test_resolve_role_ambiguous(tmp_path):
    d = tmp_path / "reg"
    d.mkdir()
    (d / "a.csv").write_text(
        "id,market,activity\nX1,е/е,постачання\nX2,газ,постачання\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="неоднозначна"):
        index.resolve_role("постачання", d)
    assert index.resolve_role("газ:постачання", d) == Role("газ", "постачання")


def test_slug():
    assert index.slug("трейдер") == "treider"
    assert index.slug("передача (ОСП)") == "peredacha_osp"


def test_role_where_trader():
    assert index.role_where(Role("е/е", "трейдер")) == {
        "$and": [
            {"market": {"$in": ["е/е", "усі"]}},
            {"$or": [{"act_all": True}, {"act__treider": True}]},
        ]
    }


# ---------------------------------------------------------------- фільтр у Chroma


def test_trader_filter(built, registry_dir):
    client, emb = built
    acts = {h["act_id"] for h in all_hits(client, emb, registry_dir, "трейдер")}
    assert {"A06", "A07", "A13"} <= acts
    assert "A08" not in acts
    assert acts <= {"A06", "A07", "A13"}


def test_filter_is_in_chroma_query(built, registry_dir):
    """k=3 з фільтром повертає рівно 3 дозволені чанки — фільтр не після top-k."""
    client, emb = built
    hits = index.search(
        "Постачальник повинен мати фінансову спроможність",
        "трейдер",
        k=3,
        client=client,
        embed_model=emb,
        registry_dir=registry_dir,
    )
    assert len(hits) == 3
    assert all(h["act_id"] in {"A06", "A07", "A13"} for h in hits)


def test_multi_activity_role(built, registry_dir):
    client, emb = built
    for role in ("зберігання газу", "постачання газу"):
        acts = {h["act_id"] for h in all_hits(client, emb, registry_dir, role)}
        assert acts == {"A06", "A07", "G03"}


def test_no_role_returns_everything(built, registry_dir):
    client, emb = built
    hits = all_hits(client, emb, registry_dir, None)
    assert {h["chunk_id"] for h in hits} == {c["chunk_id"] for c in CHUNKS}
    assert all(isinstance(h["score"], float) for h in hits)


def test_score_is_cosine(built, registry_dir):
    client, emb = built
    target = CHUNKS[0]
    hits = index.search(target["text"], None, k=len(CHUNKS), client=client, embed_model=emb,
                        registry_dir=registry_dir)
    assert hits[0]["chunk_id"] == target["chunk_id"]
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)
    q = emb._vec(target["text"])
    for h in hits:
        cos = sum(a * b for a, b in zip(q, emb._vec(h["text"])))
        assert h["score"] == pytest.approx(cos, abs=1e-4)


# ---------------------------------------------------------------- метадані


def test_metadata_round_trip(built, registry_dir):
    client, emb = built
    hits = {h["chunk_id"]: h for h in all_hits(client, emb, registry_dir, None)}
    for chunk in CHUNKS:
        got = dict(hits[chunk["chunk_id"]])
        got.pop("score")
        assert got == chunk


def test_embedded_text_is_chunk_text_only():
    node = index.chunk_to_node(CHUNKS[-1])
    from llama_index.core.schema import MetadataMode

    assert node.get_content(MetadataMode.EMBED) == CHUNKS[-1]["text"]
    assert node.id_ == "G03:1"


def test_embed_model_config(monkeypatch):
    import llama_index.embeddings.huggingface as hf

    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(hf, "HuggingFaceEmbedding", fake)
    index.get_embed_model()
    assert seen["model_name"] == "intfloat/multilingual-e5-small"
    assert seen["text_instruction"] == "passage: "
    assert seen["query_instruction"] == "query: "
    assert seen["normalize"] is True
    assert seen["device"] == "cpu"


# ---------------------------------------------------------------- rebuild / --act


def test_rebuild_twice_no_duplicates(built, chunks_dir):
    client, emb = built
    index.rebuild(chunks_dir, client, emb)
    col = index.get_collection(client)
    assert col.count() == len(CHUNKS)


def test_reindex_act_touches_only_that_act(built, chunks_dir):
    client, emb = built
    col = index.get_collection(client)
    before = col.get(include=["embeddings", "metadatas", "documents"])
    others_before = {
        i: (m, d, list(e))
        for i, m, d, e in zip(before["ids"], before["metadatas"], before["documents"], before["embeddings"])
        if not i.startswith("A13:")
    }

    new_a13 = [
        make_chunk("A13", 1, "Нова редакція: трейдер звітує щокварталу.", redaction_date="2026-12-01"),
        make_chunk("A13", 5, "Новий пункт про трейдера."),
        make_chunk("A13", 6, "Ще один новий пункт."),
    ]
    write_chunks(chunks_dir, new_a13)
    assert index.reindex_act("A13", chunks_dir, client, emb) == 3

    after = col.get(include=["embeddings", "metadatas", "documents"])
    ids = set(after["ids"])
    assert {i for i in ids if i.startswith("A13:")} == {"A13:1", "A13:5", "A13:6"}
    assert "A13:2" not in ids
    others_after = {
        i: (m, d, list(e))
        for i, m, d, e in zip(after["ids"], after["metadatas"], after["documents"], after["embeddings"])
        if not i.startswith("A13:")
    }
    assert others_after == others_before
    a13_1 = col.get(ids=["A13:1"])["metadatas"][0]
    assert a13_1["redaction_date"] == "2026-12-01"


def test_reindex_missing_file_only_deletes(built, chunks_dir):
    client, emb = built
    (chunks_dir / "A13.jsonl").unlink()
    assert index.reindex_act("A13", chunks_dir, client, emb) == 0
    ids = ids_in_collection(client)
    assert not any(i.startswith("A13:") for i in ids)
    assert len(ids) == len(CHUNKS) - 2


def test_persistent_client(tmp_path, chunks_dir, registry_dir):
    emb = FakeEmbedding()
    index.rebuild(chunks_dir, index.get_client(tmp_path / "idx"), emb)
    reopened = index.get_client(tmp_path / "idx")
    assert index.get_collection(reopened).count() == len(CHUNKS)
