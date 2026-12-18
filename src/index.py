"""Ембедінги та векторний індекс актів НКРЕКП (Chroma через LlamaIndex).

Вхід: data/chunks/{id}.jsonl (з src.chunker). Вихід: persistent Chroma у data/index/.

Ембедиться лише text чанка (з префіксом "passage: "; запит — "query: "),
усі поля чанка зберігаються в метаданих.

Фільтр за роллю (market, activity) виконується в самому запиті до Chroma:
кожен чанк має булеві поля act__<вид> для кожного значення свого activity
і act_all = (activity == "усі"), а запит для ролі (M, X) —
    market ∈ {M, "усі"}  AND  (act_all OR act__X).

Запуск:
    python -m src.index --rebuild
    python -m src.index --act A13
    python -m src.index --search "строк дії ліцензії" [--role трейдер] [-k 5]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import loader
from src.chunker import CHUNKS_DIR, load_registry_rows
from src.loader import DATA_DIR, REGISTRY_DIR

log = logging.getLogger("index")

INDEX_DIR = DATA_DIR / "index"
LOG_FILE = DATA_DIR / "index.log"
COLLECTION = "nkrekp"
EMBED_MODEL = "intfloat/multilingual-e5-small"
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "
EMBED_BATCH = 32

ALL = "усі"  # значення market/activity «для всіх» — домовленість реєстру
ACTIVITY_SEP = "; "
ACT_ALL_KEY = "act_all"
ACT_PREFIX = "act__"

# Поля чанка, які зберігаються як JSON-рядок (Chroma приймає лише скаляри).
JSON_FIELDS = ("amendments",)
# Службові ключі, які додає LlamaIndex у метадані Chroma.
_SERVICE_KEYS = {"_node_content", "_node_type", "document_id", "doc_id", "ref_doc_id"}


# ---------------------------------------------------------------- ролі


_TRANSLIT = dict(
    zip(
        "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя'’",
        "a b v h g d e ie zh z y i i i k l m n o p r s t u f kh ts ch sh shch _ iu ia _ _".split(" "),
    )
)


def slug(value: str) -> str:
    """Транслітерований ASCII-ключ: «передача (ОСП)» -> «peredacha_osp»."""
    s = "".join(_TRANSLIT.get(ch, ch) for ch in value.strip().lower())
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    if not s:
        raise ValueError(f"порожній slug для {value!r}")
    return s


def split_activity(activity: str | None) -> list[str]:
    return [a.strip() for a in (activity or "").split(ACTIVITY_SEP.strip()) if a.strip()]


@dataclass(frozen=True)
class Role:
    market: str
    activity: str

    def __str__(self) -> str:
        return f"{self.market}:{self.activity}"


def list_roles(registry_dir: Path = REGISTRY_DIR) -> list[Role]:
    """Усі ролі (market, activity) з реєстру, крім «усі»."""
    roles: set[Role] = set()
    for row in load_registry_rows(registry_dir).values():
        market = row.get("market", "")
        if not market or market == ALL:
            continue
        for act in split_activity(row.get("activity")):
            if act != ALL:
                roles.add(Role(market, act))
    by_slug: dict[str, str] = {}
    for r in roles:
        prev = by_slug.setdefault(slug(r.activity), r.activity)
        if prev != r.activity:
            raise ValueError(f"колізія ключів видів діяльності: {prev!r} і {r.activity!r}")
    return sorted(roles, key=lambda r: (r.market, r.activity))


def resolve_role(role: str | Role, registry_dir: Path = REGISTRY_DIR) -> Role:
    """«трейдер» або «е/е:трейдер» -> Role з реєстру."""
    if isinstance(role, Role):
        return role
    roles = list_roles(registry_dir)
    market, sep, activity = role.rpartition(":") if ":" in role else ("", "", role)
    activity = activity.strip()
    found = [r for r in roles if r.activity == activity and (not sep or r.market == market.strip())]
    if not found:
        raise ValueError(f"роль {role!r} не знайдена в реєстрі")
    if len(found) > 1:
        raise ValueError(f"роль {role!r} неоднозначна: {', '.join(map(str, found))}; вкажіть ринок")
    return found[0]


def role_where(role: Role) -> dict:
    """Фільтр Chroma для ролі: свій вид + «усі» того ж ринку + market=«усі»."""
    return {
        "$and": [
            {"market": {"$in": [role.market, ALL]}},
            {"$or": [{ACT_ALL_KEY: True}, {ACT_PREFIX + slug(role.activity): True}]},
        ]
    }


# ---------------------------------------------------------------- чанк <-> вузол


def chunk_metadata(chunk: dict) -> dict[str, Any]:
    md: dict[str, Any] = {}
    for key, value in chunk.items():
        if key == "text":
            continue
        if key in JSON_FIELDS:
            md[key] = json.dumps(value if value is not None else [], ensure_ascii=False)
        elif value is None:
            md[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            md[key] = value
        else:
            md[key] = json.dumps(value, ensure_ascii=False)
    acts = split_activity(chunk.get("activity"))
    md[ACT_ALL_KEY] = ALL in acts
    for act in acts:
        if act != ALL:
            md[ACT_PREFIX + slug(act)] = True
    return md


def chunk_to_node(chunk: dict):
    from llama_index.core.schema import TextNode

    md = chunk_metadata(chunk)
    keys = list(md.keys())
    return TextNode(
        id_=chunk["chunk_id"],
        text=chunk["text"],
        metadata=md,
        excluded_embed_metadata_keys=keys,
        excluded_llm_metadata_keys=keys,
    )


def metadata_to_chunk(md: dict, text: str | None = None) -> dict:
    """Відновлює поля чанка з метаданих Chroma: JSON -> list, "" -> None."""
    out: dict[str, Any] = {}
    for key, value in md.items():
        if key in _SERVICE_KEYS or key == ACT_ALL_KEY or key.startswith(ACT_PREFIX):
            continue
        if key in JSON_FIELDS:
            out[key] = json.loads(value) if value else []
        elif value == "":
            out[key] = None
        else:
            out[key] = value
    if text is not None:
        out["text"] = text
    return out


def read_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- Chroma / LlamaIndex


def get_embed_model():
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(
        model_name=EMBED_MODEL,
        device="cpu",
        text_instruction=PASSAGE_PREFIX,
        query_instruction=QUERY_PREFIX,
        normalize=True,
        embed_batch_size=EMBED_BATCH,
    )


def get_client(index_dir: Path = INDEX_DIR):
    import chromadb

    index_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(index_dir))


def get_collection(client):
    return client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )


def _index(collection, embed_model):
    from llama_index.core import VectorStoreIndex
    from llama_index.vector_stores.chroma import ChromaVectorStore

    store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(store, embed_model=embed_model)


def _add_chunks(collection, chunks: list[dict], embed_model) -> int:
    if not chunks:
        return 0
    nodes = [chunk_to_node(c) for c in chunks]
    _index(collection, embed_model).insert_nodes(nodes)
    return len(nodes)


def rebuild(chunks_dir: Path = CHUNKS_DIR, client=None, embed_model=None, act_ids=None) -> int:
    """Індекс з нуля з data/chunks/*.jsonl; act_ids — лише ці акти (None — усі)."""
    client = client or get_client()
    embed_model = embed_model or get_embed_model()
    if COLLECTION in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = get_collection(client)
    total = 0
    for path in sorted(Path(chunks_dir).glob("*.jsonl")):
        if act_ids is not None and path.stem not in act_ids:
            continue
        n = _add_chunks(collection, read_chunks(path), embed_model)
        log.info("%s: %d чанків", path.stem, n)
        total += n
    log.info("індекс перебудовано: %d чанків", total)
    return total


def reindex_act(act_id: str, chunks_dir: Path = CHUNKS_DIR, client=None, embed_model=None) -> int:
    """Видаляє чанки акта з індексу і додає заново з {act_id}.jsonl."""
    client = client or get_client()
    collection = get_collection(client)
    collection.delete(where={"act_id": act_id})
    path = Path(chunks_dir) / f"{act_id}.jsonl"
    if not path.exists():
        log.warning("%s: файла чанків немає (%s) — лише видалено з індексу", act_id, path)
        return 0
    n = _add_chunks(collection, read_chunks(path), embed_model or get_embed_model())
    log.info("%s: переіндексовано %d чанків", act_id, n)
    return n


def cosine_score(similarity: float | None) -> float | None:
    """ChromaVectorStore повертає exp(-distance); для hnsw:space=cosine
    косинусна схожість = 1 - distance = 1 + ln(similarity)."""
    if similarity is None or similarity <= 0:
        return similarity
    return 1.0 + math.log(similarity)


def search(
    query: str,
    role: str | Role | None = None,
    k: int = 5,
    *,
    client=None,
    embed_model=None,
    registry_dir: Path = REGISTRY_DIR,
) -> list[dict]:
    """Топ-k чанків; для ролі фільтр виконується в запиті до Chroma."""
    from llama_index.core.retrievers import VectorIndexRetriever

    client = client or get_client()
    embed_model = embed_model or get_embed_model()
    kwargs = {}
    if role is not None:
        kwargs["where"] = role_where(resolve_role(role, registry_dir))
    retriever = VectorIndexRetriever(
        _index(get_collection(client), embed_model),
        similarity_top_k=k,
        vector_store_kwargs=kwargs,
    )
    results = []
    for hit in retriever.retrieve(query):
        chunk = metadata_to_chunk(hit.node.metadata, hit.node.get_content())
        chunk["score"] = cosine_score(hit.score)
        results.append(chunk)
    return results


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Векторний індекс актів НКРЕКП (Chroma)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--rebuild", action="store_true", help="перебудувати індекс з нуля")
    g.add_argument("--act", help="переіндексувати один акт (напр. A13)")
    g.add_argument("--search", help="пошуковий запит для перевірки")
    p.add_argument("--role", help="роль: «трейдер» або «е/е:трейдер»")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    p.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    p.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)
    p.add_argument("--log-file", type=Path, default=LOG_FILE)
    args = p.parse_args(argv)

    loader._setup_logging(args.log_file)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    client = get_client(args.index_dir)
    if args.rebuild:
        rebuild(args.chunks_dir, client)
    elif args.act:
        reindex_act(args.act, args.chunks_dir, client)
    else:
        hits = search(args.search, args.role, args.k, client=client, registry_dir=args.registry_dir)
        for h in hits:
            print(f"{h['act_id']} | {h['point']} | {h['score']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
