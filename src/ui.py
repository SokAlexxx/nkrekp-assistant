"""Допоміжні функції Streamlit-чату (app.py): ролі з реєстру, ключ API, Markdown відповіді.

Тут немає викликів streamlit — лише чисті функції, які тестуються без мережі.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from src import index, rag
from src.index import Role
from src.loader import REGISTRY_DIR

NO_ROLE = "Без ролі — усі акти бази"
SOURCE_URL = "https://data.rada.gov.ua"
ATTRIBUTION_MD = (
    "Джерело: Портал відкритих даних Верховної Ради України "
    f"([data.rada.gov.ua]({SOURCE_URL}))"
)


# ---------------------------------------------------------------- ключ


def get_api_key(secrets: Any = None, env_file: Path | None = None) -> str | None:
    """Локально — з .env; на хостингу — з st.secrets. Змінні середовища не читаються."""
    try:
        return rag.load_api_key(env_file)
    except rag.RagError:
        pass
    if secrets is None:
        return None
    try:
        key = secrets.get(rag.API_KEY_NAME)
    except Exception:  # немає secrets.toml локально
        return None
    if not key:
        return None
    return str(key).strip() or None


# ---------------------------------------------------------------- ролі


def indexed_markets(collection) -> set[str]:
    """Ринки, акти яких є в індексі (щоб не пропонувати ролі без жодного акта)."""
    metas = collection.get(include=["metadatas"]).get("metadatas") or []
    return {m.get("market") for m in metas if m and m.get("market")}


def role_options(
    markets: Iterable[str] | None = None, registry_dir: Path | None = None
) -> dict[str, Role | None]:
    """Підпис у селекторі -> Role (з реєстру). Перший пункт — без ролі."""
    roles = index.list_roles(registry_dir or REGISTRY_DIR)
    if markets is not None:
        allowed = set(markets)
        roles = [r for r in roles if r.market in allowed]
    many_markets = len({r.market for r in roles}) > 1
    options: dict[str, Role | None] = {NO_ROLE: None}
    for r in roles:
        options[f"{r.market}: {r.activity}" if many_markets else r.activity] = r
    return options


# ---------------------------------------------------------------- відповідь


def ddmmyyyy(iso: str | None) -> str:
    if not iso:
        return "—"
    y, m, d = iso[:10].split("-")
    return f"{d}.{m}.{y}"


def _md_escape(s: str) -> str:
    return s.replace("[", "\\[").replace("]", "\\]")


def point_link(claim: Mapping[str, Any]) -> str:
    label = " ".join(x for x in (claim.get("act_id"), claim.get("point")) if x) or claim.get("chunk_id", "")
    url = claim.get("source_url")
    return f"[{_md_escape(label)}]({url})" if url else _md_escape(label)


def citation_md(claim: Mapping[str, Any]) -> str:
    """✓/✗, посилання на пункт, дата редакції, дослівна цитата."""
    mark = "✓" if claim.get("verified") else "✗"
    status = "цитату знайдено в тексті акта" if claim.get("verified") else "цитату не знайдено в тексті акта"
    head = f"{mark} {point_link(claim)}"
    if claim.get("title"):
        head += f" — {claim['title']}"
    if claim.get("redaction_date"):
        head += f" · редакція від {ddmmyyyy(claim['redaction_date'])}"
    quote = " ".join((claim.get("quote") or "").split())
    return f"{head}  \n*{status}*\n\n> {quote}"


def act_caption(act: Mapping[str, Any]) -> str:
    title = act.get("title") or act.get("act_id")
    parts = [f"**{act.get('act_id')}** {title}", f"редакція від {ddmmyyyy(act.get('redaction_date'))}"]
    parts.append(f"перевірено {act['checked_at_display']}" if act.get("checked_at_display") else "редакцію ще не перевірено")
    return " · ".join(parts)


def found_chunks_md(chunks: list[Mapping[str, Any]]) -> str:
    rows = []
    for c in chunks:
        score = c.get("score")
        s = f" · схожість {score:.2f}" if isinstance(score, (int, float)) else ""
        rows.append(f"- {point_link(c)} — {c.get('title') or ''}{s}")
    return "\n".join(rows) or "—"
