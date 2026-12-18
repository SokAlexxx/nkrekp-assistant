"""Відповідь асистента: пошук із фільтром ролі -> Claude -> програмна перевірка цитат.

    answer(question, role=None) -> dict

1. Пошук: src.index.search, top-5, фільтр ролі в запиті до Chroma (як у T7):
   акти своєї ролі + акти з activity «усі» + акти з market «усі».
2. Claude (MODEL) отримує лише знайдені фрагменти й повертає JSON
   {"answer", "claims": [{"text", "quote", "chunk_id"}], "missing"}.
3. Кожна quote після нормалізації пробілів має бути підрядком text свого чанка,
   інакше verified = false. Немає підтверджених цитат або знайдених фрагментів ->
   NOT_CONFIRMED + missing.
4. Для кожного процитованого акта: redaction_date і checked_at з data/redactions.csv,
   source_url з якорем пункту, попередження про майбутню редакцію.
5. attribution — обов'язкове посилання на джерело відкритих даних.

Ключ API — лише з файла .env (python-dotenv), не зі змінних середовища процесу.
На хостингу app.py передає ключ із st.secrets параметром api_key.

Запуск для ручної перевірки:
    python -m src.rag "Чи може трейдер продавати електроенергію побутовим споживачам?" --role трейдер
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from src import updates
from src.loader import KYIV, REDACTIONS_CSV, REGISTRY_DIR, ROOT

log = logging.getLogger("rag")

MODEL = "claude-sonnet-5-5"
TOP_K = 5
MAX_TOKENS = 16000
# Серверний фолбек на іншу модель, якщо запит відхилено класифікатором безпеки.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

ENV_FILE = ROOT / ".env"
API_KEY_NAME = "ANTHROPIC_API_KEY"
PROMPT_FILE = ROOT / "prompts" / "system.md"

ALL = "усі"
NOT_CONFIRMED = "За джерелами бази це підтвердити не вдалося"
ATTRIBUTION = "Джерело: Портал відкритих даних Верховної Ради України (data.rada.gov.ua)"
DISCLAIMER = "Не є юридичною консультацією."

DEFAULT_PROMPT = (
    "Ти — асистент з нормативних актів НКРЕКП. Відповідай українською, коротко й по суті."
)

# Правила, які діють завжди, незалежно від вмісту prompts/system.md.
RULES = """
Обов'язкові правила:
1. Відповідай ЛИШЕ за наданими фрагментами актів (блоки <fragment>). Не використовуй власні знання,
   інші акти чи припущення. Не вигадуй норм, строків, сум і номерів пунктів.
2. Кожне твердження відповіді додай у claims з дослівною цитатою quote — точним уривком тексту
   одного фрагмента (без змін слів, без лапок і трьох крапок навколо) — і chunk_id цього фрагмента.
   Цитата — одне-два речення або частина речення, що прямо підтверджує твердження.
3. У claims — лише твердження, які прямо відповідають на питання. Загальні, вступні чи суміжні
   норми (визначення, «діяльність підлягає ліцензуванню», «ліцензіат виконує ці умови» тощо),
   які самі не дають відповіді, у claims не додавай.
4. Якщо фрагменти не містять відповіді на питання, не відповідай з власних знань: claims — порожній
   масив, а в missing коротко опиши, чого саме немає у фрагментах. Якщо відповідь часткова, у claims —
   лише підтверджена частина, у missing — чого бракує. Якщо все підтверджено, missing — порожній рядок.
5. answer — стислий текст відповіді для користувача, лише з тверджень, підтверджених у claims.
""".strip()

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "quote": {"type": "string"},
                    "chunk_id": {"type": "string"},
                },
                "required": ["text", "quote", "chunk_id"],
                "additionalProperties": False,
            },
        },
        "missing": {"type": "string"},
    },
    "required": ["answer", "claims", "missing"],
    "additionalProperties": False,
}


class RagError(Exception):
    """Контрольована помилка асистента (ключ, API, некоректна відповідь моделі)."""


# ---------------------------------------------------------------- ключ і клієнт


def load_api_key(env_file: Path | None = None) -> str:
    """Ключ лише з файла .env; змінні середовища процесу не читаються."""
    from dotenv import dotenv_values

    env_file = Path(env_file or ENV_FILE)
    key = (dotenv_values(env_file).get(API_KEY_NAME) or "").strip() if Path(env_file).exists() else ""
    if not key:
        raise RagError(f"{API_KEY_NAME} не знайдено у {env_file.name}")
    return key


def get_client(api_key: str | None = None):
    import anthropic

    return anthropic.Anthropic(api_key=api_key or load_api_key())


def load_system_prompt(path: Path = PROMPT_FILE) -> str:
    base = path.read_text(encoding="utf-8").strip() if path.exists() else DEFAULT_PROMPT
    return f"{base}\n\n{RULES}"


# ---------------------------------------------------------------- цитати


_OUTER = " \t\r\n\"'«»„“”…"


def norm_ws(s: str) -> str:
    return " ".join((s or "").split())


def quote_verified(quote: str, text: str) -> bool:
    """quote після нормалізації пробілів — підрядок text (зовнішні лапки й «…» відкидаються)."""
    q = norm_ws(quote).strip(_OUTER)
    return bool(q) and q in norm_ws(text)


# ---------------------------------------------------------------- контекст


def role_arg(role: Any) -> Any:
    """None / "" / «усі» -> без фільтра ролі."""
    if role is None or (isinstance(role, str) and role.strip() in ("", ALL)):
        return None
    return role


def format_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        attrs = (
            f'chunk_id="{c.get("chunk_id")}" act="{c.get("title") or c.get("act_id")}" '
            f'point="{c.get("point") or ""}" redaction_date="{c.get("redaction_date") or ""}"'
        )
        parts.append(f"<fragment {attrs}>\n{c.get('text', '')}\n</fragment>")
    return "\n\n".join(parts)


def user_message(question: str, role: Any, chunks: list[dict]) -> str:
    role_line = f"Роль користувача: {role}." if role else "Роль користувача не вказано."
    return (
        f"{role_line}\n\nФрагменти актів:\n\n{format_context(chunks)}\n\n"
        f"Питання: {question}\n\nВідповідай JSON за схемою."
    )


# ---------------------------------------------------------------- модель


def call_model(client, system: str, message: str, model: str = MODEL) -> tuple[str, Any]:
    """Повертає (текст JSON, response). Помилки API -> RagError."""
    import anthropic

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": message}],
            output_config={"format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        raise RagError(f"Claude API: недійсний ключ ({e.message})") from e
    except anthropic.RateLimitError as e:
        raise RagError(f"Claude API: перевищено ліміт запитів ({e.message})") from e
    except anthropic.APIStatusError as e:
        raise RagError(f"Claude API: помилка {e.status_code} ({e.message})") from e
    except anthropic.APIConnectionError as e:
        raise RagError("Claude API: немає з'єднання") from e

    if response.stop_reason == "refusal":
        raise RagError("Claude API: модель відмовилась відповідати на цей запит")
    if response.stop_reason == "max_tokens":
        raise RagError("Claude API: відповідь обрізано за лімітом токенів")
    # Після перемикання на фолбек-модель актуальний лише текст після останнього блоку fallback.
    texts: list[str] = []
    for block in response.content:
        if getattr(block, "type", None) == "fallback":
            texts = []
        elif getattr(block, "type", None) == "text":
            texts.append(block.text)
    return "".join(texts), response


def parse_model_json(raw: str) -> dict:
    """JSON моделі -> {"answer", "claims", "missing"}; некоректний -> RagError."""
    s = (raw or "").strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.DOTALL)
    if m:
        s = m.group(1)
    try:
        data = json.loads(s)
    except json.JSONDecodeError as e:
        raise RagError(f"модель повернула некоректний JSON ({e.msg}, позиція {e.pos})") from e
    if not isinstance(data, dict) or not isinstance(data.get("claims", []), list):
        raise RagError("модель повернула JSON не за схемою")
    claims = []
    for c in data.get("claims") or []:
        if not isinstance(c, dict):
            raise RagError("модель повернула JSON не за схемою (claims)")
        claims.append({k: str(c.get(k) or "") for k in ("text", "quote", "chunk_id")})
    missing = data.get("missing") or ""
    if isinstance(missing, list):
        missing = "; ".join(map(str, missing))
    return {"answer": str(data.get("answer") or ""), "claims": claims, "missing": str(missing)}


# ---------------------------------------------------------------- редакції


def _ddmmyyyy(iso: str) -> str:
    y, m, d = iso[:10].split("-")
    return f"{d}.{m}.{y}"


def future_warning(row: Mapping[str, str] | None, today: date) -> str | None:
    """Попередження про майбутню редакцію; 3000-01-01 ніколи не показується як дата."""
    if not row:
        return None
    future = (row.get("future_redaction_date") or "").strip()
    if future.startswith("3000"):
        future = ""
    if future:
        if date.fromisoformat(future[:10]) > today:
            return f"Очікується нова редакція акта з {_ddmmyyyy(future)}."
        return (
            f"Нова редакція акта мала набрати чинності {_ddmmyyyy(future)}; "
            "текст у базі може бути застарілим."
        )
    if (row.get("future_redaction_undetermined") or "").strip().lower() == "true":
        return "До акта внесено зміни, дату набрання ними чинності не визначено."
    return None


def act_info(
    act_id: str,
    chunk: Mapping[str, Any],
    checks: Mapping[str, Mapping[str, str]],
    today: date,
) -> dict:
    row = checks.get(act_id) or {}
    checked_at = row.get("checked_at") or None
    return {
        "act_id": act_id,
        "title": chunk.get("title"),
        "number": chunk.get("number"),
        "redaction_date": row.get("redaction_date") or chunk.get("redaction_date"),
        "checked_at": checked_at,
        "checked_at_display": (
            datetime.fromisoformat(checked_at).astimezone(KYIV).strftime("%d.%m.%Y %H:%M")
            if checked_at
            else None
        ),
        "future_warning": future_warning(row, today),
        "points": [],
    }


# ---------------------------------------------------------------- відповідь


def _base_result(question: str, role: Any) -> dict:
    return {
        "question": question,
        "role": str(role) if role is not None else None,
        "answer": NOT_CONFIRMED,
        "confirmed": False,
        "claims": [],
        "missing": "",
        "acts": [],
        "chunks": [],
        "attribution": ATTRIBUTION,
        "disclaimer": DISCLAIMER,
        "error": None,
        "model": None,
    }


def _finish(result: dict) -> dict:
    """Поля для eval/run_eval.py: text, refused, citations (лише перевірені)."""
    result["text"] = result["answer"]
    result["refused"] = not result["confirmed"]
    result["citations"] = [
        {
            "act_id": c["act_id"],
            "point": c["point"],
            "quote": c["quote"],
            "redaction_date": c["redaction_date"],
            "source_url": c["source_url"],
        }
        for c in result["claims"]
        if c["verified"]
    ]
    return result


def answer(
    question: str,
    role: Any = None,
    *,
    k: int = TOP_K,
    client=None,
    api_key: str | None = None,
    search_fn: Callable[..., list[dict]] | None = None,
    index_client=None,
    embed_model=None,
    registry_dir: Path = REGISTRY_DIR,
    redactions_csv: Path = REDACTIONS_CSV,
    system_prompt: str | None = None,
    today: date | None = None,
) -> dict:
    """Питання (+ роль) -> відповідь з перевіреними цитатами. Не кидає RagError: помилка в result["error"]."""
    role = role_arg(role)
    result = _base_result(question, role)
    today = today or datetime.now(KYIV).date()

    try:
        if search_fn is None:
            from src import index

            chunks = index.search(
                question, role, k, client=index_client, embed_model=embed_model, registry_dir=registry_dir
            )
        else:
            chunks = search_fn(question, role, k)
    except ValueError as e:  # невідома / неоднозначна роль
        result["error"] = str(e)
        return _finish(result)
    result["chunks"] = chunks
    if not chunks:
        result["missing"] = "У базі не знайдено фрагментів актів для цієї ролі й питання."
        return _finish(result)

    try:
        client = client or get_client(api_key)
        raw, response = call_model(client, system_prompt or load_system_prompt(), user_message(question, role, chunks))
        result["model"] = getattr(response, "model", MODEL)
        parsed = parse_model_json(raw)
    except RagError as e:
        log.warning("%s", e)
        result["error"] = str(e)
        result["missing"] = "Відповідь моделі не отримано або вона некоректна."
        return _finish(result)

    by_id = {c.get("chunk_id"): c for c in chunks}
    checks = updates.last_checks(redactions_csv)
    acts: dict[str, dict] = {}
    for claim in parsed["claims"]:
        chunk = by_id.get(claim["chunk_id"])
        verified = chunk is not None and quote_verified(claim["quote"], chunk.get("text", ""))
        item = {
            **claim,
            "verified": verified,
            "act_id": chunk.get("act_id") if chunk else None,
            "title": chunk.get("title") if chunk else None,
            "point": chunk.get("point") if chunk else None,
            "source_url": chunk.get("source_url") if chunk else None,
            "redaction_date": None,
        }
        if chunk:
            act_id = chunk.get("act_id")
            info = acts.get(act_id) or acts.setdefault(act_id, act_info(act_id, chunk, checks, today))
            item["redaction_date"] = info["redaction_date"]
            point = {"point": chunk.get("point"), "source_url": chunk.get("source_url")}
            if point not in info["points"]:
                info["points"].append(point)
        result["claims"].append(item)

    result["acts"] = list(acts.values())
    result["missing"] = parsed["missing"]
    result["model_answer"] = parsed["answer"]
    if any(c["verified"] for c in result["claims"]):
        result["confirmed"] = True
        result["answer"] = parsed["answer"] or NOT_CONFIRMED
    elif not result["missing"]:
        result["missing"] = (
            "Цитати моделі не знайдено в текстах фрагментів." if result["claims"]
            else "У знайдених фрагментах актів відповіді немає."
        )
    return _finish(result)


def retrieve(question: str, activity: str | None = None, k: int = TOP_K, **kwargs) -> list[dict]:
    """Контракт eval/run_eval.py: activity «усі» -> без фільтра ролі."""
    from src import index

    return index.search(question, role_arg(activity), k, **kwargs)


# ---------------------------------------------------------------- CLI


def format_result(r: dict) -> str:
    lines = [r["answer"], ""]
    if r["error"]:
        lines.append(f"Помилка: {r['error']}")
    for c in r["claims"]:
        mark = "✓" if c["verified"] else "✗"
        lines.append(f"{mark} {c['act_id']} {c['point']}: «{c['quote']}» [{c['chunk_id']}]")
        if c["source_url"]:
            lines.append(f"    {c['source_url']}")
    for a in r["acts"]:
        lines.append(
            f"{a['act_id']}: редакція {a['redaction_date']}, перевірено {a['checked_at_display'] or '—'}"
            + (f" — {a['future_warning']}" if a["future_warning"] else "")
        )
    if r["missing"]:
        lines.append(f"Не знайдено: {r['missing']}")
    lines.append(f"Знайдені фрагменти: {', '.join(c.get('chunk_id', '?') for c in r['chunks']) or '—'}")
    lines += [r["attribution"], r["disclaimer"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Відповідь асистента НКРЕКП з перевіреними цитатами")
    p.add_argument("question")
    p.add_argument("--role", help="роль: «трейдер» або «е/е:трейдер»; без ролі — пошук по всій базі")
    p.add_argument("-k", type=int, default=TOP_K)
    p.add_argument("--json", action="store_true", help="вивести повний результат JSON")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    r = answer(args.question, args.role, k=args.k)
    if args.json:
        print(json.dumps({k: v for k, v in r.items() if k != "chunks"}, ensure_ascii=False, indent=2))
    else:
        print(format_result(r))
    return 1 if r["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
