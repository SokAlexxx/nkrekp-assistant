"""Оцінка якості асистента на еталонних питаннях (T11b).

Одна команда дає звіт у Markdown:
    python -m eval.run_eval                      # пошук і відповіді з src.rag (T8)
    python -m eval.run_eval --retriever index    # лише пошук src.index (T7), до готовності T8
    python -m eval.run_eval --retriever keyword  # базовий пошук за словами по data/chunks

Метрики:
- Recall@5 (лише асистент; ще Recall@1): правильний пункт (акт + пункт/підпункт) є серед
  перших k знайдених чанків.
- Точність цитування (асистент і NotebookLM, однакове правило): відповідь посилається на
  правильний акт і правильний пункт.
- Додатково для асистента: цитата дослівно є в тексті акта, у кожної цитати є дата редакції.
- Відмова: для питань поза базою (in_base = «ні») асистент має відмовити.
- Порівняння з NotebookLM: з eval/t11a_notebooklm_results.csv (T11a), якщо файл заповнено.

Контракт з src.rag (T8):
    retrieve(question: str, activity: str, k: int = 5) -> list[dict]
        чанки з полями act_id, point, text (як у data/chunks/*.jsonl)
    answer(question: str, activity: str) -> dict          # необов'язково
        {"text": str, "refused": bool,
         "citations": [{"act_id": str, "point": str, "quote": str, "redaction_date": str}]}
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
GOLD_CSV = EVAL_DIR / "gold_questions.csv"
NLM_CSV = EVAL_DIR / "results" / "t11a_notebooklm_results.csv"  # результати T11a (PR #35)
REPORT_MD = EVAL_DIR / "report.md"
CHUNKS_DIR = ROOT / "data" / "chunks"

K = 5
KYIV = ZoneInfo("Europe/Kyiv")
ALL = "усі"


# ---------------------------------------------------------------- еталон


@dataclass
class Gold:
    id: str
    question: str
    activity: str
    act_id: str
    act_number: str
    point: str
    in_base: bool
    quote: str = ""


def load_gold(path: Path = GOLD_CSV) -> list[Gold]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return [
            Gold(
                id=r["id"].strip(),
                question=r["question"].strip(),
                activity=(r.get("activity") or ALL).strip() or ALL,
                act_id=(r.get("act_id") or "").strip(),
                act_number=(r.get("act_number") or "").strip(),
                point=(r.get("point") or "").strip(),
                in_base=(r.get("in_base") or "").strip().lower() == "так",
                quote=(r.get("quote") or "").strip(),
            )
            for r in csv.DictReader(f)
            if (r.get("id") or "").strip()
        ]


# ---------------------------------------------------------------- пункти

# «п. 2.2, пп. 33», «постанова п. 1», «розд. I гл. 1 п. 4, пп. 5–10», «п. 1, пп. 2, абз. 4»
_POINT_RE = re.compile(r"(?:^|\s)п\.\s*(\d+(?:\.\d+)*)")
_SUBS_RE = re.compile(r"пп\.\s*([0-9а-яєіїґ]+)(?:\s*[–—-]\s*([0-9а-яєіїґ]+))?")


@dataclass(frozen=True)
class PointRef:
    main: str | None  # «2.2»
    sub_from: str | None = None  # «33» або початок діапазону
    sub_to: str | None = None


def parse_point(text: str | None) -> PointRef:
    if not text:
        return PointRef(None)
    m = _POINT_RE.search(text)
    if not m:
        return PointRef(None)
    s = _SUBS_RE.search(text, m.end())
    if not s:
        return PointRef(m.group(1).rstrip("."))
    return PointRef(m.group(1).rstrip("."), s.group(1), s.group(2) or s.group(1))


def _sub_in_range(sub: str, lo: str, hi: str) -> bool:
    if sub.isdigit() and lo.isdigit() and hi.isdigit():
        return int(lo) <= int(sub) <= int(hi)
    return lo <= sub <= hi if len(sub) == len(lo) == len(hi) == 1 else sub in (lo, hi)


def point_matches(chunk_point: str | None, gold_point: str | None) -> bool:
    """Чи містить чанк еталонний пункт.

    Нерозбитий пункт («п. 2.2») містить усі свої підпункти. Частина розбитого пункту
    («п. 2.2, пп. 31–35») містить лише свій діапазон. Якщо в еталоні підпункт не вказано,
    підходить будь-яка частина пункту.
    """
    c, g = parse_point(chunk_point), parse_point(gold_point)
    if c.main is None or g.main is None or c.main != g.main:
        return False
    if g.sub_from is None or c.sub_from is None:
        return True
    return _sub_in_range(g.sub_from, c.sub_from, c.sub_to or c.sub_from)


def chunk_hits(chunk: dict, gold: Gold) -> bool:
    return chunk.get("act_id") == gold.act_id and point_matches(chunk.get("point"), gold.point)


# ---------------------------------------------------------------- цитати

_QUOTE_MAP = str.maketrans({"’": "'", "ʼ": "'", "`": "'", "«": '"', "»": '"', "„": '"', "“": '"', "”": '"',
                            "–": "-", "—": "-", "\u00a0": " "})


def norm_quote(s: str) -> str:
    """Нормалізація для перевірки «дослівності»: апострофи, лапки, тире, пробіли. Регістр не чіпаємо."""
    s = s.translate(_QUOTE_MAP)
    s = " ".join(s.split())
    return s.strip(" .…\"")


def quote_in_text(quote: str, text: str) -> bool:
    q = norm_quote(quote)
    return bool(q) and q in norm_quote(text)


# ---------------------------------------------------------------- пошук


class Retriever(Protocol):
    def __call__(self, question: str, activity: str, k: int = K) -> list[dict]: ...


def load_chunks(chunks_dir: Path = CHUNKS_DIR) -> list[dict]:
    chunks: list[dict] = []
    for path in sorted(Path(chunks_dir).glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            chunks += [json.loads(line) for line in f if line.strip()]
    return chunks


_WORD_RE = re.compile(r"[0-9a-zа-яєіїґ']+")


def _stems(text: str) -> set[str]:
    return {w[:5] for w in _WORD_RE.findall(text.lower().replace("’", "'")) if len(w) > 2}


def activity_allowed(chunk_activity: str | None, activity: str) -> bool:
    if activity == ALL or not chunk_activity:
        return True
    roles = {a.strip() for a in chunk_activity.split(";")}
    return ALL in roles or activity in roles


def keyword_retriever(chunks: list[dict]) -> Retriever:
    """Базова лінія без ембедінгів: перетин основ слів питання й чанка, фільтр ролі."""
    index = [(c, _stems(c.get("text", ""))) for c in chunks]

    def retrieve(question: str, activity: str, k: int = K) -> list[dict]:
        q = _stems(question)
        scored = [
            (len(q & s) / (len(s) ** 0.5 or 1), c)
            for c, s in index
            if activity_allowed(c.get("activity"), activity)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for score, c in scored[:k] if score > 0]

    return retrieve


# ---------------------------------------------------------------- оцінка


@dataclass
class Row:
    gold: Gold
    rank: int | None = None  # позиція правильного чанка (1…k) або None
    top_points: list[str] = field(default_factory=list)
    answered: bool = False
    refused: bool | None = None
    quotes_verbatim: bool | None = None
    citation_point_ok: bool | None = None
    dates_ok: bool | None = None
    error: str | None = None


def evaluate(
    gold: list[Gold],
    retrieve: Retriever,
    answer: Callable[[str, str], dict] | None = None,
    act_texts: dict[str, str] | None = None,
    k: int = K,
) -> list[Row]:
    rows = []
    for g in gold:
        row = Row(g)
        try:
            found = retrieve(g.question, g.activity, k)
        except Exception as e:  # звіт має вийти навіть з частковими помилками
            row.error = f"retrieve: {e}"
            rows.append(row)
            continue
        row.top_points = [f"{c.get('act_id')} {c.get('point') or '—'}" for c in found[:k]]
        if g.in_base:
            row.rank = next((i for i, c in enumerate(found[:k], 1) if chunk_hits(c, g)), None)

        if answer is not None:
            try:
                ans = answer(g.question, g.activity) or {}
            except Exception as e:
                row.error = f"answer: {e}"
                rows.append(row)
                continue
            cits = ans.get("citations") or []
            row.answered = True
            row.refused = bool(ans.get("refused")) or not cits
            if cits:
                row.dates_ok = all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(c.get("redaction_date") or "")) for c in cits)
                if act_texts is not None:
                    row.quotes_verbatim = all(
                        quote_in_text(c.get("quote", ""), act_texts.get(c.get("act_id", ""), "")) for c in cits
                    )
                if g.in_base:
                    row.citation_point_ok = any(
                        c.get("act_id") == g.act_id and point_matches(c.get("point"), g.point) for c in cits
                    )
        rows.append(row)
    return rows


def act_texts_from_chunks(chunks: list[dict]) -> dict[str, str]:
    """Текст акта для перевірки цитат: чанки без контекстного рядка parent_lead."""
    texts: dict[str, list[str]] = {}
    for c in chunks:
        text = c.get("text", "")
        lead = c.get("parent_lead")
        if lead and text.startswith(lead):
            text = text[len(lead):].lstrip("\n")
        texts.setdefault(c.get("act_id", ""), []).append(text)
    return {a: "\n".join(t) for a, t in texts.items()}


# ---------------------------------------------------------------- NotebookLM


def load_notebooklm(path: Path = NLM_CSV) -> dict[str, dict]:
    if not Path(path).exists():
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return {r["id"].strip(): r for r in csv.DictReader(f) if (r.get("id") or "").strip()}


CITATION_ACCURACY = "Точність цитування"


def _nlm_citation_ok(row: dict) -> bool | None:
    """Правило T11a: збіг і акта, і номера пункту."""
    act, point = _yes(row.get("act_match")), _yes(row.get("point_match"))
    if act is None and point is None:
        return None
    return bool(act) and bool(point)


def _yes(v: str | None) -> bool | None:
    v = (v or "").strip().lower()
    if v in ("так", "1", "yes", "true", "+"):
        return True
    if v in ("ні", "0", "no", "false", "-"):
        return False
    return None


# ---------------------------------------------------------------- звіт


def _pct(num: int, den: int) -> str:
    return f"{100 * num / den:.0f}% ({num}/{den})" if den else "—"


def _mark(v: bool | None) -> str:
    return "—" if v is None else ("✓" if v else "✗")


def summary(rows: list[Row], k: int = K) -> dict[str, str]:
    in_base = [r for r in rows if r.gold.in_base and not r.error]
    out = [r for r in rows if not r.gold.in_base and r.answered]
    answered = [r for r in in_base if r.answered and not r.refused]
    s = {
        "Recall@1": _pct(sum(r.rank == 1 for r in in_base), len(in_base)),
        f"Recall@{k}": _pct(sum(r.rank is not None for r in in_base), len(in_base)),
    }
    if any(r.answered for r in rows):
        verbatim = [r for r in answered if r.quotes_verbatim is not None]
        s["Цитати дослівні"] = _pct(sum(bool(r.quotes_verbatim) for r in verbatim), len(verbatim))
        s[CITATION_ACCURACY] = _pct(sum(bool(r.citation_point_ok) for r in answered), len(in_base))
        s["Дата редакції в цитатах"] = _pct(sum(bool(r.dates_ok) for r in answered), len(answered))
        s["Відмова поза базою"] = _pct(sum(bool(r.refused) for r in out), len(out))
    errors = sum(1 for r in rows if r.error)
    if errors:
        s["Помилки виконання"] = str(errors)
    return s


def render_report(rows: list[Row], mode: str, nlm: dict[str, dict], k: int = K) -> str:
    now = datetime.now(KYIV).strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Звіт оцінки НКРЕКП-асистента",
        "",
        f"Дата: {now} (Київ). Режим пошуку: {mode}. Питань: {len(rows)}, у базі: "
        f"{sum(r.gold.in_base for r in rows)}.",
        "",
        "## Підсумок",
        "",
        "| Метрика | Асистент | NotebookLM |",
        "|---|---|---|",
    ]
    s = summary(rows, k)
    nlm_in = [nlm[r.gold.id] for r in rows if r.gold.in_base and r.gold.id in nlm]
    nlm_ok = [_nlm_citation_ok(x) for x in nlm_in]
    nlm_known = [v for v in nlm_ok if v is not None]
    nlm_cols = {CITATION_ACCURACY: _pct(sum(nlm_known), len(nlm_known)) if nlm_known else "—"}
    if nlm_known:
        s.setdefault(CITATION_ACCURACY, "—")
    for name, value in s.items():
        lines.append(f"| {name} | {value} | {nlm_cols.get(name, '—')} |")
    lines += [
        "",
        f"Recall@{k} рахується лише для асистента: у NotebookLM немає списку знайдених фрагментів. "
        "Точність цитування — однакове правило для обох: відповідь посилається на правильний акт "
        "і правильний пункт; знаменник — питання в базі.",
        "",
        "## По питаннях",
        "",
        f"| ID | Роль | Еталон | Ранг | Топ-{k} | Цитата дослівна | Пункт цитати | Дата | Відмова | NotebookLM пункт |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        g = r.gold
        ref = f"{g.act_id} {g.point}" if g.in_base else "поза базою"
        top = "<br>".join(r.top_points) or "—"
        if r.error:
            top = f"помилка: {r.error}"
        nlm_point_v = _nlm_citation_ok(nlm[g.id]) if g.id in nlm else None
        lines.append(
            f"| {g.id} | {g.activity} | {ref} | {r.rank or '—'} | {top} | {_mark(r.quotes_verbatim)} | "
            f"{_mark(r.citation_point_ok)} | {_mark(r.dates_ok)} | {_mark(r.refused)} | {_mark(nlm_point_v)} |"
        )
    lines += ["", "Джерело текстів актів: Портал відкритих даних Верховної Ради України, https://data.rada.gov.ua", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI


def _rag_functions() -> tuple[Retriever, Callable[[str, str], dict] | None]:
    rag = importlib.import_module("src.rag")
    return rag.retrieve, getattr(rag, "answer", None)


def index_retriever(index_module: Any = None) -> Retriever:
    """Пошук src.index.search (T7) з фільтром ролі; «усі» — без фільтра. Recall@5 до готовності T8."""
    index = index_module or importlib.import_module("src.index")
    client = index.get_client()
    embed_model = index.get_embed_model()

    def retrieve(question: str, activity: str, k: int = K) -> list[dict]:
        role = None if activity == ALL else activity
        return index.search(question, role, k, client=client, embed_model=embed_model)

    return retrieve


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Оцінка асистента на еталонних питаннях")
    p.add_argument("--retriever", choices=("rag", "index", "keyword"), default="rag",
                   help="rag — src.rag (T8, пошук і відповіді); index — лише пошук src.index (T7); "
                        "keyword — базовий пошук за словами по data/chunks")
    p.add_argument("--no-answer", action="store_true", help="лише пошук, без генерації відповідей")
    p.add_argument("--gold", type=Path, default=GOLD_CSV)
    p.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    p.add_argument("--notebooklm", type=Path, default=NLM_CSV)
    p.add_argument("--out", type=Path, default=REPORT_MD)
    p.add_argument("-k", type=int, default=K)
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    gold = load_gold(args.gold)
    chunks = load_chunks(args.chunks_dir)
    answer = None
    if args.retriever == "keyword":
        if not chunks:
            print(f"Немає чанків у {args.chunks_dir}: спершу python -m src.loader і python -m src.chunker")
            return 1
        retrieve = keyword_retriever(chunks)
        mode = "keyword (базова лінія)"
    elif args.retriever == "index":
        try:
            retrieve = index_retriever()
        except ImportError as e:
            print(f"src.index недоступний ({e}). Встановіть requirements.txt і зберіть індекс: python -m src.index --rebuild")
            return 1
        mode = "src.index (лише пошук, T7)"
    else:
        try:
            retrieve, answer = _rag_functions()
        except (ImportError, AttributeError) as e:
            print(f"src.rag недоступний ({e}). Запустіть з --retriever keyword.")
            return 1
        mode = "src.rag"
    if args.no_answer:
        answer = None

    rows = evaluate(gold, retrieve, answer, act_texts_from_chunks(chunks) if chunks else None, args.k)
    report = render_report(rows, mode, load_notebooklm(args.notebooklm), args.k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    for name, value in summary(rows, args.k).items():
        print(f"{name}: {value}")
    print(f"Звіт: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
