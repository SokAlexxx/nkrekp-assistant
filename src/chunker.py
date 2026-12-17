"""Структурний чанкер актів НКРЕКП.

Вхід: data/raw/{id}.html + data/raw/{id}.json (з src.loader) для актів реєстру.
Вихід: data/chunks/{id}.jsonl — по чанку на пункт (разом із підпунктами).

Тіло акта береться тільки через loader.find_act_container + loader.iter_act_blocks
(та сама основа, що й extract_act_body), тож HTML з API і збережена сторінка сайту
дають однакові чанки.

Запуск:
    python -m src.chunker --group sprint1
    python -m src.chunker --all
    python -m src.chunker --act A13
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src import loader
from src.loader import (
    DATA_DIR,
    RAW_DIR,
    REGISTRY_DIR,
    find_act_container,
    iter_act_blocks,
    load_registry,
    select_acts,
)

log = logging.getLogger("chunker")

CHUNKS_DIR = DATA_DIR / "chunks"
LOG_FILE = DATA_DIR / "chunker.log"

MAX_POINT_CHARS = 1500  # довший пункт ділимо за підпунктами
BLOCK_CHARS = 1000  # розмір блоку для додатків і фолбеку
MIN_COVERAGE = 0.5  # менше — фолбек
MAX_HEADING_CHARS = 200
MAX_LEAD_CHARS = 250  # контекстний рядок частини розбитого пункту

POSTANOVA = "Постанова"

# ---------------------------------------------------------------- шаблони рядків

AMEND_RE = re.compile(r"^\{.*\}$", re.DOTALL)
APPROVED_RE = re.compile(r"^ЗАТВЕРДЖЕНО\b")
SIGN_RE = re.compile(r"^(Голова|Начальник|Директор|Член|В\.\s?о\.|Т\.\s?в\.\s?о\.)\b")
SIGN_MAX_CHARS = 80
APPENDIX_RE = re.compile(r"^(?:Додаток|ДОДАТОК)\s+(\d+)\b")
# Заголовок додатка часто стоїть у клітинці таблиці; там вимагаємо «Додаток N до …».
APPENDIX_IN_TABLE_RE = re.compile(r"^(?:Додаток|ДОДАТОК)\s+(\d+)\s+до\b")
RAZD_RE = re.compile(r"^(?:Розділ|РОЗДІЛ)\s+([IVXLC]+|\d+)\b\.?\s*(.*)$")
ROMAN_RE = re.compile(r"^([IVXLC]+)\.\s+(\S.*)$")
GLAVA_RE = re.compile(r"^(?:Глава|ГЛАВА)\s+(\d+)\b\.?\s*(.*)$")
NUM_HEAD_RE = re.compile(r"^(\d+)\.\s+(\S.*)$")
# Номер пункту: «1. », «1.2. », «1.2 » (не дата «27.12.2017»).
NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?(?=\s)")
SUB_RE = re.compile(r"^(?:\d+\)|[а-яєіїґ]\))\s")

# Порожні поля бланків у додатках.
_FORM_BLANK_RES = [
    re.compile(r"_{2,}"),
    re.compile(r"\.{4,}"),
    re.compile(r"…{2,}"),
    re.compile(
        r"\(\s*(?:підпис[^)]*|П\.\s?І\.\s?Б\.?|ПІБ|дата|ініціали,? прізвище|прізвище,? ім[’'`]я,? по батькові"
        r"|найменування[^)]*|посада[^)]*|прізвище[^)]*)\s*\)",
        re.IGNORECASE,
    ),
    re.compile(r"\bМ\.\s?П\.?"),
    re.compile(r"«\s*»\s*(?:20\s*)?(?:р\.)?"),  # «__» ______ 20__ р. після прибирання підкреслень
]
_FORM_EMPTY_LINE_RE = re.compile(r"^(?:№\s*з/п|[\d.\s]*|[-–—\s]*|\(\s*\))$")


# ---------------------------------------------------------------- реєстр і метадані


def load_registry_rows(registry_dir: Path = REGISTRY_DIR) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for path in sorted(Path(registry_dir).glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("id"):
                    rows[row["id"].strip()] = {k: (v or "").strip() for k, v in row.items() if k}
    return rows


# ---------------------------------------------------------------- абзаци


@dataclass
class Para:
    text: str
    anchor: str | None
    in_table: bool = False

    @property
    def is_amendment(self) -> bool:
        return bool(AMEND_RE.match(self.text))


def _anchor_of(block) -> str | None:
    a = block.find("a", attrs={"name": True})
    if a is None:
        a = block.find_previous("a", attrs={"name": True})
    return a["name"] if a is not None else None


def read_paras(html: str) -> list[Para] | None:
    """Абзаци тіла акта з якорями. None — контейнера div#article немає."""
    container = find_act_container(html)
    if container is None:
        return None
    paras = []
    for block, text in iter_act_blocks(container):
        if not text:
            continue
        anchor = _anchor_of(block)
        in_table = block.name in ("td", "th") or block.find_parent(["td", "th"]) is not None
        paras.append(Para(text, anchor, in_table))
    return paras


# ---------------------------------------------------------------- чанки


@dataclass
class Item:
    """Абзац у чанку разом із примітками про зміни, що стоять після нього."""

    text: str
    anchor: str | None
    is_sub: bool = False
    amendments: list[str] = field(default_factory=list)


@dataclass
class Piece:
    section: str | None
    point: str | None
    items: list[Item]
    fallback: bool = False
    head: str | None = None  # перший рядок тексту (назва додатка)
    lead: str | None = None  # контекстний рядок частини розбитого пункту (parent_lead)

    @property
    def text(self) -> str:
        lines = [x for x in (self.head, self.lead) if x]
        return "\n".join(lines + [i.text for i in self.items])

    @property
    def anchor(self) -> str | None:
        return next((i.anchor for i in self.items if i.anchor), None)

    @property
    def amendments(self) -> list[str]:
        return [a for i in self.items for a in i.amendments]


def _joined_len(items: list[Item]) -> int:
    return sum(len(i.text) for i in items) + max(len(items) - 1, 0)


def _pack(items: list[Item], limit: int, head_len: int = 0) -> list[list[Item]]:
    """Жадібно пакує абзаци в групи до limit символів (абзац довший за limit — окремо)."""
    groups: list[list[Item]] = []
    cur: list[Item] = []
    for item in items:
        if cur and head_len + _joined_len(cur + [item]) > limit:
            groups.append(cur)
            cur = []
        cur.append(item)
    if cur:
        groups.append(cur)
    return groups


_SENTENCE_END_RE = re.compile(r":|[.;!?](?=\s+[A-ZА-ЯЄІЇҐ«\"]|\s*$)")


def parent_lead(piece: Piece, max_chars: int = MAX_LEAD_CHARS) -> str:
    """Контекстний рядок: «{point}. {перше речення пункту} …»."""
    first = piece.items[0].text if piece.items else ""
    m = NUMBER_RE.match(first)
    if m:
        first = first[m.end():].lstrip(". ").strip()
    end = _SENTENCE_END_RE.search(first)
    sentence = first[: end.end()] if end else first
    if len(sentence) > max_chars:
        cut = sentence[:max_chars]
        sentence = cut[: cut.rfind(" ")] if " " in cut else cut
        sentence = sentence.rstrip(" ,;:")
    return f"{piece.point}. {sentence} …" if piece.point else f"{sentence} …"


def _sub_marker(text: str) -> tuple[str, str] | None:
    """(вид, номер) маркера підпункту: «20) » → (")", "20"), «2.2.1. » → (".", "2.2.1")."""
    if SUB_RE.match(text):
        return ")", text[: text.index(")")]
    m = NUMBER_RE.match(text)
    if m:
        return ".", m.group(1)
    return None


def _point_with_subs(point: str | None, subs: list[str]) -> str | None:
    if not subs or not point:
        return point
    return f"{point}, пп. {subs[0]}" if len(subs) == 1 else f"{point}, пп. {subs[0]}–{subs[-1]}"


def split_point(piece: Piece, limit: int = MAX_POINT_CHARS) -> list[Piece]:
    """Пункт довший за limit → частини за підпунктами.

    Частини 2+ починаються з контекстного рядка (parent_lead); point кожної частини
    доповнено номерами підпунктів, що в ній є: «п. 2.2, пп. 20–24».
    """
    if len(piece.text) <= limit:
        return [piece]
    lead = parent_lead(piece)
    budget = limit - len(lead) - 1

    # номер підпункту верхнього рівня, до якого належить кожен абзац
    kind: str | None = None
    current: str | None = None
    sub_of: dict[int, str | None] = {}
    for item in piece.items:
        if item.is_sub:
            marker = _sub_marker(item.text)
            if marker and (kind is None or marker[0] == kind):
                kind, current = marker[0], marker[1]
        sub_of[id(item)] = current

    groups: list[list[Item]] = []
    for item in piece.items:
        if not groups or item.is_sub:
            groups.append([])
        groups[-1].append(item)
    parts: list[list[Item]] = []
    cur: list[Item] = []
    for g in groups:
        if _joined_len(g) > budget:  # підпункт сам задовгий — пакуємо його абзаци по одному
            for item in g:
                if cur and _joined_len(cur + [item]) > budget:
                    parts.append(cur)
                    cur = []
                cur.append(item)
            continue
        if cur and _joined_len(cur + g) > budget:
            parts.append(cur)
            cur = []
        cur.extend(g)
    if cur:
        parts.append(cur)

    result = []
    for k, p in enumerate(parts):
        subs: list[str] = []
        for item in p:
            s = sub_of[id(item)]
            if s is not None and s not in subs:
                subs.append(s)
        result.append(Piece(piece.section, _point_with_subs(piece.point, subs), p,
                            lead=lead if k else None))
    return result


# ---------------------------------------------------------------- структурний розбір


@dataclass
class ParseResult:
    pieces: list[Piece]
    recognized_chars: int
    total_chars: int  # без приміток і службового тексту
    point_count: int
    orphan_amendments: int

    @property
    def coverage(self) -> float:
        return self.recognized_chars / self.total_chars if self.total_chars else 0.0


def _split_parts(paras: list[Para], b: _Builder) -> list[tuple[str | None, list[Para]]]:
    """Постанова + затверджені документи (кожен після рядка «ЗАТВЕРДЖЕНО …»)."""
    is_postanova = any(p.text.strip().upper() == "ПОСТАНОВА" for p in paras[:15])
    parts: list[tuple[str | None, list[Para]]] = [(POSTANOVA if is_postanova else None, [])]
    for p in paras:
        if not p.is_amendment and APPROVED_RE.match(p.text):
            b.service += len(p.text)
            parts.append((None, []))
            continue
        parts[-1][1].append(p)
    return parts


def _next_content(paras: list[Para], i: int) -> Para | None:
    for p in paras[i + 1:]:
        if not p.is_amendment:
            return p
    return None


def _is_num_chapter(paras: list[Para], i: int) -> bool:
    """«1. Загальні положення», за яким іде «1.1. …» — заголовок глави, а не пункт."""
    p = paras[i]
    m = NUM_HEAD_RE.match(p.text)
    if not m or p.in_table or len(p.text) > MAX_HEADING_CHARS or p.text.rstrip()[-1] in ".;:,":
        return False
    nxt = _next_content(paras, i)
    return nxt is not None and nxt.text.startswith(f"{m.group(1)}.1") and bool(
        re.match(rf"^{m.group(1)}\.1\.?\s", nxt.text)
    )


class _Builder:
    def __init__(self) -> None:
        self.pieces: list[Piece] = []
        self.current: Piece | None = None
        self.recognized = 0
        self.service = 0  # заголовки, підписи, шапка в таблицях — не входять у знаменник покриття
        self.points = 0
        self.orphans = 0

    def start(self, section: str | None, point: str | None, head: str | None = None) -> None:
        self.current = Piece(section, point, [], head=head)
        self.pieces.append(self.current)

    def stop(self) -> None:
        self.current = None

    def add(self, para: Para, is_sub: bool = False, text: str | None = None) -> None:
        assert self.current is not None
        self.current.items.append(Item(text if text is not None else para.text, para.anchor, is_sub))
        self.recognized += len(para.text)

    def amend(self, para: Para) -> None:
        if self.current is not None and self.current.items:
            self.current.items[-1].amendments.append(para.text)
        else:
            self.orphans += 1


def _heading_title(paras: list[Para], i: int, rest: str) -> tuple[str, int]:
    """Назва заголовка: залишок рядка або наступний короткий абзац. Повертає (назва, скільки абзаців з'їдено)."""
    if rest:
        return rest, 0
    nxt_i = i + 1
    if nxt_i < len(paras):
        nxt = paras[nxt_i]
        if (
            not nxt.is_amendment
            and len(nxt.text) <= MAX_HEADING_CHARS
            and not NUMBER_RE.match(nxt.text)
            and not RAZD_RE.match(nxt.text)
            and not GLAVA_RE.match(nxt.text)
            and not APPENDIX_RE.match(nxt.text)
        ):
            return nxt.text, 1
    return "", 0


def _parse_main(label: str | None, paras: list[Para], b: _Builder) -> None:
    """Основний текст частини (до першого додатка): пункти з підпунктами."""
    num_chapters = {i for i in range(len(paras)) if _is_num_chapter(paras, i)}
    point_depth = 2 if num_chapters else 1

    razd: tuple[str, str] | None = None  # (номер, повна назва)
    glava: tuple[str, str] | None = None
    chapter: str | None = None  # «1. Загальні положення»
    in_sign = False
    skip = 0

    def section() -> str | None:
        if label == POSTANOVA:
            return POSTANOVA
        parts = [x[1] for x in (razd, glava) if x] + ([chapter] if chapter else [])
        return " / ".join(parts) or None

    def point_label(number: str) -> str:
        if label == POSTANOVA:
            return f"постанова п. {number}"
        prefix = []
        if razd:
            prefix.append(f"розд. {razd[0]}")
        if glava:
            prefix.append(f"гл. {glava[0]}")
        return " ".join(prefix + [f"п. {number}"])

    for i, p in enumerate(paras):
        if skip:
            skip -= 1
            continue
        if p.is_amendment:
            b.amend(p)
            continue
        text = p.text
        if not p.in_table:
            m = RAZD_RE.match(text) or (ROMAN_RE.match(text) if len(text) <= MAX_HEADING_CHARS else None)
            if m:
                title, skip = _heading_title(paras, i, m.group(2).strip())
                razd = (m.group(1), f"Розділ {m.group(1)}" + (f". {title}" if title else ""))
                b.service += len(text) + (len(paras[i + 1].text) if skip else 0)
                glava, chapter, in_sign = None, None, False
                b.stop()
                continue
            m = GLAVA_RE.match(text)
            if m:
                title, skip = _heading_title(paras, i, m.group(2).strip())
                glava = (m.group(1), f"Глава {m.group(1)}" + (f". {title}" if title else ""))
                b.service += len(text) + (len(paras[i + 1].text) if skip else 0)
                chapter, in_sign = None, False
                b.stop()
                continue
            if i in num_chapters:
                chapter, in_sign = text, False
                b.service += len(text)
                b.stop()
                continue
            m = NUMBER_RE.match(text)
            if m and m.group(1).count(".") + 1 == point_depth:
                in_sign = False
                b.points += 1
                b.start(section(), point_label(m.group(1)))
                b.add(p)
                continue
        if SIGN_RE.match(text) and len(text) <= SIGN_MAX_CHARS:  # підпис часто в таблиці
            in_sign = True
            b.stop()
        if in_sign or (b.current is None and p.in_table):
            b.service += len(text)  # підпис, шапка постанови в таблиці
            continue
        if b.current is None:
            continue  # преамбула, назва документа — не чанки
        m = NUMBER_RE.match(text)
        is_sub = bool(SUB_RE.match(text) or (m and m.group(1).count(".") + 1 > point_depth))
        b.add(p, is_sub=is_sub)


def clean_form_line(text: str) -> str:
    for rx in _FORM_BLANK_RES:
        text = rx.sub(" ", text)
    text = " ".join(text.split())
    text = re.sub(r"\s+([,;:.)])", r"\1", text)
    return "" if _FORM_EMPTY_LINE_RE.match(text) else text


def _parse_appendix(paras: list[Para], b: _Builder) -> None:
    """Додаток: блоки ~BLOCK_CHARS за абзацами, кожен починається з назви додатка."""
    header = paras[0]
    number = APPENDIX_RE.match(header.text).group(1)
    title_i = next(
        (j for j in range(1, len(paras)) if not paras[j].is_amendment and clean_form_line(paras[j].text)),
        None,
    )
    title = clean_form_line(paras[title_i].text)[:MAX_HEADING_CHARS] if title_i else ""
    head = f"Додаток {number}" + (f". {title}" if title else "")
    b.recognized += len(header.text) + (len(paras[title_i].text) if title_i else 0)

    items: list[Item] = [Item(header.text, header.anchor)]
    for j, p in enumerate(paras[1:], start=1):
        if j == title_i:
            continue
        if p.is_amendment:
            items[-1].amendments.append(p.text)
            continue
        b.recognized += len(p.text)
        cleaned = clean_form_line(p.text)
        if cleaned:
            items.append(Item(cleaned, p.anchor))
    for group in _pack(items, BLOCK_CHARS, head_len=len(head) + 1):
        b.pieces.append(Piece(head, f"додаток {number}", group, head=head))


def _is_appendix_header(p: Para) -> bool:
    if p.is_amendment:
        return False
    return bool((APPENDIX_IN_TABLE_RE if p.in_table else APPENDIX_RE).match(p.text))


def parse_structure(paras: list[Para]) -> ParseResult:
    b = _Builder()
    for label, part in _split_parts(paras, b):
        starts = [i for i, p in enumerate(part) if _is_appendix_header(p)]
        main = part[: starts[0]] if starts else part
        b.stop()
        _parse_main(label, main, b)
        b.stop()
        for k, s in enumerate(starts):
            end = starts[k + 1] if k + 1 < len(starts) else len(part)
            _parse_appendix(part[s:end], b)

    pieces = [x for p in b.pieces if p.items for x in split_point(p)]
    total = sum(len(p.text) for p in paras if not p.is_amendment) - b.service
    return ParseResult(pieces, b.recognized, total, b.points, b.orphans)


def fallback_chunks(paras: list[Para]) -> list[Piece]:
    """Блоки ~BLOCK_CHARS за межами абзаців; point — найближчий номер вище."""
    pieces: list[Piece] = []
    items: list[tuple[Item, str | None, str | None]] = []
    point: str | None = None
    section: str | None = None
    for p in paras:
        if p.is_amendment:
            if items:
                items[-1][0].amendments.append(p.text)
            continue
        if _is_appendix_header(p) or (not p.in_table and (RAZD_RE.match(p.text) or GLAVA_RE.match(p.text))):
            section = p.text[:MAX_HEADING_CHARS]
        m = NUMBER_RE.match(p.text)
        if m and not p.in_table:
            point = f"п. {m.group(1)}"
        items.append((Item(p.text, p.anchor), section, point))

    cur: list[tuple[Item, str | None, str | None]] = []
    for entry in items:
        if cur and _joined_len([e[0] for e in cur + [entry]]) > BLOCK_CHARS:
            pieces.append(Piece(cur[0][1], cur[0][2], [e[0] for e in cur], fallback=True))
            cur = []
        cur.append(entry)
    if cur:
        pieces.append(Piece(cur[0][1], cur[0][2], [e[0] for e in cur], fallback=True))
    return pieces


@dataclass
class ChunkResult:
    pieces: list[Piece]
    fallback: bool
    coverage: float
    amendments: int


def chunk_paras(paras: list[Para], act_id: str = "") -> ChunkResult:
    try:
        res = parse_structure(paras)
    except Exception as e:  # структура не піддається — фолбек і далі
        log.warning("%s: помилка структурного розбору (%s), фолбек", act_id, e)
        res = None
    if res is not None and res.point_count > 0 and res.coverage >= MIN_COVERAGE:
        n_amend = sum(len(p.amendments) for p in res.pieces)
        if res.orphan_amendments:
            log.info("%s: %d приміток без пункту (преамбула) не збережено в чанках", act_id,
                     res.orphan_amendments)
        return ChunkResult(res.pieces, False, res.coverage, n_amend)
    coverage = res.coverage if res else 0.0
    log.warning(
        "%s: розпізнано %d пунктів, покриття %.0f%% — фолбек на блоки ~%d символів",
        act_id, res.point_count if res else 0, coverage * 100, BLOCK_CHARS,
    )
    pieces = fallback_chunks(paras)
    return ChunkResult(pieces, True, coverage, sum(len(p.amendments) for p in pieces))


# ---------------------------------------------------------------- акт → JSONL


def build_chunks(act_id: str, html: str, meta: dict, row: dict) -> tuple[list[dict], ChunkResult]:
    paras = read_paras(html)
    if paras is None:
        raise ValueError(f"{act_id}: контейнер div#{loader.ACT_CONTAINER_ID} не знайдено")
    result = chunk_paras(paras, act_id)
    rada_url = row.get("rada_url", "")
    chunks = []
    for n, piece in enumerate(result.pieces, start=1):
        anchor = piece.anchor
        chunks.append(
            {
                "chunk_id": f"{act_id}:{n}",
                "act_id": act_id,
                "title": row.get("title") or None,
                "number": row.get("number") or None,
                "date": row.get("date") or None,
                "market": row.get("market") or None,
                "activity": row.get("activity") or None,
                "section": piece.section,
                "point": piece.point,
                "anchor": anchor,
                "source_url": f"{rada_url}#{anchor}" if anchor else rada_url,
                "redaction_date": meta.get("redaction_date"),
                "future_redaction_date": meta.get("future_redaction_date"),
                "future_redaction_undetermined": meta.get("future_redaction_undetermined"),
                "source": meta.get("source"),
                "fallback": piece.fallback,
                "amendments": piece.amendments,
                "parent_lead": piece.lead,
                "text": piece.text,
            }
        )
    return chunks, result


def write_jsonl(path: Path, chunks: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def chunk_act(act_id: str, row: dict, raw_dir: Path = RAW_DIR, out_dir: Path = CHUNKS_DIR) -> dict | None:
    html_path = Path(raw_dir) / f"{act_id}.html"
    meta_path = Path(raw_dir) / f"{act_id}.json"
    if not html_path.exists() or not meta_path.exists():
        log.error("%s пропущено: немає %s або %s (спершу python -m src.loader)",
                  act_id, html_path.name, meta_path.name)
        return None
    html = html_path.read_text(encoding="utf-8")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    try:
        chunks, result = build_chunks(act_id, html, meta, row)
    except ValueError as e:
        log.error("%s пропущено: %s", act_id, e)
        return None
    write_jsonl(Path(out_dir) / f"{act_id}.jsonl", chunks)
    n_fb = sum(1 for c in chunks if c["fallback"])
    summary = {
        "act_id": act_id,
        "chunks": len(chunks),
        "fallback_pct": round(100 * n_fb / len(chunks)) if chunks else 0,
        "coverage_pct": round(100 * result.coverage),
        "amendments": result.amendments,
    }
    log.info(
        "%s: %d чанків, fallback %d%%, покриття %d%%, приміток %d",
        act_id, summary["chunks"], summary["fallback_pct"], summary["coverage_pct"], summary["amendments"],
    )
    return summary


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Структурне чанкування актів НКРЕКП")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--group", default="sprint1", help="mvp_group з реєстру (типово sprint1)")
    g.add_argument("--all", action="store_true", help="усі акти реєстру")
    g.add_argument("--act", help="один акт за id з реєстру, напр. A13")
    p.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=CHUNKS_DIR)
    p.add_argument("--log-file", type=Path, default=LOG_FILE)
    args = p.parse_args(argv)

    loader._setup_logging(args.log_file)
    rows = load_registry_rows(args.registry_dir)
    acts = load_registry(args.registry_dir)
    if args.act:
        acts = [a for a in acts if a.id == args.act]
    else:
        acts = select_acts(acts, group=args.group, all_acts=args.all)
    if not acts:
        log.error("У реєстрі немає актів для вибору (%s)", args.act or f"--group {args.group}")
        return 1

    done, skipped = [], []
    for act in acts:
        s = chunk_act(act.id, rows.get(act.id, {}), raw_dir=args.raw_dir, out_dir=args.out_dir)
        (done if s else skipped).append(s or act.id)

    total = sum(s["chunks"] for s in done)
    fb_acts = [s["act_id"] for s in done if s["fallback_pct"]]
    log.info("Готово: актів %d, чанків %d, з фолбеком %s, пропущено %s",
             len(done), total, fb_acts or "—", skipped or "—")
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
