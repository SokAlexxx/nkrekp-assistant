"""Завантажувач актів НКРЕКП.

Джерела тексту й метаданих реалізують інтерфейс Source:
- OpenDataSource: API відкритих даних ВРУ (data.rada.gov.ua), основне джерело;
- LocalFileSource: HTML, збережені вручну в data/raw/{id}.html, запасне джерело.

Джерело акта задає колонка source у реєстрі (opendata | local);
прапорець --source перевизначає його для всіх актів.

Для кожного акта з реєстру зберігає data/raw/{id}.html, data/raw/{id}.json
і дописує рядок у журнал data/redactions.csv.

Запуск:
    python -m src.loader --group sprint1            # джерело з реєстру
    python -m src.loader --source local --all       # усі акти з локальних файлів
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

log = logging.getLogger("loader")

KYIV = ZoneInfo("Europe/Kyiv")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REGISTRY_DIR = DATA_DIR / "registry"
RAW_DIR = DATA_DIR / "raw"
REDACTIONS_CSV = DATA_DIR / "redactions.csv"
LOG_FILE = DATA_DIR / "loader.log"

OPENDATA_BASE = "https://data.rada.gov.ua"
CARD_URL = OPENDATA_BASE + "/laws/card/{nreg}.json"
TEXT_URL = OPENDATA_BASE + "/laws/show/{nreg}"
USER_AGENT = "OpenData"

SOURCE_NAMES = ("opendata", "local")

UNDETERMINED_API_DATE = 30000101  # «дату набрання чинності не визначено»

BLOCKED_STATUSES = (403, 429)
BLOCKED_PAUSE_S = 60
MAX_RETRIES = 3
REQUEST_TIMEOUT_S = 60

DAY_START_HOUR = 8
DAY_END_HOUR = 20
DAY_PAUSE_RANGE_S = (5.0, 7.0)
NIGHT_PAUSE_S = 1.1

# Сторінка техробіт коротка; справжні акти — десятки кілобайт тексту.
MAINTENANCE_MARKER = "профілактичн"
MAINTENANCE_MAX_TEXT_LEN = 3000

REDACTIONS_FIELDS = [
    "act_id",
    "source",
    "redaction_date",
    "future_redaction_date",
    "future_redaction_undetermined",
    "text_sha256",
    "checked_at",
    "changed",
]

# Рядок-заголовок сторінки акта в базі Ради, напр.:
# «Документ v1887874-25, чинний, поточна редакція — Редакція від 07.04.2026, підстава - v0519874-26».
# Шукається в тексті після get_text(): частини рядка лежать у різних тегах.
_NREG = r"[0-9a-z]+(?:-[0-9a-z]+)*-\d{2}(?!\d)"
_REDACTION = (
    r"редакція\s+від\s+(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4})"
    r"(?:\s*,\s*підстава\s*[-–—]\s*(?P<basis>" + _NREG + r"(?:\s*,\s*" + _NREG + r")*))?"
)
HTML_HEADER_RE = re.compile(
    r"документ\s+(?P<nreg>[\w-]+)\s*,\s*(?P<status>[^,]{1,40}?)\s*,\s*.{0,60}?" + _REDACTION,
    re.IGNORECASE,
)
REDACTION_IN_HTML_RE = re.compile(_REDACTION, re.IGNORECASE)


class SkipAct(Exception):
    """Акт пропускається (немає файлу, блокування після повторів, HTTP-помилка)."""


class MaintenanceError(SkipAct):
    """Замість даних прийшла сторінка «профілактичні роботи» чи інший не-документ."""


# ---------------------------------------------------------------- реєстр


@dataclass(frozen=True)
class Act:
    id: str
    rada_url: str
    nreg: str
    mvp_group: str
    registry_redaction_date: str | None
    source: str = "opendata"


def nreg_from_url(rada_url: str) -> str:
    return rada_url.strip().rstrip("/").split("/")[-1]


def load_registry(registry_dir: Path = REGISTRY_DIR) -> list[Act]:
    acts: list[Act] = []
    for path in sorted(Path(registry_dir).glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if not row.get("id") or not row.get("rada_url"):
                    continue
                acts.append(
                    Act(
                        id=row["id"].strip(),
                        rada_url=row["rada_url"].strip(),
                        nreg=nreg_from_url(row["rada_url"]),
                        mvp_group=(row.get("mvp_group") or "").strip(),
                        registry_redaction_date=(row.get("redaction_date") or "").strip() or None,
                        source=(row.get("source") or "").strip(),
                    )
                )
    return acts


def select_acts(acts: list[Act], group: str | None = None, all_acts: bool = False) -> list[Act]:
    if all_acts:
        return list(acts)
    return [a for a in acts if a.mvp_group == group]


# ---------------------------------------------------------------- картка


class _Undetermined:
    def __repr__(self) -> str:
        return "UNDETERMINED"


UNDETERMINED = _Undetermined()


def api_date(value: Any) -> date | _Undetermined | None:
    """Число YYYYMMDD з API → date; 30000101 → UNDETERMINED; порожнє/битe → None."""
    if value in (None, "", 0):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    if n == UNDETERMINED_API_DATE:
        return UNDETERMINED
    try:
        return date(n // 10000, n // 100 % 100, n % 100)
    except ValueError:
        return None


def _iso(value: Any) -> str | None:
    d = api_date(value)
    return d.isoformat() if isinstance(d, date) else None


@dataclass
class CardInfo:
    redaction_date: str | None
    adopted: str | None
    history: list[str] = field(default_factory=list)
    future_redaction_date: str | None = None
    future_redaction_undetermined: bool = False


def parse_card(card: dict, today: date) -> CardInfo:
    """Дати редакцій з картки API. Поле status свідомо не використовується."""
    raw_dates: list[Any] = []
    raw_dates += [e.get("datred") for e in card.get("eds") or [] if isinstance(e, dict)]
    raw_dates += [h.get("poddat") for h in card.get("hist") or [] if isinstance(h, dict)]
    parsed = [api_date(v) for v in raw_dates]

    known = sorted({d for d in parsed if isinstance(d, date)})
    future = [d for d in known if d > today]
    return CardInfo(
        redaction_date=_iso(card.get("datred")),
        adopted=_iso(card.get("orgdat")),
        history=[d.isoformat() for d in known],
        future_redaction_date=future[0].isoformat() if future else None,
        future_redaction_undetermined=any(d is UNDETERMINED for d in parsed),
    )


# ---------------------------------------------------------------- текст


def normalize_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = unicodedata.normalize("NFC", soup.get_text("\n"))
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


# Тіло акта: контейнер div#article є і в HTML з API (/laws/show/{nreg}),
# і на сторінці zakon.rada.gov.ua, збереженій браузером. Усе поза ним
# (меню, кнопки, заголовок сайту, рядок «Документ …, чинний …») — обгортка.
ACT_CONTAINER_ID = "article"
_BLOCK_TAGS = ["p", "td", "th", "li", "h1", "h2", "h3", "h4", "h5", "h6"]
_NON_TEXT_TAGS = ["script", "style", "noscript", "link", "img", "input", "button", "svg"]
# У HTML з API зображення (герб) замінено текстом «[ image ]», на сайті це <img>.
_IMAGE_PLACEHOLDER_RE = re.compile(r"\[\s*image\s*\]", re.IGNORECASE)
# У HTML з API між інлайн-тегами стоять переноси рядків («</a>\n}»), на сайті — ні («</a>}»).
# Тому пробіл перед закривальною пунктуацією і після відкривальної дужки прибираємо.
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,;:.)}\]])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([({\[])\s+")


def find_act_container(html: str):
    """Контейнер тексту акта (bs4 Tag) або None, якщо його на сторінці немає."""
    soup = BeautifulSoup(html, "html.parser")
    return soup.find(id=ACT_CONTAINER_ID)


def _block_text(block) -> str:
    for br in block.find_all("br"):
        br.replace_with(" ")
    # Без роздільника: на сайті інлайн-теги рвуть слова й дати («10.01.2</a><a>024»).
    text = unicodedata.normalize("NFC", block.get_text(""))
    text = _IMAGE_PLACEHOLDER_RE.sub(" ", text)
    text = " ".join(text.split())
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return _SPACE_AFTER_OPEN_RE.sub(r"\1", text)


def extract_act_body(html: str) -> str | None:
    """Текст тіла акта: по рядку на абзац (p, td, li, h*), пробіли нормалізовано.

    Однаковий для HTML з API і для збереженої сторінки сайту з тим самим текстом.
    None — якщо контейнера div#article немає.
    """
    container = find_act_container(html)
    if container is None:
        return None
    return "\n".join(text for _, text in iter_act_blocks(container) if text)


def iter_act_blocks(container) -> Iterator[tuple[Any, str]]:
    """Абзаци тіла акта: (блок bs4, нормалізований текст). Текст може бути порожнім.

    Спільна основа extract_act_body і чанкера. Змінює container: прибирає не-текстові теги.
    """
    for tag in container.find_all(_NON_TEXT_TAGS):
        tag.decompose()
    for block in container.find_all(_BLOCK_TAGS):
        if block.find(_BLOCK_TAGS):  # текст візьмемо з вкладених абзаців
            continue
        yield block, _block_text(block)


def text_sha256(html: str) -> str:
    """SHA-256 тіла акта. Без контейнера — з тексту всієї сторінки (з попередженням)."""
    body = extract_act_body(html)
    if body is None:
        log.warning("Контейнер div#%s не знайдено, хеш рахується з усієї сторінки", ACT_CONTAINER_ID)
        body = normalize_text(html)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


@dataclass
class HtmlHeader:
    redaction_date: str | None = None
    doc_status: str | None = None  # «чинний», «нечинний», … — як на сторінці
    redaction_basis: str | None = None  # nreg постанови-зміни, кілька — через кому
    nreg: str | None = None


def _search_texts(html: str) -> list[str]:
    """Текст сторінки у двох варіантах: теги склеєно без роздільника і через пробіл."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return [
        " ".join(unicodedata.normalize("NFC", soup.get_text(sep)).split())
        for sep in ("", " ")
    ]


def _match_date(m: re.Match) -> str | None:
    try:
        return date(int(m["y"]), int(m["m"]), int(m["d"])).isoformat()
    except ValueError:
        return None


def _basis(m: re.Match) -> str | None:
    return re.sub(r"\s*,\s*", ",", m["basis"]) if m["basis"] else None


def parse_html_header(html: str) -> HtmlHeader:
    texts = _search_texts(html)
    for text in texts:
        m = HTML_HEADER_RE.search(text)
        if m:
            return HtmlHeader(
                redaction_date=_match_date(m),
                doc_status=m["status"].strip(),
                redaction_basis=_basis(m),
                nreg=m["nreg"],
            )
    for text in texts:  # сторінка без рядка «Документ …»: шукаємо саму «Редакція від …»
        m = REDACTION_IN_HTML_RE.search(text)
        if m:
            return HtmlHeader(redaction_date=_match_date(m), redaction_basis=_basis(m))
    return HtmlHeader()


def redaction_date_from_html(html: str) -> str | None:
    return parse_html_header(html).redaction_date


# ---------------------------------------------------------------- джерела


class Source(Protocol):
    name: str

    def get(self, act: Act) -> tuple[str, dict]: ...


def _kyiv_now() -> datetime:
    return datetime.now(KYIV)


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class Throttle:
    """Пауза перед кожним запитом, крім першого. Один потік."""

    def __init__(
        self,
        clock: Callable[[], datetime] = _kyiv_now,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[float, float], float] = random.uniform,
    ):
        self.clock = clock
        self.sleep = sleep
        self.rng = rng
        self._first = True

    def delay(self) -> float:
        hour = self.clock().astimezone(KYIV).hour
        if DAY_START_HOUR <= hour < DAY_END_HOUR:
            return self.rng(*DAY_PAUSE_RANGE_S)
        return NIGHT_PAUSE_S

    def wait(self) -> None:
        if self._first:
            self._first = False
            return
        self.sleep(self.delay())


def make_session():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    s.trust_env = False  # без проксі з оточення
    return s


def _decode(content: bytes, content_type: str) -> str:
    m = re.search(r"charset=([\w-]+)", content_type or "", re.IGNORECASE)
    if m:
        try:
            return content.decode(m.group(1))
        except (LookupError, UnicodeDecodeError):
            pass
    for enc in ("utf-8", "cp1251"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


class OpenDataSource:
    name = "opendata"

    def __init__(
        self,
        session=None,
        raw_dir: Path = RAW_DIR,
        throttle: Throttle | None = None,
        today: Callable[[], date] = lambda: _kyiv_now().date(),
    ):
        self.session = session if session is not None else make_session()
        self.raw_dir = Path(raw_dir)
        self.throttle = throttle or Throttle()
        self.today = today

    def _request(self, url: str, if_modified_since: str | None):
        headers = {"User-Agent": USER_AGENT}
        if if_modified_since:
            headers["If-Modified-Since"] = if_modified_since
        for attempt in range(MAX_RETRIES + 1):
            self.throttle.wait()
            try:
                resp = self.session.get(url, headers=headers, timeout=REQUEST_TIMEOUT_S)
            except Exception as e:  # мережеві помилки requests
                raise SkipAct(f"{url}: {e}") from e
            if resp.status_code in BLOCKED_STATUSES:
                if attempt < MAX_RETRIES:
                    log.warning(
                        "%s: HTTP %s, пауза %s с (повтор %d/%d)",
                        url, resp.status_code, BLOCKED_PAUSE_S, attempt + 1, MAX_RETRIES,
                    )
                    self.throttle.sleep(BLOCKED_PAUSE_S)
                    continue
                raise SkipAct(f"{url}: HTTP {resp.status_code} після {MAX_RETRIES} повторів")
            if resp.status_code in (200, 304):
                return resp
            raise SkipAct(f"{url}: HTTP {resp.status_code}")
        raise AssertionError("unreachable")

    def _fetch_card(self, act: Act, prev: dict) -> tuple[dict, str | None]:
        cache = self.raw_dir / f"{act.id}.card.json"
        ims = prev.get("card_last_modified") if cache.exists() else None
        resp = self._request(CARD_URL.format(nreg=act.nreg), ims)
        if resp.status_code == 304:
            card = _read_json(cache)
            if card is None:
                raise SkipAct(f"{act.id}: 304 для картки, але кеш {cache.name} не читається")
            return card, ims

        ctype = resp.headers.get("Content-Type", "")
        body = _decode(resp.content, ctype)
        if "html" in ctype.lower():
            raise MaintenanceError(f"{act.id}: замість JSON картки прийшов HTML ({ctype})")
        try:
            card = json.loads(body)
        except json.JSONDecodeError as e:
            raise MaintenanceError(f"{act.id}: картка не є JSON") from e
        if not isinstance(card, dict) or "datred" not in card:
            raise MaintenanceError(f"{act.id}: у картці немає datred")
        if card.get("nreg") and card["nreg"] != act.nreg:
            log.warning("%s: nreg у картці %s ≠ %s", act.id, card["nreg"], act.nreg)

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(card, ensure_ascii=False), encoding="utf-8")
        return card, resp.headers.get("Last-Modified")

    def _fetch_text(self, act: Act, prev: dict) -> tuple[str, str | None]:
        cache = self.raw_dir / f"{act.id}.html"
        ims = prev.get("last_modified") if cache.exists() else None
        resp = self._request(TEXT_URL.format(nreg=act.nreg), ims)
        if resp.status_code == 304:
            return cache.read_text(encoding="utf-8"), ims

        html = _decode(resp.content, resp.headers.get("Content-Type", ""))
        text = normalize_text(html)
        if not text:
            raise MaintenanceError(f"{act.id}: порожній текст")
        if len(text) < MAINTENANCE_MAX_TEXT_LEN and MAINTENANCE_MARKER in text.lower():
            raise MaintenanceError(f"{act.id}: сторінка «профілактичні роботи» замість тексту")
        return html, resp.headers.get("Last-Modified")

    def get(self, act: Act) -> tuple[str, dict]:
        prev = _read_json(self.raw_dir / f"{act.id}.json") or {}
        card, card_lm = self._fetch_card(act, prev)
        html, text_lm = self._fetch_text(act, prev)
        info = parse_card(card, self.today())
        return html, {
            "source": self.name,
            "nreg": act.nreg,
            "redaction_date": info.redaction_date,
            "redaction_date_from": "card" if info.redaction_date else None,
            "redaction_basis": (card.get("pidstava") or None),
            "doc_status": None,  # поле status картки не використовується
            "future_redaction_date": info.future_redaction_date,
            "future_redaction_undetermined": info.future_redaction_undetermined,
            "last_modified": text_lm,
            "card_last_modified": card_lm,
        }


class LocalFileSource:
    """HTML, збережені вручну: data/raw/{id}.html (+ необов'язкова картка {id}.card.json)."""

    name = "local"

    def __init__(self, raw_dir: Path = RAW_DIR, today: Callable[[], date] = lambda: _kyiv_now().date()):
        self.raw_dir = Path(raw_dir)
        self.today = today

    def get(self, act: Act) -> tuple[str, dict]:
        path = self.raw_dir / f"{act.id}.html"
        if not path.exists():
            raise SkipAct(f"{act.id}: немає файлу {path}")
        html = path.read_text(encoding="utf-8")

        header = parse_html_header(html)
        if header.nreg and header.nreg != act.nreg:
            log.warning("%s: у HTML документ %s, а в реєстрі %s", act.id, header.nreg, act.nreg)

        card = _read_json(self.raw_dir / f"{act.id}.card.json")
        if card is not None:
            info = parse_card(card, self.today())
            redaction_date = info.redaction_date
            date_from = "card"
            future_date: str | None = info.future_redaction_date
            undetermined: bool | None = info.future_redaction_undetermined
        else:
            redaction_date = header.redaction_date
            date_from = "html"
            future_date = None
            undetermined = None  # без картки майбутня редакція невідома

        if redaction_date is None:
            log.warning("%s: source=local, дату редакції не знайдено ні в картці, ні в HTML", act.id)
            date_from = None

        return html, {
            "source": self.name,
            "nreg": act.nreg,
            "redaction_date": redaction_date,
            "redaction_date_from": date_from,
            "redaction_basis": header.redaction_basis,
            "doc_status": header.doc_status,
            "future_redaction_date": future_date,
            "future_redaction_undetermined": undetermined,
            "last_modified": None,
        }


# ---------------------------------------------------------------- конвеєр


def _csv_value(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _last_rows(redactions_csv: Path) -> dict[str, dict]:
    last: dict[str, dict] = {}
    if not redactions_csv.exists():
        return last
    with redactions_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            last[row["act_id"]] = row
    return last


def _append_redaction(redactions_csv: Path, row: dict) -> None:
    redactions_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not redactions_csv.exists() or redactions_csv.stat().st_size == 0
    with redactions_csv.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REDACTIONS_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({k: _csv_value(row.get(k)) for k in REDACTIONS_FIELDS})


def pick_source(act: Act, sources: Source | Mapping[str, Source], override: str | None = None) -> Source:
    """Одне джерело — для всіх актів; словник — за override або колонкою source реєстру."""
    if not isinstance(sources, Mapping):
        return sources
    name = override or act.source
    if name not in sources:
        raise SkipAct(
            f"{act.id}: невідоме джерело {name!r} у реєстрі (очікується {' | '.join(SOURCE_NAMES)})"
        )
    return sources[name]


DATE_FROM_LABELS = {"card": "з картки", "html": "з HTML"}


def run(
    source: Source | Mapping[str, Source],
    acts: list[Act],
    raw_dir: Path = RAW_DIR,
    redactions_csv: Path = REDACTIONS_CSV,
    now: Callable[[], datetime] = _kyiv_now,
    override: str | None = None,
) -> dict[str, list[str]]:
    raw_dir = Path(raw_dir)
    redactions_csv = Path(redactions_csv)
    raw_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[str]] = {"ok": [], "skipped": []}

    for act in acts:
        try:
            src = pick_source(act, source, override)
            html, meta = src.get(act)
        except SkipAct as e:
            log.error("%s пропущено: %s", act.id, e)
            result["skipped"].append(act.id)
            continue

        stamp = now().astimezone(KYIV).isoformat(timespec="seconds")
        sha = text_sha256(html)

        html_path = raw_dir / f"{act.id}.html"
        if not html_path.exists() or html_path.read_text(encoding="utf-8") != html:
            html_path.write_text(html, encoding="utf-8")

        meta_out = {
            "source": meta.get("source"),
            "nreg": meta.get("nreg"),
            "fetched_at": stamp,
            "redaction_date": meta.get("redaction_date"),
            "redaction_date_from": meta.get("redaction_date_from"),
            "redaction_basis": meta.get("redaction_basis"),
            "doc_status": meta.get("doc_status"),
            "future_redaction_date": meta.get("future_redaction_date"),
            "future_redaction_undetermined": meta.get("future_redaction_undetermined"),
            "text_sha256": sha,
            "last_modified": meta.get("last_modified"),
        }
        if "card_last_modified" in meta:
            meta_out["card_last_modified"] = meta["card_last_modified"]
        (raw_dir / f"{act.id}.json").write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        prev = _last_rows(redactions_csv).get(act.id)
        if prev is None:
            changed = "new"
        else:
            differs = (
                prev.get("redaction_date") != _csv_value(meta_out["redaction_date"])
                or prev.get("text_sha256") != sha
            )
            changed = "true" if differs else "false"

        _append_redaction(
            redactions_csv,
            {
                "act_id": act.id,
                "source": meta_out["source"],
                "redaction_date": meta_out["redaction_date"],
                "future_redaction_date": meta_out["future_redaction_date"],
                "future_redaction_undetermined": meta_out["future_redaction_undetermined"],
                "text_sha256": sha,
                "checked_at": stamp,
                "changed": changed,
            },
        )

        rd = meta_out["redaction_date"]
        if rd and act.registry_redaction_date and rd != act.registry_redaction_date:
            log.warning(
                "%s: дата редакції з джерела %s ≠ реєстр %s (реєстр не змінено)",
                act.id, rd, act.registry_redaction_date,
            )
        log.info(
            "%s: source=%s, редакція %s (%s), підстава %s, статус %s, майбутня %s%s, changed=%s",
            act.id, meta_out["source"], rd or "—",
            DATE_FROM_LABELS.get(meta_out["redaction_date_from"], "не знайдено"),
            meta_out["redaction_basis"] or "—", meta_out["doc_status"] or "—",
            meta_out["future_redaction_date"] or "—",
            " (дату не визначено)" if meta_out["future_redaction_undetermined"] else "",
            changed,
        )
        result["ok"].append(act.id)

    return result


# ---------------------------------------------------------------- CLI


def _setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    file = logging.FileHandler(log_file, encoding="utf-8")
    file.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[console, file], force=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Завантаження актів НКРЕКП з реєстру")
    p.add_argument(
        "--source", choices=SOURCE_NAMES, default=None,
        help="перевизначити джерело для всіх актів (типово — колонка source реєстру)",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--group", default="sprint1", help="mvp_group з реєстру (типово sprint1)")
    g.add_argument("--all", action="store_true", help="усі акти реєстру")
    p.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--redactions", type=Path, default=REDACTIONS_CSV)
    args = p.parse_args(argv)

    _setup_logging(LOG_FILE)
    acts = select_acts(load_registry(args.registry_dir), group=args.group, all_acts=args.all)
    if not acts:
        log.error("У реєстрі немає актів для вибору (--group %s)", args.group)
        return 1

    sources: dict[str, Source] = {
        "opendata": OpenDataSource(raw_dir=args.raw_dir),
        "local": LocalFileSource(raw_dir=args.raw_dir),
    }
    log.info(
        "Джерело: %s, актів: %d",
        f"{args.source} (для всіх, --source)" if args.source else "з реєстру",
        len(acts),
    )
    for a in acts:
        log.info("%s → source=%s", a.id, args.source or a.source or "?")
    result = run(sources, acts, raw_dir=args.raw_dir, redactions_csv=args.redactions,
                 override=args.source)
    log.info("Готово: %d успішно, %d пропущено %s",
             len(result["ok"]), len(result["skipped"]), result["skipped"] or "")
    return 1 if result["skipped"] else 0


if __name__ == "__main__":
    sys.exit(main())
