"""Перевірка редакцій актів (T13).

Для актів реєстру: завантаження через src.loader (картка + текст, If-Modified-Since),
запис у журнал data/redactions.csv, і для актів зі зміненою датою редакції або хешем тексту
(changed = true або new) — повторне чанкування і переіндексація.

Переіндексація — через src.index (T7: reindex_act для кожного зміненого акта), якщо модуль
та індекс data/index/ уже є; інакше крок пропускається з попередженням. Відбір актів за списком змін Ради (r.json)
і --dry-run — задача T14a.

Дата останньої перевірки для UI: last_checks() і check_caption(act_id).

Запуск:
    python -m src.updates --all                 # повна перевірка (T13)
    python -m src.updates --changes --dry-run   # що оновив би список змін (T14a)
    python -m src.updates --changes             # інкрементальне оновлення
У GitHub Actions пише підсумок у $GITHUB_STEP_SUMMARY і список змінених актів
у $GITHUB_OUTPUT (changed=A06,A13).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from src import chunker, loader
from src.loader import (
    KYIV,
    RAW_DIR,
    REDACTIONS_CSV,
    REGISTRY_DIR,
    Act,
    LocalFileSource,
    OpenDataSource,
    Source,
    load_registry,
    select_acts,
)

log = logging.getLogger("updates")

LOG_FILE = loader.DATA_DIR / "updates.log"
CHANGED_VALUES = ("true", "new")


@dataclass
class UpdateResult:
    checked: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    rechunked: list[str] = field(default_factory=list)
    reindexed: bool | None = None  # None — переіндексація недоступна або не потрібна


# ---------------------------------------------------------------- переіндексація


def find_reindex(chunks_dir: Path = chunker.CHUNKS_DIR) -> Callable[[list[str]], Any] | None:
    """Переіндексація змінених актів через src.index (T7), якщо модуль і індекс уже є.

    Підтримує src.index.reindex(act_ids) і src.index.reindex_act(act_id, chunks_dir, client, embed_model).
    Індексу на диску немає → None: частковий індекс із самих змінених актів не має сенсу,
    спершу потрібен python -m src.index --rebuild.
    """
    if importlib.util.find_spec("src.index") is None:
        return None
    module = importlib.import_module("src.index")
    index_dir = Path(getattr(module, "INDEX_DIR", loader.DATA_DIR / "index"))
    if not index_dir.exists():
        log.warning("Індексу %s немає: переіндексацію пропущено (спершу python -m src.index --rebuild)", index_dir)
        return None
    fn = getattr(module, "reindex", None)
    if callable(fn):
        return fn
    per_act = getattr(module, "reindex_act", None)
    if not callable(per_act):
        return None

    def reindex(act_ids: list[str]) -> None:
        client = module.get_client(index_dir)
        embed_model = module.get_embed_model()
        for act_id in act_ids:
            per_act(act_id, chunks_dir, client, embed_model)

    return reindex


# ---------------------------------------------------------------- конвеєр


def check_updates(
    source: Source | Mapping[str, Source],
    acts: list[Act],
    registry_rows: dict[str, dict[str, str]],
    raw_dir: Path = RAW_DIR,
    redactions_csv: Path = REDACTIONS_CSV,
    chunks_dir: Path = chunker.CHUNKS_DIR,
    reindex: Callable[[list[str]], Any] | None = None,
    override: str | None = None,
    now: Callable[[], datetime] = loader._kyiv_now,
) -> UpdateResult:
    res = UpdateResult()
    run = loader.run(source, acts, raw_dir=raw_dir, redactions_csv=redactions_csv, now=now, override=override)
    res.checked, res.skipped = run["ok"], run["skipped"]

    last = loader._last_rows(Path(redactions_csv))
    res.changed = [a for a in res.checked if last.get(a, {}).get("changed") in CHANGED_VALUES]

    for act_id in res.changed:
        summary = chunker.chunk_act(act_id, registry_rows.get(act_id, {}), raw_dir=raw_dir, out_dir=chunks_dir)
        if summary:
            res.rechunked.append(act_id)

    if res.rechunked:
        if reindex is None:
            log.warning("src.index.reindex ще немає (T7): переіндексацію %s пропущено", res.rechunked)
        else:
            reindex(res.rechunked)
            res.reindexed = True
    return res


# ---------------------------------------------------------------- список змін Ради (T14a)


CHANGES_URL = loader.OPENDATA_BASE + "/laws/main/r.json"
CHANGES_CACHE = "r.json"
CHANGES_META = "r.meta.json"
_NREG_RE = re.compile(rf"^{loader._NREG}$")


@dataclass
class ChangesList:
    nregs: set[str]
    last_modified: str | None
    from_cache: bool  # 304 Not Modified — список не змінився з минулого запуску
    origin: str = "network"  # network | file


def fetch_changes(source: OpenDataSource, raw_dir: Path = RAW_DIR, url: str = CHANGES_URL) -> ChangesList:
    """Один запит за списком змінених документів: User-Agent OpenData, пауза й повтори на 403/429
    (OpenDataSource._request), If-Modified-Since з кешу data/raw/r.json. HTML замість JSON — помилка."""
    raw_dir = Path(raw_dir)
    cache, meta_path = raw_dir / CHANGES_CACHE, raw_dir / CHANGES_META
    prev = loader._read_json(meta_path) or {}
    ims = prev.get("last_modified") if cache.exists() else None
    resp = source._request(url, ims)
    if resp.status_code == 304:
        data = loader._read_json(cache)
        if data is None:
            raise loader.SkipAct(f"{url}: 304, але кеш {cache.name} не читається")
        return ChangesList(changed_nregs(data), ims, True)

    ctype = resp.headers.get("Content-Type", "")
    if "html" in ctype.lower():
        raise loader.MaintenanceError(f"{url}: замість JSON прийшов HTML ({ctype})")
    body = loader._decode(resp.content, ctype)
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        raise loader.MaintenanceError(f"{url}: відповідь не є JSON") from e
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(body, encoding="utf-8")
    lm = resp.headers.get("Last-Modified")
    meta_path.write_text(json.dumps({"last_modified": lm}, ensure_ascii=False), encoding="utf-8")
    return ChangesList(changed_nregs(data), lm, False)


def load_changes_file(path: Path) -> ChangesList:
    """Локальний r.json (тести, повторний розбір без мережі)."""
    return ChangesList(changed_nregs(json.loads(Path(path).read_text(encoding="utf-8"))), None, False, "file")


def changed_nregs(data: Any) -> set[str]:
    """nreg документів зі списку змін: {"cnt", "list": [{"nreg": "v0309874-18", "poddat": …}, …]}.

    Якщо структура інша (портал у тестовій експлуатації), — усі рядкові значення за шаблоном
    номера документа Ради; зайві збіги не шкодять, далі список перетинається з nreg реєстру.
    """
    if isinstance(data, dict) and isinstance(data.get("list"), list):
        return {
            str(e["nreg"]).strip()
            for e in data["list"]
            if isinstance(e, dict) and str(e.get("nreg") or "").strip()
        }
    log.warning("r.json: немає масиву list — шукаю nreg у всіх полях")
    found: set[str] = set()
    stack = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str) and _NREG_RE.match(item.strip()):
            found.add(item.strip())
    return found


@dataclass
class ChangesPlan:
    to_update: list[Act]  # source=opendata, уже в журналі, nreg у списку змін
    unlisted: list[Act]  # source=opendata, уже в журналі, у списку змін немає
    not_opendata: list[Act]  # local тощо — список змін Ради їх не стосується
    not_loaded: list[Act] = field(default_factory=list)  # ще жодного разу не завантажені


def plan_changes(acts: list[Act], nregs: set[str], journal: Mapping[str, Any] | None = None) -> ChangesPlan:
    """Інкрементальне оновлення стосується лише вже завантажених актів (є в журналі):
    перше завантаження — python -m src.loader (або src.updates --group/--all)."""
    plan = ChangesPlan([], [], [])
    for act in acts:
        if act.source != "opendata":
            plan.not_opendata.append(act)
        elif journal is not None and act.id not in journal:
            plan.not_loaded.append(act)
        elif act.nreg in nregs:
            plan.to_update.append(act)
        else:
            plan.unlisted.append(act)
    return plan


def record_unlisted(
    acts: list[Act], redactions_csv: Path = REDACTIONS_CSV, now: Callable[[], datetime] = loader._kyiv_now
) -> list[str]:
    """Акти, яких немає в списку змін: рядок журналу з тими ж редакцією й хешем, новою датою
    перевірки і changed=false (без запитів). Акти без попереднього запису — пропускаються."""
    last = loader._last_rows(Path(redactions_csv))
    stamp = now().astimezone(KYIV).isoformat(timespec="seconds")
    recorded = []
    for act in acts:
        prev = last.get(act.id)
        if not prev:
            log.warning("%s: немає в журналі — спершу повна перевірка (python -m src.updates --all)", act.id)
            continue
        loader._append_redaction(Path(redactions_csv), {**prev, "checked_at": stamp, "changed": "false"})
        recorded.append(act.id)
    return recorded


def render_plan(plan: ChangesPlan, changes: ChangesList, journal: Mapping[str, Mapping[str, str]]) -> str:
    def line(a: Act) -> str:
        prev = journal.get(a.id) or {}
        return f"  {a.id} {a.nreg} (у журналі: редакція {prev.get('redaction_date') or '—'})"

    if changes.origin == "file":
        src = "локальний файл"
    elif changes.from_cache:
        src = "кеш, 304 Not Modified"
    else:
        src = f"Last-Modified {changes.last_modified or '—'}"
    out = [f"Список змін Ради: {len(changes.nregs)} документів ({src})."]
    out.append(f"Було б оновлено (loader → chunker → index --act): {len(plan.to_update)}")
    out += [line(a) for a in plan.to_update] or ["  —"]
    out.append(f"Без змін за списком (лише дата перевірки в журналі): {len(plan.unlisted)}")
    out += [line(a) for a in plan.unlisted] or ["  —"]
    if plan.not_opendata:
        out.append("Не opendata, список змін не стосується: " + ", ".join(a.id for a in plan.not_opendata))
    if plan.not_loaded:
        listed = [a.id + ("*" if a.nreg in changes.nregs else "") for a in plan.not_loaded]
        out.append("Ще не завантажені, пропущено (* — є у списку змін): " + ", ".join(listed))
    return "\n".join(out)


def update_from_changes(
    changes: ChangesList,
    source: Source | Mapping[str, Source],
    acts: list[Act],
    registry_rows: dict[str, dict[str, str]],
    dry_run: bool = False,
    raw_dir: Path = RAW_DIR,
    redactions_csv: Path = REDACTIONS_CSV,
    chunks_dir: Path = chunker.CHUNKS_DIR,
    reindex: Callable[[list[str]], Any] | None = None,
    now: Callable[[], datetime] = loader._kyiv_now,
) -> tuple[ChangesPlan, UpdateResult | None]:
    """Лише акти зі списку змін: loader → chunker (якщо змінились дата редакції чи хеш) → reindex_act.
    dry_run — нічого не завантажує й не пише."""
    plan = plan_changes(acts, changes.nregs, loader._last_rows(Path(redactions_csv)))
    if dry_run:
        return plan, None
    res = check_updates(
        source, plan.to_update, registry_rows, raw_dir=raw_dir, redactions_csv=redactions_csv,
        chunks_dir=chunks_dir, reindex=reindex, now=now,
    )
    record_unlisted(plan.unlisted, redactions_csv, now)
    return plan, res


# ---------------------------------------------------------------- звіт для GitHub Actions


def render_summary(res: UpdateResult) -> str:
    def ids(xs: list[str]) -> str:
        return ", ".join(xs) if xs else "—"

    reindex = {True: "так", None: "ні (немає змін або src.index ще не готовий)"}.get(res.reindexed, "ні")
    return "\n".join([
        "## Перевірка редакцій",
        "",
        "| | Акти |",
        "|---|---|",
        f"| Перевірено ({len(res.checked)}) | {ids(res.checked)} |",
        f"| Змінено або нові ({len(res.changed)}) | {ids(res.changed)} |",
        f"| Пропущено ({len(res.skipped)}) | {ids(res.skipped)} |",
        f"| Перечанковано | {ids(res.rechunked)} |",
        "",
        f"Переіндексація: {reindex}.",
        "",
        "Джерело: Портал відкритих даних Верховної Ради України, https://data.rada.gov.ua",
        "",
    ])


def write_github_outputs(res: UpdateResult, env: Mapping[str, str] = os.environ) -> None:
    summary_path = env.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(render_summary(res))
    output_path = env.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(f"changed={','.join(res.changed)}\n")
            f.write(f"skipped={','.join(res.skipped)}\n")


# ---------------------------------------------------------------- дата перевірки для UI


def last_checks(redactions_csv: Path = REDACTIONS_CSV) -> dict[str, dict[str, str]]:
    """Останній рядок журналу для кожного акта: redaction_date, checked_at, changed, source…"""
    return loader._last_rows(Path(redactions_csv))


def _ddmmyyyy(iso: str) -> str:
    y, m, d = iso[:10].split("-")
    return f"{d}.{m}.{y}"


def check_caption(act_id: str, checks: Mapping[str, Mapping[str, str]] | None = None) -> str:
    """Підпис для UI: «Редакція від 30.07.2026 · перевірено 18.12.2026 03:00».

    Майбутня редакція: «· нова редакція з 01.03.2027» або «· є зміни, дату набрання чинності
    не визначено». Дата 3000-01-01 ніколи не показується.
    """
    row = (checks if checks is not None else last_checks()).get(act_id)
    if not row:
        return "Редакцію ще не перевірено"
    parts = []
    if row.get("redaction_date"):
        parts.append(f"Редакція від {_ddmmyyyy(row['redaction_date'])}")
    if row.get("checked_at"):
        checked = datetime.fromisoformat(row["checked_at"]).astimezone(KYIV)
        parts.append(f"перевірено {checked.strftime('%d.%m.%Y %H:%M')}")
    if row.get("future_redaction_date"):
        parts.append(f"нова редакція з {_ddmmyyyy(row['future_redaction_date'])}")
    elif row.get("future_redaction_undetermined") == "true":
        parts.append("є зміни, дату набрання чинності не визначено")
    return " · ".join(parts) or "Редакцію ще не перевірено"


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Перевірка редакцій актів НКРЕКП")
    p.add_argument("--source", choices=loader.SOURCE_NAMES, default=None,
                   help="перевизначити джерело для всіх актів (типово — колонка source реєстру)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--group", default=None,
                   help="mvp_group з реєстру (типово sprint1; з --changes — усі акти)")
    g.add_argument("--all", action="store_true", help="усі акти реєстру")
    p.add_argument("--changes", action="store_true",
                   help="інкрементально: лише акти зі списку змін Ради (r.json)")
    p.add_argument("--dry-run", action="store_true", help="з --changes: лише показати, що було б оновлено")
    p.add_argument("--changes-file", type=Path, help="з --changes: локальний r.json замість запиту")
    p.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--redactions", type=Path, default=REDACTIONS_CSV)
    p.add_argument("--chunks-dir", type=Path, default=chunker.CHUNKS_DIR)
    p.add_argument("--no-reindex", action="store_true", help="не викликати src.index.reindex")
    args = p.parse_args(argv)
    if (args.dry_run or args.changes_file) and not args.changes:
        p.error("--dry-run і --changes-file — лише разом з --changes")

    loader._setup_logging(LOG_FILE)
    all_acts = args.all or (args.changes and args.group is None)
    acts = select_acts(load_registry(args.registry_dir), group=args.group or "sprint1", all_acts=all_acts)
    if not acts:
        log.error("У реєстрі немає актів для вибору (--group %s)", args.group)
        return 1

    sources: dict[str, Source] = {
        "opendata": OpenDataSource(raw_dir=args.raw_dir),
        "local": LocalFileSource(raw_dir=args.raw_dir),
    }
    if args.changes:
        return run_changes(args, acts, sources)

    res = check_updates(
        sources, acts, chunker.load_registry_rows(args.registry_dir),
        raw_dir=args.raw_dir, redactions_csv=args.redactions, chunks_dir=args.chunks_dir,
        reindex=None if args.no_reindex else find_reindex(args.chunks_dir), override=args.source,
    )
    write_github_outputs(res)
    log.info("Готово: перевірено %d, змінено %s, пропущено %s",
             len(res.checked), res.changed or "—", res.skipped or "—")
    return 0 if res.checked or not acts else 1


def run_changes(args: argparse.Namespace, acts: list[Act], sources: dict[str, Source]) -> int:
    try:
        changes = (
            load_changes_file(args.changes_file) if args.changes_file
            else fetch_changes(sources["opendata"], args.raw_dir)
        )
    except loader.SkipAct as e:
        log.error("Список змін не отримано: %s", e)
        return 1
    plan, res = update_from_changes(
        changes, sources, acts, chunker.load_registry_rows(args.registry_dir),
        dry_run=args.dry_run, raw_dir=args.raw_dir, redactions_csv=args.redactions,
        chunks_dir=args.chunks_dir,
        reindex=None if (args.no_reindex or args.dry_run) else find_reindex(args.chunks_dir),
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(("[dry-run] " if args.dry_run else "") + render_plan(plan, changes, last_checks(args.redactions)))
    if res is not None:
        write_github_outputs(res)
        log.info("Готово: оновлено %s, змінено %s, пропущено %s",
                 res.checked or "—", res.changed or "—", res.skipped or "—")
        return 1 if res.skipped and not res.checked else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
