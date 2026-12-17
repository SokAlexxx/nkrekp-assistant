"""Перевірка редакцій актів (T13).

Для актів реєстру: завантаження через src.loader (картка + текст, If-Modified-Since),
запис у журнал data/redactions.csv, і для актів зі зміненою датою редакції або хешем тексту
(changed = true або new) — повторне чанкування і переіндексація.

Переіндексація викликає src.index.reindex(act_ids), якщо модуль уже є (T7);
інакше крок пропускається з попередженням.

--only-changed спершу читає список змінених документів API (/laws/main/r.json) і перевіряє
лише акти, чий nreg є в цьому списку. Якщо список не вдалося отримати чи розібрати,
перевіряються всі вибрані акти.

Запуск:
    python -m src.updates --all
    python -m src.updates --group sprint1 --only-changed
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
    OPENDATA_BASE,
    RAW_DIR,
    REDACTIONS_CSV,
    REGISTRY_DIR,
    Act,
    LocalFileSource,
    OpenDataSource,
    SkipAct,
    Source,
    load_registry,
    select_acts,
)

log = logging.getLogger("updates")

CHANGED_LIST_URL = OPENDATA_BASE + "/laws/main/r.json"
LOG_FILE = loader.DATA_DIR / "updates.log"
CHANGED_VALUES = ("true", "new")

# nreg у списку змін: «v1468874-17», «2019-19», «1540-19» тощо.
_NREG_RE = re.compile(r"^[0-9a-z]+(?:-[0-9a-z]+)*-\d{2}$")


@dataclass
class UpdateResult:
    checked: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    not_in_change_list: list[str] = field(default_factory=list)
    rechunked: list[str] = field(default_factory=list)
    reindexed: bool | None = None  # None — переіндексація недоступна або не потрібна


# ---------------------------------------------------------------- список змін API


def nregs_from_payload(payload: Any) -> set[str]:
    """Усі рядки, схожі на nreg, з довільної JSON-структури списку змін.

    Формат r.json офіційно не задокументований, тому шукаємо рекурсивно
    (значення рядків і ключі словників).
    """
    found: set[str] = set()
    stack = [payload]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            s = item.strip().lower()
            if _NREG_RE.match(s):
                found.add(s)
        elif isinstance(item, Mapping):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return found


def fetch_change_list(source: OpenDataSource) -> set[str] | None:
    """nreg змінених документів з r.json або None, якщо список отримати не вдалося."""
    try:
        resp = source._request(CHANGED_LIST_URL, None)
    except SkipAct as e:
        log.warning("Список змін недоступний (%s), перевіряю всі акти", e)
        return None
    ctype = resp.headers.get("Content-Type", "")
    if "html" in ctype.lower():
        log.warning("Замість JSON списку змін прийшов HTML (%s), перевіряю всі акти", ctype)
        return None
    try:
        payload = json.loads(loader._decode(resp.content, ctype))
    except (json.JSONDecodeError, TypeError) as e:
        log.warning("Список змін не є JSON (%s), перевіряю всі акти", e)
        return None
    nregs = nregs_from_payload(payload)
    if not nregs:
        log.warning("У списку змін не знайдено жодного nreg, перевіряю всі акти")
        return None
    return nregs


def filter_by_change_list(acts: list[Act], nregs: set[str] | None) -> tuple[list[Act], list[Act]]:
    """(акти для перевірки, акти поза списком змін). Акти local перевіряються завжди."""
    if nregs is None:
        return list(acts), []
    keep, rest = [], []
    for a in acts:
        (keep if a.source == "local" or a.nreg.lower() in nregs else rest).append(a)
    return keep, rest


# ---------------------------------------------------------------- переіндексація


def find_reindex() -> Callable[[list[str]], Any] | None:
    """src.index.reindex(act_ids), якщо T7 уже в репозиторії."""
    if importlib.util.find_spec("src.index") is None:
        return None
    module = importlib.import_module("src.index")
    fn = getattr(module, "reindex", None)
    return fn if callable(fn) else None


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
        f"| Немає у списку змін API ({len(res.not_in_change_list)}) | {ids(res.not_in_change_list)} |",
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


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Перевірка редакцій актів НКРЕКП")
    p.add_argument("--source", choices=loader.SOURCE_NAMES, default=None,
                   help="перевизначити джерело для всіх актів (типово — колонка source реєстру)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--group", default="sprint1", help="mvp_group з реєстру (типово sprint1)")
    g.add_argument("--all", action="store_true", help="усі акти реєстру")
    p.add_argument("--only-changed", action="store_true",
                   help="перевіряти лише акти зі списку змін API (r.json)")
    p.add_argument("--registry-dir", type=Path, default=REGISTRY_DIR)
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--redactions", type=Path, default=REDACTIONS_CSV)
    p.add_argument("--chunks-dir", type=Path, default=chunker.CHUNKS_DIR)
    p.add_argument("--no-reindex", action="store_true", help="не викликати src.index.reindex")
    args = p.parse_args(argv)

    loader._setup_logging(LOG_FILE)
    acts = select_acts(load_registry(args.registry_dir), group=args.group, all_acts=args.all)
    if not acts:
        log.error("У реєстрі немає актів для вибору (--group %s)", args.group)
        return 1

    opendata = OpenDataSource(raw_dir=args.raw_dir)
    sources: dict[str, Source] = {"opendata": opendata, "local": LocalFileSource(raw_dir=args.raw_dir)}

    rest: list[Act] = []
    if args.only_changed:
        acts, rest = filter_by_change_list(acts, fetch_change_list(opendata))
        log.info("За списком змін API: перевіряю %d, без змін %d", len(acts), len(rest))

    res = check_updates(
        sources, acts, chunker.load_registry_rows(args.registry_dir),
        raw_dir=args.raw_dir, redactions_csv=args.redactions, chunks_dir=args.chunks_dir,
        reindex=None if args.no_reindex else find_reindex(), override=args.source,
    )
    res.not_in_change_list = [a.id for a in rest]
    write_github_outputs(res)
    log.info("Готово: перевірено %d, змінено %s, пропущено %s",
             len(res.checked), res.changed or "—", res.skipped or "—")
    return 0 if res.checked or not acts else 1


if __name__ == "__main__":
    sys.exit(main())
