"""Перевірка редакцій актів (T13).

Для актів реєстру: завантаження через src.loader (картка + текст, If-Modified-Since),
запис у журнал data/redactions.csv, і для актів зі зміненою датою редакції або хешем тексту
(changed = true або new) — повторне чанкування і переіндексація.

Переіндексація — через src.index (T7: reindex_act для кожного зміненого акта), якщо модуль
та індекс data/index/ уже є; інакше крок пропускається з попередженням. Відбір актів за списком змін Ради (r.json)
і --dry-run — задача T14a.

Дата останньої перевірки для UI: last_checks() і check_caption(act_id).

Запуск:
    python -m src.updates --all
У GitHub Actions пише підсумок у $GITHUB_STEP_SUMMARY і список змінених актів
у $GITHUB_OUTPUT (changed=A06,A13).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import logging
import os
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
    g.add_argument("--group", default="sprint1", help="mvp_group з реєстру (типово sprint1)")
    g.add_argument("--all", action="store_true", help="усі акти реєстру")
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

    sources: dict[str, Source] = {
        "opendata": OpenDataSource(raw_dir=args.raw_dir),
        "local": LocalFileSource(raw_dir=args.raw_dir),
    }

    res = check_updates(
        sources, acts, chunker.load_registry_rows(args.registry_dir),
        raw_dir=args.raw_dir, redactions_csv=args.redactions, chunks_dir=args.chunks_dir,
        reindex=None if args.no_reindex else find_reindex(args.chunks_dir), override=args.source,
    )
    write_github_outputs(res)
    log.info("Готово: перевірено %d, змінено %s, пропущено %s",
             len(res.checked), res.changed or "—", res.skipped or "—")
    return 0 if res.checked or not acts else 1


if __name__ == "__main__":
    sys.exit(main())
