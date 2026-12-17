#!/usr/bin/env python3
"""
Створює GitHub-налаштування курсового проєкту «НКРЕКП-асистент» (задачі T1 + T2):
  - мітки епіків E1–E7, мітку change-request, мілстоуни «Спринт 1/2»
  - 20 Issues з епіком, оцінкою, виконавцем, залежностями й критеріями прийняття
  - залежності «blocked by» між Issues (де GitHub це підтримує)
  - GitHub Project з полями Estimate, Actual, Iteration, Start, Due, Priority (MoSCoW)
  - усі Issues у Project із заповненими полями; T4 (вже готова) закрита й у Done

Потрібно: gh CLI, увійти з доступом до проєктів:
    gh auth login
    gh auth refresh -s project

Запуск (спершу без змін, потім по-справжньому):
    python setup_project.py --repo OWNER/REPO --partner ANDRII_LOGIN --dry-run
    python setup_project.py --repo OWNER/REPO --partner ANDRII_LOGIN

Скрипт можна безпечно запускати повторно: існуючі мітки, Issues ([T#] у назві),
проєкт із тією самою назвою та поля не дублюються.
Вигляди Board і Roadmap GitHub через API створити не дає: інструкція в кінці виводу.
"""
import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_TITLE = "НКРЕКП-асистент: спринти"
DRY = False


def run(args, input_json=None, check=True):
    """Run gh with args; return parsed JSON (or text). In dry-run, print write calls."""
    is_write = not (
        args[:1] == ["api"] and ("-X" not in args or "GET" in args) and "-f" not in args and "-F" not in args and "--input" not in args
    ) and not (len(args) > 1 and args[1] in ("list", "field-list", "item-list", "view"))
    if DRY and is_write:
        print("  [dry-run] gh", " ".join(a if len(a) < 80 else a[:77] + "..." for a in args))
        return None
    p = subprocess.run(
        ["gh"] + args,
        input=json.dumps(input_json) if input_json is not None else None,
        capture_output=True, text=True, encoding="utf-8",
    )
    if p.returncode != 0:
        if check:
            sys.exit(f"Помилка: gh {' '.join(args[:4])} ...\n{p.stderr.strip()}")
        return {"_error": p.stderr.strip()}
    out = p.stdout.strip()
    try:
        return json.loads(out) if out else None
    except json.JSONDecodeError:
        return out


def api(path, method="GET", body=None, check=True):
    args = ["api", path, "-H", "Accept: application/vnd.github+json"]
    if method != "GET":
        args += ["-X", method]
    if body is not None:
        args += ["--input", "-"]
    return run(args, input_json=body, check=check)


def api_pages(path):
    items, page = [], 1
    sep = "&" if "?" in path else "?"
    while True:
        chunk = api(f"{path}{sep}per_page=100&page={page}")
        if not chunk:
            return items
        items += chunk
        if len(chunk) < 100:
            return items
        page += 1


def graphql(query, **vars_):
    args = ["api", "graphql", "-f", f"query={query}"]
    for k, v in vars_.items():
        args += ["-F" if isinstance(v, int) else "-f", f"{k}={v}"]
    return run(args, check=False)


# ---------- dates ----------

def dates_for(task, sprints, start, mode):
    """Return (start_date, due_date) for a task."""
    if mode == "scaled":  # 1 година плану = 1 день на Roadmap, щоб Roadmap повторював Гант
        s = math.floor(task["start_h"])
        e = max(s, math.ceil(task["end_h"]) - 1)
        return start + dt.timedelta(days=s), start + dt.timedelta(days=e)
    d = sprint_ranges(sprints, start, mode)[task["sprint"] - 1][0]
    return d, d


def sprint_ranges(sprints, start, mode):
    if mode == "scaled":
        # спринт 1 = години 0–6 → дні 0–5; спринт 2 = години 6–10 → дні 6–9
        return [(start, 6), (start + dt.timedelta(days=6), 4)]
    return [(start + dt.timedelta(days=i), 1) for i in range(len(sprints))]


# ---------- body ----------

def issue_body(t, data, partner_login, me):
    ep = data["epics"][t["epic"]]
    who = me if t["who"] == "A" else (partner_login or "Андрій")
    who_name = "A — Олексій" if t["who"] == "A" else "B — Андрій"
    deps = ", ".join(f"[{d}]" for d in t["deps"]) or "—"
    if t.get("dep_note"):
        deps += f" ({t['dep_note']})"
    ac = "\n".join(f"- [{'x' if t.get('done') else ' '}] {a}" for a in t["ac"])
    return f"""**Епік:** {ep['name']} — {ep['goal']}
**Виконавець:** {who_name} (@{who})
**Оцінка:** {t['est']} год · **Спринт:** {t['sprint']} · **План:** {t['start_h']}–{t['end_h']} год від старту
**Пріоритет (MoSCoW):** {t['moscow']}
**Залежить від:** {deps}

### Критерій прийняття
{ac}

### Definition of Done
- [ ] код у main через PR з рев'ю (для задач з кодом)
- [ ] критерій прийняття перевірений вручну
- [ ] у Project заповнено поле Actual (фактичний час, год)
"""


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="OWNER/REPO")
    ap.add_argument("--partner", default="", help="GitHub-логін Андрія (учасник B)")
    ap.add_argument("--project-owner", default="", help="Власник Project (за замовчуванням власник репозиторію)")
    ap.add_argument("--start-date", default="2026-12-17")
    ap.add_argument("--date-mode", choices=["scaled", "real"], default="scaled",
                    help="scaled: 1 год плану = 1 день на Roadmap (вигляд як Гант); real: спринт = 1 календарний день")
    ap.add_argument("--create-repo", action="store_true", help="Створити приватний репозиторій, якщо його ще нема")
    ap.add_argument("--clean-footers", action="store_true",
                    help="Лише прибрати службовий підпис внизу описів Issues/PR і вийти")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    DRY = a.dry_run

    data = json.load(open(os.path.join(HERE, "tasks.json"), encoding="utf-8"))
    tasks = data["tasks"]
    start = dt.date.fromisoformat(a.start_date)
    owner, name = a.repo.split("/")
    me = run(["api", "user", "--jq", ".login"])
    print(f"gh увійшов як {me}")

    if a.clean_footers:
        import re
        pat = re.compile(r"\n*-{3}\n_Generated by \[[^\]]+\]\([^)]+\)_\s*$")
        for it in api_pages(f"repos/{a.repo}/issues?state=all"):
            body = it.get("body") or ""
            nb = pat.sub("", body).rstrip() + "\n"
            if nb != body:
                print(f"Чищу опис #{it['number']}")
                api(f"repos/{a.repo}/issues/{it['number']}", "PATCH", {"body": nb})
        return

    # --- repo + доступ B (T1) ---
    repo = api(f"repos/{a.repo}", check=False)
    repo_exists = not (isinstance(repo, dict) and repo.get("_error"))
    if not repo_exists:
        if not a.create_repo:
            sys.exit(f"Репозиторій {a.repo} не знайдено. Додайте --create-repo, щоб створити його.")
        print(f"Створюю приватний репозиторій {a.repo}")
        path = "user/repos" if owner == me else f"orgs/{owner}/repos"
        api(path, "POST", {"name": name, "private": True, "auto_init": True,
                           "description": "НКРЕКП-асистент: RAG по нормативці ринку електроенергії"})
    if a.partner and a.partner.lower() != me.lower():
        r = api(f"repos/{a.repo}/collaborators/{a.partner}", check=False)
        if isinstance(r, dict) and r.get("_error"):
            print(f"Запрошую {a.partner} у репозиторій (write)")
            api(f"repos/{a.repo}/collaborators/{a.partner}", "PUT", {"permission": "push"}, check=False)

    # --- labels ---
    can_read = repo_exists or not DRY
    existing = {l["name"] for l in api_pages(f"repos/{a.repo}/labels")} if can_read else set()
    labels = [(e["name"], e["color"], e["goal"]) for e in data["epics"].values()]
    labels.append(("change-request", "000000", "Change Request (зміна вимог)"))
    for n, c, d in labels:
        if n not in existing:
            print(f"Мітка: {n}")
            api(f"repos/{a.repo}/labels", "POST", {"name": n, "color": c, "description": d[:100]})

    # --- milestones (дублюють спринти, видно прямо в Issues) ---
    ranges = sprint_ranges(data["sprints"], start, a.date_mode)
    ms_existing = {m["title"]: m["number"] for m in api_pages(f"repos/{a.repo}/milestones?state=all")} if can_read else {}
    ms_num = {}
    for i, sp in enumerate(data["sprints"]):
        due = ranges[i][0] + dt.timedelta(days=ranges[i][1] - 1)
        if sp["title"] in ms_existing:
            ms_num[i + 1] = ms_existing[sp["title"]]
            continue
        print(f"Мілстоун: {sp['title']}")
        r = api(f"repos/{a.repo}/milestones", "POST",
                {"title": sp["title"], "due_on": f"{due.isoformat()}T23:00:00Z",
                 "description": f"Години {sp['start_h']}–{sp['end_h']} від старту"})
        ms_num[i + 1] = r["number"] if r else 0

    # --- issues (T2) ---
    have = {}
    if can_read:
        for it in api_pages(f"repos/{a.repo}/issues?state=all"):
            if "pull_request" in it:
                continue
            ttl = it["title"]
            if ttl.startswith("[T") and "]" in ttl:
                have[ttl[1:ttl.index("]")]] = it
    issues = {}
    for t in tasks:
        if t["id"] in have:
            issues[t["id"]] = have[t["id"]]
            continue
        lab = [data["epics"][t["epic"]]["name"]] + (["change-request"] if t["epic"] == "E6" else [])
        assignee = me if t["who"] == "A" else a.partner
        body = {"title": f"[{t['id']}] {t['title']}", "body": issue_body(t, data, a.partner, me),
                "labels": lab, "milestone": ms_num.get(t["sprint"]) or None}
        print(f"Issue: [{t['id']}] {t['title'][:60]}")
        r = api(f"repos/{a.repo}/issues", "POST", body)
        if r and assignee:
            ar = api(f"repos/{a.repo}/issues/{r['number']}/assignees", "POST", {"assignees": [assignee]}, check=False)
            if not (ar and ar.get("assignees")):
                print(f"  ! не вдалося призначити {assignee} (запрошення ще не прийняте?). Призначте пізніше.")
        if r and t.get("done"):
            api(f"repos/{a.repo}/issues/{r['number']}", "PATCH", {"state": "closed", "state_reason": "completed"})
        issues[t["id"]] = r or {"number": 0, "id": 0, "html_url": ""}

    # --- dependencies (blocked by) ---
    for t in tasks:
        for d in t["deps"]:
            if not issues[t["id"]].get("number") or not issues[d].get("id"):
                continue
            r = api(f"repos/{a.repo}/issues/{issues[t['id']]['number']}/dependencies/blocked_by", "POST",
                    {"issue_id": issues[d]["id"]}, check=False)
            if isinstance(r, dict) and r.get("_error") and "already" not in r["_error"].lower():
                print(f"  ! залежність {t['id']} ← {d}: {r['_error'][:120]} (вона все одно є в описі Issue)")

    # --- project (T1) ---
    powner = a.project_owner or owner
    plist = run(["project", "list", "--owner", powner, "--format", "json", "--limit", "100"])
    proj = next((p for p in (plist or {}).get("projects", []) if p["title"] == PROJECT_TITLE), None)
    if not proj:
        print(f"Project: {PROJECT_TITLE}")
        proj = run(["project", "create", "--owner", powner, "--title", PROJECT_TITLE, "--format", "json"])
    if DRY and not proj:
        print("\n[dry-run] далі — поля й елементи Project; вихід.")
        return
    pnum, pid = str(proj["number"]), proj["id"]
    run(["project", "link", pnum, "--owner", powner, "--repo", a.repo], check=False)

    def fields():
        return {f["name"]: f for f in run(["project", "field-list", pnum, "--owner", powner, "--format", "json", "--limit", "50"])["fields"]}

    f = fields()
    for fname, ftype, extra in [("Estimate", "NUMBER", []), ("Actual", "NUMBER", []), ("Start", "DATE", []),
                                ("Due", "DATE", []),
                                ("Priority", "SINGLE_SELECT", ["--single-select-options", "Must,Should,Could,Won't"])]:
        if fname not in f:
            print(f"Поле: {fname}")
            run(["project", "field-create", pnum, "--owner", powner, "--name", fname, "--data-type", ftype] + extra)

    # Iteration: створюється лише через GraphQL; запасний варіант — single select «Sprint»
    sprint_field_kind = "iteration"
    if "Iteration" not in f:
        its = ", ".join(
            f'{{title: {json.dumps(sp["title"], ensure_ascii=False)}, startDate: "{ranges[i][0].isoformat()}", duration: {ranges[i][1]}}}'
            for i, sp in enumerate(data["sprints"]))
        q = f"""mutation($pid: ID!) {{ createProjectV2Field(input: {{projectId: $pid, dataType: ITERATION, name: "Iteration",
              iterationConfiguration: {{startDate: "{ranges[0][0].isoformat()}", duration: {ranges[0][1]}, iterations: [{its}]}}}})
              {{ projectV2Field {{ ... on ProjectV2IterationField {{ id }} }} }} }}"""
        print("Поле: Iteration")
        r = graphql(q, pid=pid)
        if isinstance(r, dict) and r.get("_error"):
            print(f"  ! Iteration через API не створилось ({r['_error'][:100]}). Роблю поле «Sprint» (single select).")
            sprint_field_kind = "select"
            if "Sprint" not in f:
                run(["project", "field-create", pnum, "--owner", powner, "--name", "Sprint", "--data-type",
                     "SINGLE_SELECT", "--single-select-options", "Спринт 1,Спринт 2"])
    f = fields()
    if sprint_field_kind == "iteration":
        it_field = f["Iteration"]
        q = """query($fid: ID!) { node(id: $fid) { ... on ProjectV2IterationField {
                 configuration { iterations { id startDate } } } } }"""
        r = graphql(q, fid=it_field["id"]) or {}
        its = (((r.get("data") or {}).get("node") or {}).get("configuration") or {}).get("iterations", [])
        it_ids = {i + 1: x["id"] for i, x in enumerate(sorted(its, key=lambda x: x["startDate"]))}
        if len(it_ids) < 2:
            print("  ! Ітерації не знайдено в полі Iteration: задайте їх у налаштуваннях поля й запустіть скрипт ще раз.")
    status = f.get("Status")
    opt = lambda fld, n: next(o["id"] for o in fld["options"] if o["name"] == n)

    items = {i["content"].get("number"): i for i in
             run(["project", "item-list", pnum, "--owner", powner, "--format", "json", "--limit", "200"])["items"]
             if i.get("content")}
    for t in tasks:
        iss = issues[t["id"]]
        item = items.get(iss["number"]) or run(["project", "item-add", pnum, "--owner", powner,
                                                 "--url", iss["html_url"], "--format", "json"])
        iid = item["id"]
        s, d = dates_for(t, data["sprints"], start, a.date_mode)
        base = ["project", "item-edit", "--id", iid, "--project-id", pid]
        run(base + ["--field-id", f["Estimate"]["id"], "--number", str(t["est"])])
        run(base + ["--field-id", f["Start"]["id"], "--date", s.isoformat()])
        run(base + ["--field-id", f["Due"]["id"], "--date", d.isoformat()])
        run(base + ["--field-id", f["Priority"]["id"], "--single-select-option-id", opt(f["Priority"], t["moscow"])])
        if sprint_field_kind == "iteration" and t["sprint"] in it_ids:
            run(base + ["--field-id", it_field["id"], "--iteration-id", it_ids[t["sprint"]]])
        elif sprint_field_kind == "select":
            run(base + ["--field-id", f["Sprint"]["id"], "--single-select-option-id", opt(f["Sprint"], f"Спринт {t['sprint']}")])
        if status:
            st = "Done" if t.get("done") else "Todo"
            run(base + ["--field-id", status["id"], "--single-select-option-id", opt(status, st)], check=False)
        if t.get("done"):
            run(base + ["--field-id", f["Actual"]["id"], "--number", str(t["est"])])
        print(f"  ✓ {t['id']} у Project ({s} – {d})")

    url = proj.get("url") or f"https://github.com/users/{powner}/projects/{pnum}"
    print(f"""
Готово. Project: {url}

Залишилось 2 хвилини руками (GitHub не дає створювати вигляди через API):
 1. Перший вигляд (Table) перейменуйте на «Backlog».
 2. «+ New view» → Board → назва «Board». Колонки = Status. Fields: Assignees, Estimate, Iteration, Labels.
 3. «+ New view» → Roadmap → назва «Roadmap (Гант)». ⚙ Date fields: Start → Start, Target → Due.
    Markers: Iteration. Zoom: Month. Group by: Assignees. Sort: Start.
    {"Режим scaled: 1 день на Roadmap = 1 година плану (дата 17.12 = година 0)." if a.date_mode == "scaled" else ""}
 4. (Необов'язково) Settings → Workflows: «Item closed» → Status Done увімкнено за замовчуванням.
""")


if __name__ == "__main__":
    main()
