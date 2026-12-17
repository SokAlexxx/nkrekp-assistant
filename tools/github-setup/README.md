# GitHub Project для НКРЕКП-асистента (T1 + T2)

Файли:
- `tasks.json` — 7 епіків, 2 спринти, 20 задач з плану (оцінки, A/B, залежності, критерії прийняття, години з Ганта).
- `setup_project.py` — створює мітки, мілстоуни, 20 Issues із залежностями, Project з полями
  Estimate / Actual / Iteration / Start / Due / Priority і заповнює їх. T4 закривається як Done.

Запуск (Python 3 + gh CLI):

```
gh auth login
gh auth refresh -s project
python setup_project.py --repo OWNER/REPO --partner ANDRII_LOGIN --dry-run
python setup_project.py --repo OWNER/REPO --partner ANDRII_LOGIN
```

Опції: `--clean-footers` (прибрати службовий підпис з описів Issues/PR), `--create-repo` (створити приватний репо), `--date-mode scaled|real`, `--start-date 2026-12-17`.
Повторний запуск нічого не дублює. Board і Roadmap — 2 хвилини руками, інструкція в кінці виводу.
