# НКРЕКП-асистент


**Застосунок:** https://nkrekp-assistant-epy9xdlgxuqqqfbg5uc9dm.streamlit.app/
RAG-асистент по нормативці ринку електроенергії України (ліцензування НКРЕКП, правила ринку).
Курсовий проєкт «Управління IT-проєктами в області ШІ».

- `src/` — завантажувач актів через API відкритих даних ВРУ (T5), структурний чанкер (T6), індекс Chroma (T7),
  відповідь з перевіреними цитатами `src/rag.py` (T8), допоміжні функції чату `src/ui.py` (T9)
- `app.py` — Streamlit-чат: роль з реєстру, відповідь, цитати ✓/✗ з посиланням на пункт, дата редакції й перевірки (T9)
- `prompts/system.md` — базовий системний промпт асистента
- `docs/` — blueprint архітектури (T3), Business Model Canvas (T15), перевірка джерел даних, зразки карток API
- `data/registry/` — реєстр актів (T4): 23 акти е/е, газ — у беклозі; `data/redactions.csv` — журнал перевірок редакцій
- `eval/` — 20 еталонних питань (T10) і прогін у NotebookLM (T11a)
- `tools/github-setup/` — скрипт, що створює Issues і GitHub Project (T1, T2)

Стек: Python, LlamaIndex, intfloat/multilingual-e5-small, Chroma, Claude API, Streamlit Community Cloud.

Джерело текстів: Портал відкритих даних Верховної Ради України, https://data.rada.gov.ua (умови: обов'язкове посилання на джерело).

Запуск:

```
pip install -r requirements.txt
python -m src.loader --group sprint1
python -m src.chunker --group sprint1
python -m src.index --rebuild
python -m src.updates --changes --dry-run   # що оновив би список змін Ради (r.json)
python -m pytest
```

Відповідь асистента з консолі (ключ `ANTHROPIC_API_KEY` — лише у файлі `.env`, він не комітиться):

```
python -m src.rag "Які документи подаються разом із заявою на ліцензію трейдера?" --role трейдер
```

Чат (локально ключ береться з `.env`, на Streamlit Community Cloud — з Secrets, `ANTHROPIC_API_KEY = "..."`):

```
streamlit run app.py
```

## Deploy

Streamlit Community Cloud, застосунок `app.py`.

- **Гілка:** `main` — після злиття PR T8 → T9 → T14a / T6b / T19 (#36, #37, #38, #41, #42).
  Для пробного запуску до злиття можна взяти гілку `t19-deploy`: у ній є всі чанки, але журнал
  редакцій без актів спринту 2, тому для них не буде дати перевірки.
- **Main file path:** `app.py`. **Python:** 3.11 (Advanced settings).
- **Secrets** (Advanced settings → Secrets, формат TOML):

  ```toml
  ANTHROPIC_API_KEY = "sk-ant-..."
  ```

  Інших секретів не потрібно. Локально ключ береться лише з `.env`; файл `.streamlit/secrets.toml` у `.gitignore`.
- **Акти в індексі застосунку:** типово лише `mvp_group=sprint1` (12 актів ліцензування). Рішення PM від 18.12.2026:
  на всіх 23 актах Recall@5 падає з 72% до 44% (`docs/t6b-acts-report.md`), а індекс будується 16+ хв.
  Змінна оточення `INDEX_GROUPS` (`sprint1,sprint2` або `all`) вмикає більше актів, коли пошук буде покращено.
- **Перший старт:** встановлення залежностей (torch CPU через `--find-links`, працює і з uv, і з pip),
  завантаження моделі `intfloat/multilingual-e5-small` з Hugging Face і побудова індексу Chroma
  з `data/chunks/*.jsonl` — спінер «Будую індекс…». Наступні перезапуски скрипта беруть індекс з кешу;
  після перезавантаження контейнера (сон застосунку, redeploy) індекс будується заново.
  Якщо змінились чанки (нічна перевірка редакцій комітить `data/chunks/`), індекс перебудовується сам.
- **Перевірка:** поставити 2–3 питання з `eval/gold_questions.csv` з відповідною роллю; під відповіддю мають бути
  цитати з ✓, дата редакції й перевірки, атрибуція джерела.
