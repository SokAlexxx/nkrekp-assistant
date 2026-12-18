# НКРЕКП-асистент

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
