# НКРЕКП-асистент

RAG-асистент по нормативці ринку електроенергії України (ліцензування НКРЕКП, правила ринку).
Курсовий проєкт «Управління IT-проєктами в області ШІ».

- `docs/` — blueprint архітектури (T3), Business Model Canvas (T15)
- `data/` — реєстр актів (T4): 23 акти е/е, газ — у беклозі
- `eval/` — 20 еталонних питань (T10) і прогін у NotebookLM (T11a)
- `tools/github-setup/` — скрипт, що створює Issues і GitHub Project (T1, T2)

Стек: Python, LlamaIndex, intfloat/multilingual-e5-small, Chroma, Claude API, Streamlit Community Cloud.
