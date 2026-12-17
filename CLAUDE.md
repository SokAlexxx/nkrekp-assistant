# НКРЕКП-асистент

RAG-асистент по нормативці НКРЕКП: відповідь лише за знайденими пунктами актів, з дослівною цитатою, номером пункту і датою редакції.

## Стек (не змінювати без запиту)
Python 3.11, requests + BeautifulSoup, LlamaIndex, Chroma (persistent, data/index/),
intfloat/multilingual-e5-small, Claude API, Streamlit. Залежності — requirements.txt.

## Структура
src/loader.py  src/chunker.py  src/index.py  src/rag.py  src/updates.py  app.py  eval/  tests/
data/registry/*.csv   — єдине джерело списку актів і їх класифікації; не хардкодити акти в коді
data/raw/             — кеш завантажених карток і текстів
data/redactions.csv   — журнал перевірок редакцій
data/index/           — індекс Chroma
docs/                 — зразки карток API, звіт про джерела даних

## Джерело даних
- НІКОЛИ не робити автоматичних запитів до zakon.rada.gov.ua (robots.txt забороняє, правила сайту — лише некомерційне використання).
- Тексти й картки — тільки через API відкритих даних ВРУ (деталі: docs/rada-opendata-check.md):
  - картка: https://data.rada.gov.ua/laws/card/{nreg}.json
  - текст:  https://data.rada.gov.ua/laws/show/{nreg}
  - список змінених документів: https://data.rada.gov.ua/laws/main/r.json
  - nreg = останній сегмент rada_url з реєстру (напр. v1468874-17).
- Заголовок User-Agent: OpenData. Один потік.
- Пауза між запитами: random.uniform(5, 7) с з 8:00 до 20:00 за Europe/Kyiv; в інший час ≥ 1,1 с (≤ 60 запитів/хв).
- Кеш у data/raw/ + If-Modified-Since. НЕ викликати /api/limits. Без проксі.
- На 403/429: пауза 60 с, ≤ 3 повтори, потім пропустити акт із записом у лог.
  HTML-сторінка «профілактичні роботи» замість JSON — це помилка, а не дані.
- Запасне джерело: LocalFileSource (data/raw/{id}.html, збережені вручну). Обидва джерела — реалізації інтерфейсу Source.
- В UI і у відповідях — обов'язкове посилання на джерело (умова використання відкритих даних).

## Дати редакцій (перевірено на реальних картках, docs/api-sample-card*.json)
- Дати в API — число YYYYMMDD; у коді та CSV — ISO 8601 (YYYY-MM-DD).
- Чинна редакція = datred верхнього рівня картки. Історія = datred у масиві history/hist. Дата прийняття = orgdat.
- Майбутня редакція = запис історії з datred або poddat пізніше за сьогодні.
- 30000101 = «дату набрання чинності не визначено»: future_redaction_date = null, future_redaction_undetermined = true. Ніколи не показувати 3000-01-01 як дату.
- Поле status не використовувати.
- Дата редакції — у метаданих кожного чанка і у відповіді асистента.

## Класифікація
- Лише з реєстру: пара (market, activity). Жодних значень е/е в коді.
- activity може мати кілька значень через "; ". activity="усі" — акт для всіх ролей свого ринку; market="усі" — для всіх ринків.

## Правила роботи
- Ключ API лише з ANTHROPIC_API_KEY / st.secrets. Ніколи не комітити .env.
- Кожна задача: окрема гілка tN-<назва>, тести в tests/ (без мережі, на зразках із docs/), PR з посиланням на Issue.
- Спершу план, потім код.

## Без згадок про ШІ-інструменти
- Не додавай у коміти, описи PR, код, коментарі чи документацію згадок про Claude, Anthropic чи генерацію ШІ: жодних Co-Authored-By, 'Generated with Claude Code', емодзі.
