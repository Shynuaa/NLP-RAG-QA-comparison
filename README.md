# Сравнение RAG и Zero-Shot подходов к снижению галлюцинаций в QA

Проект по NLP: сравнение Retrieval-Augmented Generation (RAG) и Zero-Shot подходов на датасете TriviaQA.

Доступ к outputs: https://drive.google.com/file/d/1upA8zXadZAOHFYzRiHKdmbjeEPoBaEM4/view?usp=sharing

## Описание проекта

Проект исследует эффективность двух подходов к генерации ответов на вопросы:

| Подход | Описание |
|--------|----------|
| **Zero-Shot** | Прямой запрос к языковой модели без дополнительного контекста |
| **RAG** | Запрос с использованием релевантного контекста из базы знаний |

### Идея проекта

Современные большие языковые модели (LLM) склонны к **галлюцинациям** — генерации неверной информации. RAG подход решает эту проблему путём:
1. Поиска релевантных документов по векторному сходству
2. Добавления найденного контекста к промпту
3. Генерации ответа на основе контекста

### Датасет

**TriviaQA** (`mandarjoshi/trivia_qa`, вариант `rc`):
- ~138,000 вопросов в train
- ~17,944 вопросов в validation  
- ~17,210 вопросов в test
- Каждый вопрос сопровождается Wiki-контекстом и search results

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Запуск ноутбука

```bash
jupyter rag_qa_comparison.ipynb
```

### 3. Выполнять ячейки последовательно

**Важно:** Для загрузки модели требуется ~8GB GPU памяти и 5-10 минут на первую загрузку.

## Метрики оценки

### Exact Match (EM)
```python
EM = 1 если нормализованный ответ точно совпадает с ground truth
```

### Token F1 Score
```python
F1 = 2 * (precision * recall) / (precision + recall)
```
где precision/recall основаны на общих токенах между ответом и ground truth.

## Методология

### Архитектура решения

```
┌─────────────────────────────────────────────────────────────┐
│                    RAG Pipeline                             │
├─────────────────────────────────────────────────────────────┤
│  1. Data Loading (TriviaQA)                                 │
│  2. Passage Extraction (wiki_context, search_context)       │
│  3. Text Chunking (chunk_size=150, overlap=30)              │
│  4. Embedding Computation (all-MiniLM-L6-v2)                │
│  5. FAISS Index Building (IndexFlatIP)                      │
│  6. Retrieval (top_k=1,3,5)                                 │
│  7. Answer Generation (Mistral-7B-Instruct-v0.2)            │
│  8. Evaluation (EM, F1)                                     │
└─────────────────────────────────────────────────────────────┘
```

### Модель

| Параметр | Значение |
|----------|----------|
| Модель | `mistralai/Mistral-7B-Instruct-v0.2` |
| Квантование | 4-bit (BitsAndBytesConfig) |
| Max new tokens | 10 |
| Temperature | 0.1 |
| Prompt template | `[INST]...[/INST]` |

### Промпты

**Zero-Shot:**
```
[INST] Give a one or two word answer only. No sentences, no explanation.
Question: {question}
Answer (one or two words only): [/INST]
```

**RAG:**
```
[INST] Give a one or two word answer only. No sentences, no explanation.
Use ONLY the context below. If not found, say "unknown".

Context:
{context_chunks}

Question: {question}
Answer (one or two words only): [/INST]
```

## Эксперименты

### 1. Сравнение подходов (50 примеров)
```python
compare_approaches(val_df, n_samples=50)
```

Сравнение Zero-Shot и RAG (top_k=3) по метрикам EM и F1.

### 2. Влияние top_k
```python
experiment_top_k(val_df, top_k_values=[1, 3, 5], n_samples=50)
```

Исследование зависимости качества от количества retrieved документов.

### 3. Анализ ошибок

Категоризация ошибок:
- **RAG исправил** — Zero-Shot ошибся, RAG ответил верно
- **Zero-Shot лучше** — RAG добавил шум и ухудшил ответ
- **Оба ошиблись** — ни один подход не справился

## Структура проекта

```
NLP_31_03_Project/
├── README.md                      # Этот файл
├── requirements.txt               # Зависимости Python
└── rag_qa_comparison.ipynb        # Основной ноутбук со всем кодом
```

## Требования

- Python 3.10+
- GPU с 8+ GB VRAM (рекомендуется)
- ~10 GB свободного места для кэша моделей

### Основные зависимости
```
transformers>=4.35.0
torch>=2.0.0
bitsandbytes>=0.46.1
datasets>=2.0.0
sentence-transformers>=2.2.0
faiss-cpu>=1.7.4
pandas>=2.0.0
```

## Ключевые функции ноутбука

| Блок | Описание |
|------|----------|
| 1-2 | Установка зависимостей, импорт библиотек |
| 3 | Загрузка TriviaQA датасета |
| 4 | Функции оценки (get_answer, normalize_answer, exact_match, token_f1) |
| 5 | Загрузка Mistral-7B модели |
| 6 | Функции ask_zero_shot и ask_with_rag |
| 7 | Извлечение пассажей и чанкирование и построение FAISS индекса |
| 8 | Функция retrieve для поиска |
| 8 | Сравнение подходов (compare_approaches) |
| 9 | Эксперимент с top_k |
| 10 | Анализ ошибок |

## Источники

- [TriviaQA Dataset](https://huggingface.co/datasets/mandarjoshi/trivia_qa)
- [Mistral-7B Model](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
- [FAISS Documentation](https://faiss.ai/)
- [Sentence Transformers](https://www.sbert.net/)

## Команда проекта

Студенты группы МПИ-25-1:
Шевченко Г.В., Харлашкина А.В., Зейналов Умуд
