# 🌠 NASA Meteorite Landings — Классификация через FT-Transformer

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-1.x-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
</p>

<p align="center">
  Полный end-to-end пайплайн: разведочный анализ → очистка и инженерия признаков → обучение <strong>Feature Tokenization Transformer</strong> для классификации метеоритов на 4 суперкласса.
</p>

---

## Содержание

- [Датасет](#датасет)
- [Пайплайн проекта](#пайплайн-проекта)
- [Архитектура: FT-Transformer](#архитектура-ft-transformer)
- [Результаты](#результаты)
- [Структура файлов](#структура-файлов)
- [Быстрый старт](#быстрый-старт)
- [Описание ноутбуков](#описание-ноутбуков)
- [Ключевые выводы](#ключевые-выводы)

---

## Датасет

**Источник:** [NASA Open Data — Meteorite Landings](https://data.nasa.gov/Space-Science/Meteorite-Landings/gh4g-9sfh)  
**Файл:** `Meteorite_Landings.csv` — 45 716 записей, 10 колонок

| Колонка | Тип | Описание |
|---------|-----|----------|
| `name` | str | Официальное название метеорита |
| `recclass` | str | Минералогическая классификация (450+ уникальных значений) |
| `mass (g)` | float | Масса в граммах |
| `fall` | str | `Fell` — наблюдаемое падение, `Found` — случайная находка |
| `year` | float | Год обнаружения / падения |
| `reclat` / `reclong` | float | Координаты места находки |

---

## Пайплайн проекта

```mermaid
flowchart LR
    A([CSV\n45 716 строк]) --> B[EDA\nmeteor_eda.ipynb]
    B --> C[Подготовка данных\ndata_prep.ipynb]
    C --> D[Обучение\nft_transformer.ipynb]
    D --> E[Оценка\nevaluate.ipynb]

    subgraph Cleaning ["🧹 Очистка  45 716 → 25 132"]
        C1["Удалить superclass = Other"] --> C2
        C2["Удалить NaN в mass/year/lat/lon"] --> C3
        C3["Фильтр года: 1800–2023"] --> C4
        C4["Удалить lat=0 и lon=0"] --> C5
        C5["Выбросы по IQR\n(внутри каждого суперкласса)"]
    end

    subgraph Features ["⚙️ Инженерия признаков"]
        F1["log_mass = log1p(mass)"]
        F2["abs_lat = |reclat|"]
        F3["hemisphere · fell_binary · decade"]
    end

    C --> Cleaning
    Cleaning --> Features
    Features --> D
```

### Воронка очистки

| Шаг | Правило | Удалено | Осталось |
|-----|---------|--------:|---------:|
| Исходные данные | — | — | 45 716 |
| Удаление класса *Other* | `superclass != 'Other'` | 3 549 | 42 167 |
| Удаление пропусков | `mass`, `year`, `lat`, `lon` | 6 841 | 35 326 |
| Диапазон года | `1800 ≤ year ≤ 2023` | 34 | 35 292 |
| Нулевые координаты | `lat=0 AND lon=0` | 5 483 | 29 809 |
| Выбросы по IQR | `1.5 × IQR` внутри суперкласса | 4 677 | **25 132** |

---

## Архитектура: FT-Transformer

> На основе статьи *«Revisiting Deep Learning Models for Tabular Data»* (Gorishniy et al., 2021).  
> Каждый числовой признак независимо проецируется в пространство эмбеддингов, после чего обрабатывается стандартным Transformer-энкодером.

```
Входной вектор x  (B, 8)
    │
    │  FeatureTokenizer: 8 × Linear(1 → 64)
    │  (каждый признак — свой независимый слой)
    ▼
Токены признаков  (B, 8, 64)
    │
    │  prepend CLS-токен  →  (B, 9, 64)
    ▼
┌─────────────────────────────────────────┐
│  TransformerEncoder  × 3 слоя           │
│  ┌───────────────────────────────────┐  │
│  │  MultiheadAttention (4 головы)    │  │
│  │  d_model=64  dim_ff=128           │  │
│  │  dropout=0.1                      │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
    │
    │  Выход CLS-токена  (B, 64)
    ▼
Классификационная голова:
  LayerNorm(64) → Linear(64→32) → ReLU → Dropout(0.1) → Linear(32→4)
    │
    ▼
Логиты  (B, 4)
```

| Гиперпараметр | Значение |
|--------------|----------|
| `n_features` | 8 |
| `d_model` | 64 |
| `nhead` | 4 |
| `num_layers` | 3 |
| `dim_feedforward` | 128 |
| `dropout` | 0.1 |
| Всего параметров | **103 844** |

**Настройки обучения**

| Параметр | Значение |
|----------|----------|
| Функция потерь | `CrossEntropyLoss` с `class_weight='balanced'` |
| Оптимизатор | `Adam`, lr=1e-3, weight_decay=1e-4 |
| Планировщик | `ReduceLROnPlateau` (patience=10, factor=0.5) |
| Эпохи | 150 |
| Размер батча | 64 |
| Лучший чекпоинт | `best_model.pt` (сохраняется по val accuracy) |

---

## Результаты

### Общие метрики

| Метрика | Значение |
|---------|--------:|
| **Test Accuracy** | **89.32%** |
| Лучшая эпоха | 13 |
| Train accuracy (лучшие веса) | 89.52% |

### Отчёт по классам

| Класс | Precision | Recall | F1-score | Support |
|-------|----------:|-------:|---------:|--------:|
| Achondrite | 0.173 | 0.173 | 0.173 | 162 |
| **Chondrite** | **0.966** | **0.924** | **0.945** | 4 678 |
| Iron | 0.861 | 0.872 | 0.866 | 156 |
| Stony-iron | 0.025 | 0.194 | 0.045 | 31 |
| *macro avg* | 0.506 | 0.540 | 0.507 | — |
| *weighted avg* | 0.932 | 0.893 | 0.912 | — |

### Веса классов (balanced)

```
Achondrite  ×  6.17
Iron        ×  6.43
Stony-iron  × 33.06
Chondrite   ×  0.27
```

### Графики

| Кривые обучения | Матрица ошибок |
|:-:|:-:|
| ![training](training_curves.png) | ![cm](confusion_matrix.png) |

| ROC-кривые | Attention-карта (слой 1) |
|:-:|:-:|
| ![roc](roc_curves.png) | ![attn](attention_heatmap.png) |

---

## Структура файлов

```
NASA Meteorite Landings/
│
├── 📓 Ноутбуки
│   ├── meteorite_eda.ipynb      # EDA: shape, dtypes, пропуски, топ-классы,
│   │                            #      создание superclass, 6 графиков
│   ├── data_prep.ipynb          # Очистка, инженерия признаков, разбивка,
│   │                            #         StandardScaler, сохранение артефактов
│   ├── ft_transformer.ipynb     # Определение модели, цикл обучения, кривые
│   └── evaluate.ipynb           # Предсказания, метрики, CM, attention, ROC
│
├── 📊 EDA-графики
│   └── plots/
│       ├── 01_superclass_bar.png
│       ├── 02_mass_histogram.png
│       ├── 03_year_histogram.png
│       ├── 04_fell_scatter.png
│       ├── 05_mass_boxplot.png
│       └── 06_correlation_matrix.png
│
├── 🗂️ Подготовленные данные
│   └── prepared/
│       ├── X_train.npy          # (20 105, 8)  float32
│       ├── X_test.npy           # (5 027,  8)  float32
│       ├── y_train.npy          # (20 105,)    int64
│       ├── y_test.npy           # (5 027,)     int64
│       ├── scaler.pkl           # sklearn StandardScaler
│       └── label_encoder.pkl    # sklearn LabelEncoder
│
├── 🤖 Модель
│   └── best_model.pt            # Лучший чекпоинт (val_acc = 89.32%, эпоха 13)
│
├── 📈 Графики результатов
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── attention_heatmap.png
│   └── roc_curves.png
│
└── Meteorite_Landings.csv       # Исходный датасет (45 716 строк)
```

---

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn jupyter
```

### 2. Запуск ноутбуков по порядку

```bash
jupyter notebook
```

| Шаг | Ноутбук | Результат |
|-----|---------|-----------|
| 1 | `meteorite_eda.ipynb` | EDA-графики в `plots/` |
| 2 | `data_prep.ipynb` | Артефакты в `prepared/` |
| 3 | `ft_transformer.ipynb` | `best_model.pt`, `training_curves.png` |
| 4 | `evaluate.ipynb` | Метрики + 3 результирующих графика |

### 3. Загрузка обученной модели (инференс)

```python
import torch, pickle
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

class FTTransformer(nn.Module):
    def __init__(self, n_features, d_model, nhead, num_layers,
                 num_classes, dim_ff=128, dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.feature_tokenizers = nn.ModuleList(
            [nn.Linear(1, d_model) for _ in range(n_features)]
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_ff, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 32),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, num_classes)
        )

    def forward(self, x):
        B = x.size(0)
        tokens = torch.stack(
            [self.feature_tokenizers[i](x[:, i:i+1]) for i in range(self.n_features)],
            dim=1
        )
        tokens = torch.cat([self.cls_token.expand(B, -1, -1), tokens], dim=1)
        return self.classifier(self.transformer(tokens)[:, 0, :])


# Загрузка модели
model = FTTransformer(n_features=8, d_model=64, nhead=4, num_layers=3, num_classes=4)
model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
model.eval()

# Загрузка скейлера и энкодера
with open("prepared/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("prepared/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Признаки: [log_mass, year, reclat, reclong, abs_lat, hemisphere, fell_binary, decade]
sample = scaler.transform([[10.82, 1980, 39.9, 32.5, 39.9, 1, 0, 1980]])
x = torch.tensor(sample, dtype=torch.float32)

with torch.no_grad():
    proba = F.softmax(model(x), dim=1).numpy()[0]

print(dict(zip(le.classes_, proba.round(3))))
# → {'Achondrite': 0.012, 'Chondrite': 0.951, 'Iron': 0.029, 'Stony-iron': 0.008}
```

---

## Описание ноутбуков

### `meteorite_eda.ipynb` — Разведочный анализ данных

- Обзор датасета: shape, dtypes, `info()`, `describe()`
- Пропущенные значения по каждой колонке
- Топ-20 наиболее частых значений `recclass`
- **Создание колонки `superclass`** — правиловое отображение 450+ классов в 4 группы:

  | superclass | Правило |
  |------------|---------|
  | Chondrite | `recclass` содержит `L`, `H`, `LL`, `CI/CM/CO/CV/CK/CR/CH/CB` или начинается с `Chondrite` |
  | Iron | содержит `Iron` |
  | Stony-iron | содержит `Pallasite` или `Mesosiderite` |
  | Achondrite | содержит `Howardite`, `Eucrite`, `Diogenite`, `Ureilite`, `Aubrite`, `Angrite`, `Lunar`, `Martian`, `SNC` |
  | Other | всё остальное → **удаляется перед обучением** |

- 6 EDA-графиков сохраняются в `plots/`

### `data_prep.ipynb` — Подготовка данных

- Полный пайплайн очистки (см. [воронку](#воронка-очистки) выше)
- Инженерия признаков: `log_mass`, `abs_lat`, `hemisphere`, `fell_binary`, `decade`
- `StandardScaler` обучается только на трейне, применяется к обоим сплитам
- Стратифицированное разбиение 80/20, все артефакты сохраняются в `prepared/`

### `ft_transformer.ipynb` — Обучение

- Реализация FT-Transformer на чистом PyTorch
- `CrossEntropyLoss` с балансированными весами классов — компенсирует 93% доминирование Chondrite
- Логирование каждые 10 эпох; лучший чекпоинт сохраняется по val accuracy
- Кривые обучения (loss + accuracy) сохраняются как `training_curves.png`

### `evaluate.ipynb` — Оценка качества

- Инференс на полном тестовом сете (батч=256, без градиентов)
- `classification_report` с precision / recall / F1 по каждому классу
- Нормализованная матрица ошибок (`normalize='true'` → recall по классам)
- **Attention-карта**: monkey-patch первого слоя с `need_weights=True`, усреднение по 4 головам × 200 примеров
- Per-class ROC-кривые (One-vs-Rest) с AUC-оценками

---

## Ключевые выводы

**Дисбаланс классов — главная проблема.**  
Хондриты составляют 93.1% очищенного датасета; IQR-фильтрация дополнительно сократила Achondrite (811 примеров в трейне) и Stony-iron (121 пример). Балансированные веса классов частично компенсировали это, однако миноритарные классы по-прежнему остаются сложными:

- **Chondrite** — отличный результат (F1 = 0.945, AUC ≈ 1.0)
- **Iron** — хороший результат (F1 = 0.866): модель опирается на характерный профиль массы
- **Achondrite** — F1 = 0.173; перепутывается с Chondrite из-за перекрывающихся распределений признаков
- **Stony-iron** — F1 = 0.045; всего 31 тестовый пример — практически невозможно обучить при таком объёме данных

**Что показывает attention-карта.**  
В первом слое токены `log_mass`, `reclat` и `year` получают наибольшее внимание от CLS-токена — это подтверждает, что масса и географическое положение являются наиболее дискриминирующими признаками для предсказания суперкласса.

**Предложения по улучшению**

| Идея | Ожидаемый эффект |
|------|-----------------|
| SMOTE / оверсэмплинг для Achondrite и Stony-iron | Высокий — прямо устраняет дисбаланс классов |
| Увеличить множитель `class_weight` для Stony-iron | Средний — более сильный градиентный сигнал |
| Добавить категориальный признак `fall` как отдельный токен | Низкий–средний |
| Более глубокая модель (num_layers=6, d_model=128) | Низкий при данном объёме данных — риск переобучения |
| Полуконтролируемое обучение с использованием строк `nametype='Relict'` | Средний |
