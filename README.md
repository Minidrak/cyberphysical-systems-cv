# Cyberphysical Systems — CV Lab: Object Detection

Лабораторная работа по компьютерному зрению: обнаружение и распознавание объектов (задание на тройку). Модели семейства YOLOv11 (ultralytics) + самописный YOLO-like детектор.

## Задача

**Обнаружение средств индивидуальной защиты (СИЗ) на строительных площадках** — автоматический мониторинг ношения касок, жилетов, перчаток и других СИЗ для повышения безопасности труда.

### Датасет: Construction-PPE

| Параметр | Значение |
|---|---|
| Название | Construction-PPE (встроен в ultralytics) |
| Классы | 11: helmet, gloves, vest, boots, goggles, none, Person, no_helmet, no_goggle, no_gloves, no_boots |
| Train / Val / Test | 1132 / 143 / 141 изображений |
| Размер | ~178 MB |
| Формат | YOLO (автоскачивание) |
| Обоснование | Строительство — одна из самых опасных отраслей. По данным HSE UK, 51 из 123 смертельных травм на работе в 2023/24 произошли в строительстве. 42% строителей признаются, что не всегда соблюдают правила СИЗ. Автоматический мониторинг — реальная практическая задача. |

### Метрики качества

| Метрика | Обоснование |
|---|---|
| **mAP@0.5** | Основная метрика для object detection. Средняя точность при IoU=0.5. Стандарт для сравнения моделей. |
| **mAP@0.5:0.95** | Строгая COCO-метрика. Усредняет AP по IoU от 0.5 до 0.95. Оценивает точность локализации. |
| **Precision** | Доля верных обнаружений. Важна для минимизации ложных тревог (ложное нарушение = ненужная проверка). |
| **Recall** | Доля найденных объектов. Критична для безопасности (пропущенное нарушение = угроза жизни). |

## Структура проекта

```
cyberphysical-systems-cv/
├── README.md                          # Этот файл
├── requirements.txt                  # Зависимости
├── configs/
│   ├── baseline.yaml                  # Конфиг бейзлайна
│   └── improved.yaml                  # Конфиг улучшенного бейзлайна
├── notebooks/
│   ├── 01_dataset_exploration.ipynb   # EDA датасета
│   ├── 02_baseline.ipynb              # Бейзлайн: YOLOv11n/s/m
│   ├── 03_improved_baseline.ipynb     # Улучшенный бейзлайн
│   └── 04_custom_model.ipynb          # Самописный детектор
├── src/
│   ├── __init__.py
│   ├── data.py                        # CustomDataset, transforms, collate_fn, anchors
│   ├── custom_detector.py             # CustomDetector (PyTorch)
│   ├── losses.py                      # YOLO composite loss (CIoU + BCE)
│   ├── metrics.py                     # mAP, AP, Precision, Recall
│   ├── train_custom.py                # Training loop + validation
│   └── evaluate.py                    # Evaluation + visualization
```

## Установка и запуск

### Предварительные требования

- Python 3.9+
- CUDA-совместимый GPU (рекомендуется)
- Git

### Шаг 1: Клонирование репозитория

```bash
git clone https://github.com/<your-username>/cyberphysical-systems-cv.git
cd cyberphysical-systems-cv
```

### Шаг 2: Создание виртуального окружения

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Linux/macOS:
source venv/bin/activate
```

### Шаг 3: Установка зависимостей

```bash
pip install -r requirements.txt
```

> **Важно**: Если у вас GPU с CUDA, убедитесь что PyTorch установлен с CUDA поддержкой:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### Шаг 4: Запуск Jupyter

```bash
jupyter notebook
```

### Шаг 5: Запуск ноутбуков (по порядку)

1. **01_dataset_exploration.ipynb** — скачивает датасет и проводит EDA. Датасет скачивается автоматически через ultralytics (~178 MB).

2. **02_baseline.ipynb** — обучает YOLOv11n, YOLOv11s, YOLOv11m с дефолтными настройками (50 epochs). Результаты сохраняются в `runs/baseline/`.

3. **03_improved_baseline.ipynb** — тестирует 4 гипотезы улучшения, затем формирует финальный улучшенный бейзлайн. Результаты в `runs/improved/`.

4. **04_custom_model.ipynb** — обучает самописный CustomDetector, сравнивает с YOLOv11 baseline и improved.

### Ожидаемое время выполнения

| Notebook | GPU (RTX 3060+) | CPU |
|---|---|---|
| 01 | ~5 мин | ~15 мин |
| 02 | ~2 часа | ~12 часов |
| 03 | ~3 часа | ~18 часов |
| 04 | ~1.5 часа | ~8 часов |

## Описание этапов

### Этап 2: Бейзлайн

Обучены 3 модели YOLOv11 с дефолтными гиперпараметрами:

| Модель | Параметры | Epochs | imgsz | Batch |
|---|---|---|---|---|
| YOLOv11n | 2.6M | 50 | 640 | 16 |
| YOLOv11s | 9.4M | 50 | 640 | 16 |
| YOLOv11m | 20.1M | 50 | 640 | 16 |

### Этап 3: Улучшенный бейзлайн

Гипотезы и их проверка:

| Гипотеза | Суть | Ожидаемый эффект |
|---|---|---|
| H1: Аугментации | mixup=0.1, усиленные HSV, degrees=5 | Лучшая генерализация |
| H2: Cosine LR | cos_lr=True, lr0=0.002 | Плавная сходимость |
| H3: Больше эпох | 100 epochs, close_mosaic=20 | Более полное обучение |
| H4: Крупнее модель | YOLOv11l (25.3M) | Ёмкость модели |

Финальный улучшенный бейзлайн = комбинация подтверждённых гипотез.

### Этап 4: Самописный детектор

**CustomDetector** — YOLO-like one-stage детектор на чистом PyTorch:

- **Backbone**: CSP-блоки (3→16→32→64→128→256) + SPPF
- **Neck**: Упрощённый FPN (upsample + concat)
- **Heads**: 3 масштаба (P3/8, P4/16, P5/32), 3 anchors на каждый
- **Loss**: CIoU (bbox) + BCE (objectness) + BCE (classification)
- **NMS**: постобработка для фильтрации дублирующих детекций

В two-step процессе:
1. CustomDetector baseline → сравнение с YOLOv11 baseline (п.2)
2. CustomDetector improved (аугментации + больше эпох) → сравнение с improved YOLOv11 (п.3)

## Авторы

Лабораторная работа по дисциплине «Киберфизические системы», 4 курс, 8 семестр.
