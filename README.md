# Проектный практикум: распознавание болезней растений

Тема: сравнительный анализ моделей машинного обучения для классификации болезней растений по изображениям листьев.

Датасет и pt файлы убраны т.к. слишком большие.
Датасет:https://www.kaggle.com/datasets/emmarex/plantdisease?resource=download

## 1. Структура проекта

```text
project_practicum_cv/
├── data/raw/PlantVillage/      # датасет, каждая папка = отдельный класс
├── configs/                    # YAML-конфиги для CNN-экспериментов
├── notebooks/                  # место для EDA-ноутбуков
├── results/                    # метрики и графики
├── scripts/                    # вспомогательные скрипты
├── src/                        # исходный код
├── requirements.txt
└── run_project.py              # запуск воспроизводимого CPU-пайплайна одной командой
```

## 2. Подготовка окружения

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Куда положить датасет

Ожидается структура ImageFolder:

```text
data/raw/PlantVillage/
  Pepper__bell___Bacterial_spot/
  Pepper__bell___healthy/
  Potato___Early_blight/
  ...
```

## 4. Запуск одной командой


```bash
python run_project.py
```

Команда обучает 5 CPU-baseline моделей на признаках HOG + RGB-статистиках и создает:

- `results/metrics.json`
- `results/metrics.csv`
- `results/figures/class_distribution.png`
- `results/figures/model_comparison_f1.png`
- `results/figures/model_comparison_accuracy.png`
- `results/figures/confusion_matrix_best.png`

Можно изменить параметры:

```bash
python run_project.py --data_dir data/raw/PlantVillage --max_per_class 180 --image_size 48 --seed 42
```

## 5. CNN-эксперименты на PyTorch

Для расширенного запуска на GPU предусмотрены скрипты:

```bash
python run_all_experiments.py --experiments configs/experiments_to_run.yaml
```

Проверочный запуск без реального датасета:

```bash
python run_all_experiments.py --smoke_test
```

CNN-код находится в `src/train.py`, `src/models/model_factory.py`, `src/training/loops.py` и `src/data/datasets.py`.
