# H&M Fashion Recommender

## English

### What This Project Is

This is a portfolio-ready ML project for Data Analyst / Junior+ / Middle ML roles. It builds an end-to-end e-commerce recommendation system using the H&M Personalized Fashion Recommendations dataset from Kaggle.

The project answers a realistic business question:

```text
Which products should we recommend to each customer to increase repeat purchases?
```

### Why It Fits a Resume

This project is useful for a resume because it combines analytics, machine learning, and production-style engineering:

- EDA for customer behavior, product demand, and sales concentration
- time-based train/validation split, which is closer to real recommendation tasks
- popularity baseline to compare ML against a simple business rule
- GPU-enabled two-tower recommender in PyTorch
- ranking metrics: Recall@K and MAP@K
- customer-level recommendation export
- clean project structure, tests, configs, reports, and reproducible commands

### Dataset

Main dataset:

```text
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
```

This project needs the full CSV dataset:

- `transactions_train.csv`
- `articles.csv`
- `customers.csv`

The full image archive is optional. It is large and not required for the current recommender, because this version uses collaborative filtering from transactions. Images become useful later if you add a visual similarity model or multimodal recommender.

### Project Structure

```text
hm-fashion-recommender/
  configs/
    default.yaml
    smoke.yaml
  data/
    raw/
    processed/
  models/
  reports/
  scripts/
    download_kaggle_csv.py
  src/hm_recommender/
    baseline.py
    data.py
    eda.py
    metrics.py
    model.py
    recommend.py
    sample_data.py
    train.py
    utils.py
  tests/
```

### Quick Start

One-click training in VS Code:

```text
Terminal -> Run Task -> Train H&M Recommender (GPU)
```

PowerShell one-command training:

```powershell
cd E:\vs\script
.\scripts\train-hm.ps1
```

From workspace root:

```powershell
cd E:\vs\script\projects\hm-fashion-recommender
..\..\tools\python\3.12-portable\python.exe -m pip install -r requirements.txt
..\..\tools\python\3.12-portable\python.exe -m pip install --no-build-isolation -e .
```

Create a small demo dataset:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.sample_data --output data/raw
```

Run EDA:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.eda --config configs/smoke.yaml
```

Evaluate popularity baseline:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.baseline --config configs/smoke.yaml
```

Train the GPU recommender:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.train --config configs/smoke.yaml
```

Generate recommendations:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.recommend --checkpoint models/best_model.pt --customer-id C0001 --top-k 12
```

### Download Kaggle Data

Do not commit Kaggle tokens. Keep credentials outside the repository.

Install Kaggle CLI:

```powershell
..\..\tools\python\3.12-portable\python.exe -m pip install kaggle
```

Authenticate locally. Recommended:

```powershell
..\..\tools\python\3.12-portable\python.exe -m kaggle auth login
```

Alternative token mode:

```powershell
$env:KAGGLE_API_TOKEN="paste_token_here"
```

You also need to open the Kaggle competition page in a browser and accept the competition rules before downloading.

Download the full CSV dataset:

```powershell
..\..\tools\python\3.12-portable\python.exe scripts\download_kaggle_csv.py
```

Download CSV files plus the optional image archive:

```powershell
..\..\tools\python\3.12-portable\python.exe scripts\download_kaggle_csv.py --include-images
```

### GPU Check

During training you should see:

```text
Training device: cuda: NVIDIA GeForce RTX 5070 Ti
```

You can also monitor GPU load:

```powershell
nvidia-smi -l 1
```

### Resume Bullets

- Built a GPU-enabled two-tower recommendation system for e-commerce personalization using PyTorch.
- Implemented time-based validation, negative sampling, popularity baseline, Recall@K/MAP@K metrics, and customer-level recommendation export.
- Produced analyst-friendly EDA reports covering repeat purchase behavior, product demand concentration, and customer activity segments.

---

## Русский

### Что Это За Проект

Это ML-проект для портфолио на позиции Data Analyst / Junior+ / Middle ML. Он строит рекомендательную систему для e-commerce на основе датасета H&M Personalized Fashion Recommendations с Kaggle.

Бизнес-вопрос проекта:

```text
Какие товары рекомендовать каждому клиенту, чтобы увеличить повторные покупки?
```

### Зачем Он Нужен Для Резюме

Проект хорошо смотрится в резюме, потому что показывает не только модель, но и полный рабочий процесс:

- аналитика поведения клиентов и популярности товаров
- временное разделение train/validation, как в реальных рекомендательных системах
- простой baseline по популярности товаров
- GPU-модель two-tower recommender на PyTorch
- метрики ранжирования: Recall@K и MAP@K
- генерация рекомендаций для конкретного клиента
- чистая структура проекта, тесты, конфиги и отчеты

### Датасет

Основной датасет:

```text
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
```

Для проекта нужен полный CSV-набор:

- `transactions_train.csv`
- `articles.csv`
- `customers.csv`

Архив с картинками необязателен. Он большой и не нужен для первой версии рекомендательной системы, потому что модель учится на истории покупок. Картинки можно добавить позже для visual similarity или multimodal recommender.

### Быстрый Запуск

Запуск одной кнопкой в VS Code:

```text
Terminal -> Run Task -> Train H&M Recommender (GPU)
```

Запуск одной командой из PowerShell:

```powershell
cd E:\vs\script
.\scripts\train-hm.ps1
```

Из корня workspace:

```powershell
cd E:\vs\script\projects\hm-fashion-recommender
..\..\tools\python\3.12-portable\python.exe -m pip install -r requirements.txt
..\..\tools\python\3.12-portable\python.exe -m pip install --no-build-isolation -e .
```

Создать маленький demo dataset:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.sample_data --output data/raw
```

Запустить EDA:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.eda --config configs/smoke.yaml
```

Проверить baseline по популярности:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.baseline --config configs/smoke.yaml
```

Обучить GPU-рекомендательную модель:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.train --config configs/smoke.yaml
```

Получить рекомендации:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.recommend --checkpoint models/best_model.pt --customer-id C0001 --top-k 12
```

### Как Скачать Данные

Kaggle-токены нельзя коммитить в Git. Храни их вне проекта.

Установить Kaggle CLI:

```powershell
..\..\tools\python\3.12-portable\python.exe -m pip install kaggle
```

Авторизоваться локально. Рекомендуемый вариант:

```powershell
..\..\tools\python\3.12-portable\python.exe -m kaggle auth login
```

Альтернатива через токен:

```powershell
$env:KAGGLE_API_TOKEN="paste_token_here"
```

Еще нужно открыть страницу соревнования на Kaggle в браузере и принять правила, иначе скачивание может быть заблокировано.

Скачать полный CSV-набор:

```powershell
..\..\tools\python\3.12-portable\python.exe scripts\download_kaggle_csv.py
```

Скачать CSV и необязательный архив с картинками:

```powershell
..\..\tools\python\3.12-portable\python.exe scripts\download_kaggle_csv.py --include-images
```

### Как Понять, Что Используется Видеокарта

Во время обучения должна появиться строка:

```text
Training device: cuda: NVIDIA GeForce RTX 5070 Ti
```

Параллельно можно смотреть загрузку:

```powershell
nvidia-smi -l 1
```
