# H&M Fashion Recommender

## Overview

GPU-ready recommendation system for fashion e-commerce using the H&M Personalized Fashion Recommendations dataset. The project implements a retrieval-style recommender over implicit purchase feedback and includes data validation, baseline evaluation, modern in-batch negative training, ranking metrics, and inference for a single customer.

## Problem

Given historical transactions, rank candidate articles for each customer and evaluate whether future purchases appear in the top-K recommendation list.

## Dataset

Source:

```text
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
```

Required files:

```text
data/raw/transactions_train.csv
data/raw/articles.csv
data/raw/customers.csv
```

Raw data is ignored by Git. The image archive is optional and not used by the current collaborative filtering pipeline.

## Method

The model is a two-tower neural recommender:

```text
customer_id -> customer embedding
article_id + article metadata -> article tower embedding
score       -> dot(customer_embedding, article_embedding) + bias terms
```

Implementation:

```text
src/hm_recommender/model.py
```

Training uses positive purchase events with in-batch negatives and a softmax retrieval objective. The article tower combines item-id embeddings with catalog metadata such as product type, product group, color, section, department, and garment group. Validation is time-based to avoid future-data leakage. Final ranking blends neural retrieval scores with recent popularity to capture fashion trend dynamics.

## Metrics

The main ranking metrics are:

```text
Recall@K
MAP@K
```

Training writes the full metric history to:

```text
reports/full/two_tower_metrics.json
```

The report includes the model name, best epoch, configured epochs, train/validation interaction counts, Recall@K, MAP@K, and per-epoch history.

## Project Structure

```text
hm-fashion-recommender/
  configs/
    smoke.yaml
    default.yaml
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

## Setup

```powershell
cd E:\vs\script\projects\hm-fashion-recommender
..\..\tools\python\3.12-portable\python.exe -m pip install -r requirements.txt
..\..\tools\python\3.12-portable\python.exe -m pip install --no-build-isolation -e .
```

## Training

Fast smoke run from the workspace root:

```powershell
cd E:\vs\script
.\scripts\train-hm.ps1
```

Full dataset run:

```powershell
cd E:\vs\script
.\scripts\train-hm.ps1 -Mode default
```

VS Code task:

```text
Terminal -> Run Task -> Train H&M Recommender (GPU)
```

## Manual Commands

EDA:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.eda --config configs/default.yaml
```

Popularity baseline:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.baseline --config configs/default.yaml
```

Model training:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.train --config configs/default.yaml
```

Inference:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.recommend --checkpoint models/full/best_model.pt --customer-id <customer_id> --top-k 12
```

## Outputs

```text
models/full/best_model.pt
reports/full/eda_summary.json
reports/full/top_products.csv
reports/full/popularity_baseline.json
reports/full/two_tower_metrics.json
```

## GPU Monitoring

Training prints the selected device:

```text
Training device: cuda: NVIDIA GeForce RTX 5070 Ti
```

Monitor GPU utilization:

```powershell
nvidia-smi -l 1
```

## Tests

```powershell
..\..\tools\python\3.12-portable\python.exe -m pytest
```

---

## Русский

## Обзор

GPU-ready рекомендательная система для fashion e-commerce на датасете H&M Personalized Fashion Recommendations. Проект реализует retrieval recommender на implicit feedback из истории покупок и включает проверку данных, baseline, современное обучение с in-batch negatives, ranking-метрики и инференс для одного клиента.

## Задача

По историческим транзакциям построить ранжированный список товаров для клиента и проверить, попадают ли будущие покупки в top-K рекомендаций.

## Датасет

Источник:

```text
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
```

Нужные файлы:

```text
data/raw/transactions_train.csv
data/raw/articles.csv
data/raw/customers.csv
```

Raw-данные игнорируются Git. Архив с изображениями необязателен и в текущем collaborative filtering пайплайне не используется.

## Метод

Используется two-tower neural recommender:

```text
customer_id -> customer embedding
article_id  -> article embedding
score       -> dot(customer_embedding, article_embedding) + bias terms
```

Код модели:

```text
src/hm_recommender/model.py
```

Покупки используются как positive interactions, а товары внутри batch используются как in-batch negatives через softmax retrieval objective. Валидация делается по времени, чтобы не допускать утечки будущих транзакций. Popularity baseline используется как контрольная точка для сравнения.

## Метрики

Основные ranking-метрики:

```text
Recall@K
MAP@K
```

История обучения сохраняется в:

```text
reports/full/two_tower_metrics.json
```

В отчете есть название модели, лучшая эпоха, количество эпох из конфига, train/validation interaction counts, Recall@K, MAP@K и история по эпохам.

## Структура

```text
hm-fashion-recommender/
  configs/
    smoke.yaml
    default.yaml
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

## Установка

```powershell
cd E:\vs\script\projects\hm-fashion-recommender
..\..\tools\python\3.12-portable\python.exe -m pip install -r requirements.txt
..\..\tools\python\3.12-portable\python.exe -m pip install --no-build-isolation -e .
```

## Обучение

Быстрый smoke-run из корня workspace:

```powershell
cd E:\vs\script
.\scripts\train-hm.ps1
```

Запуск на полном датасете:

```powershell
cd E:\vs\script
.\scripts\train-hm.ps1 -Mode default
```

VS Code task:

```text
Terminal -> Run Task -> Train H&M Recommender (GPU)
```

## Ручные команды

EDA:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.eda --config configs/default.yaml
```

Popularity baseline:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.baseline --config configs/default.yaml
```

Обучение модели:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.train --config configs/default.yaml
```

Инференс:

```powershell
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.recommend --checkpoint models/full/best_model.pt --customer-id <customer_id> --top-k 12
```

## Артефакты

```text
models/full/best_model.pt
reports/eda_summary.json
reports/top_products.csv
reports/popularity_baseline.json
reports/full/two_tower_metrics.json
```

## GPU мониторинг

При обучении выводится выбранное устройство:

```text
Training device: cuda: NVIDIA GeForce RTX 5070 Ti
```

Мониторинг загрузки GPU:

```powershell
nvidia-smi -l 1
```

## Тесты

```powershell
..\..\tools\python\3.12-portable\python.exe -m pytest
```
