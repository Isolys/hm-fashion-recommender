# H&M Fashion Recommender

GPU-accelerated fashion recommendation system built on the H&M Personalized Fashion Recommendations dataset. The project trains a metadata-aware two-tower retrieval model for implicit-feedback ranking and compares it against a popularity baseline.

## Highlights

| Area | Implementation |
| --- | --- |
| Task | Top-K personalized fashion recommendation |
| Model | Metadata-aware two-tower neural recommender |
| Training | In-batch softmax retrieval objective |
| Features | Customer ID, article ID, product metadata, recent popularity |
| Validation | Time-based holdout |
| Hardware | CUDA training on NVIDIA GPU |
| Metrics | Recall@12, MAP@12 |

## Results

Full-dataset validation on a time-based split:

| Model | Recall@12 | MAP@12 |
| --- | ---: | ---: |
| Popularity baseline | 0.0090 | 0.0038 |
| Two-Tower + metadata + recency blend | **0.0402** | **0.0153** |

The neural recommender improves the popularity baseline by roughly **4x** on both Recall@12 and MAP@12.

## Architecture

```text
customer_id
    -> customer embedding

article_id + catalog metadata
    -> article ID embedding
    -> product/category/color/section embeddings
    -> metadata-aware article tower

ranking score
    -> dot(customer_embedding, article_embedding)
    -> article/customer bias terms
    -> recent popularity blend
```

Article metadata used by the tower:

```text
product_type_no
product_group_name
graphical_appearance_no
colour_group_code
perceived_colour_value_id
perceived_colour_master_id
department_no
index_group_no
section_no
garment_group_no
```

Core implementation:

```text
src/hm_recommender/model.py
src/hm_recommender/train.py
src/hm_recommender/recommend.py
```

## Dataset

Dataset source:

```text
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
```

Expected local files:

```text
data/raw/transactions_train.csv
data/raw/articles.csv
data/raw/customers.csv
```

Raw data, model checkpoints, and reports are intentionally excluded from Git.

## Training

Full training from the workspace root:

```powershell
cd E:\vs\script
powershell -ExecutionPolicy Bypass -File .\scripts\train-hm.ps1 -Mode default
```

VS Code task:

```text
Ctrl + Shift + P -> Tasks: Run Task -> Train H&M Recommender Full
```

Smoke test:

```powershell
cd E:\vs\script
powershell -ExecutionPolicy Bypass -File .\scripts\train-hm.ps1 -Mode smoke
```

## Inference

```powershell
cd E:\vs\script\projects\hm-fashion-recommender
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.recommend --checkpoint models/full/best_model.pt --customer-id <customer_id> --top-k 12
```

## Artifacts

```text
models/full/best_model.pt
reports/full/eda_summary.json
reports/full/popularity_baseline.json
reports/full/two_tower_metrics.json
reports/full/top_products.csv
```

## Configuration

Main full-training config:

```text
configs/default.yaml
```

Current full-training profile:

```yaml
embedding_dim: 128
batch_size: 4096
epochs: 8
temperature: 0.07
popularity_weight: 1.0
popularity_days: 7
use_amp: true
num_workers: 4
```

## Monitoring

The training script prints the active CUDA device:

```text
Training device: cuda: NVIDIA GeForce RTX 5070 Ti
```

GPU utilization:

```powershell
cd E:\vs\script
.\scripts\watch-gpu.ps1
```

## Tests

```powershell
cd E:\vs\script\projects\hm-fashion-recommender
..\..\tools\python\3.12-portable\python.exe -m pytest
```

## Project Layout

```text
hm-fashion-recommender/
  configs/
  data/
  models/
  reports/
  src/hm_recommender/
  tests/
```

---

## Русская Версия

GPU-ускоренная рекомендательная система для fashion e-commerce на датасете H&M Personalized Fashion Recommendations. Проект обучает metadata-aware two-tower retrieval model для implicit-feedback ranking и сравнивает результат с popularity baseline.

## Ключевые Детали

| Область | Реализация |
| --- | --- |
| Задача | Персональные top-K рекомендации товаров |
| Модель | Metadata-aware two-tower neural recommender |
| Обучение | In-batch softmax retrieval objective |
| Признаки | Customer ID, article ID, metadata товара, recent popularity |
| Валидация | Time-based holdout |
| Устройство | CUDA training на NVIDIA GPU |
| Метрики | Recall@12, MAP@12 |

## Результаты

Валидация на полном датасете с time-based split:

| Модель | Recall@12 | MAP@12 |
| --- | ---: | ---: |
| Popularity baseline | 0.0090 | 0.0038 |
| Two-Tower + metadata + recency blend | **0.0402** | **0.0153** |

Модель улучшает popularity baseline примерно в **4 раза** по Recall@12 и MAP@12.

## Архитектура

```text
customer_id
    -> customer embedding

article_id + catalog metadata
    -> article ID embedding
    -> product/category/color/section embeddings
    -> metadata-aware article tower

ranking score
    -> dot(customer_embedding, article_embedding)
    -> article/customer bias terms
    -> recent popularity blend
```

Используемые признаки товаров:

```text
product_type_no
product_group_name
graphical_appearance_no
colour_group_code
perceived_colour_value_id
perceived_colour_master_id
department_no
index_group_no
section_no
garment_group_no
```

## Данные

Источник:

```text
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
```

Ожидаемые локальные файлы:

```text
data/raw/transactions_train.csv
data/raw/articles.csv
data/raw/customers.csv
```

Raw-данные, checkpoints и reports не хранятся в Git.

## Запуск Обучения

Full training:

```powershell
cd E:\vs\script
powershell -ExecutionPolicy Bypass -File .\scripts\train-hm.ps1 -Mode default
```

Через VS Code:

```text
Ctrl + Shift + P -> Tasks: Run Task -> Train H&M Recommender Full
```

## Инференс

```powershell
cd E:\vs\script\projects\hm-fashion-recommender
..\..\tools\python\3.12-portable\python.exe -m hm_recommender.recommend --checkpoint models/full/best_model.pt --customer-id <customer_id> --top-k 12
```

## Артефакты

```text
models/full/best_model.pt
reports/full/eda_summary.json
reports/full/popularity_baseline.json
reports/full/two_tower_metrics.json
reports/full/top_products.csv
```

## Мониторинг GPU

```powershell
cd E:\vs\script
.\scripts\watch-gpu.ps1
```
