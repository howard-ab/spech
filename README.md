# Домашняя работа: потоковое распознавание речи

Распакованное решение задания week05 курса речевых технологий.
Условие: https://github.com/georgygospodinov/speech_course/blob/2026/week05/README.md

## Итоговый результат

Модель `stream.pt`: chunk=8, left=128. Все gates официального check.py пройдены.

| Набор | WER |
| --- | ---: |
| Golos | 12.625% |
| Farfield | 26.115% |
| Long | 30.749% |
| Средний | 23.163% |

Средняя задержка слова: 216 мс. Подробные результаты: `final_metrics.json`, `check_chunk8.log`.

## Файлы

- `src/`: реализация модели, потокового forward и кэш-движка.
- `stream.pt`: итоговые веса, хранятся через Git LFS.
- `train.py`, `train.log`, `run_config.json`: обучение и его конфигурация.
- `results/`: результаты сравнения размеров чанка 2, 4, 8 и свёрток.
- `report.html`: отчёт; откройте в браузере.
- `environment.json`: окружение фактического запуска на H100.
- `check.py`: исходный проверяющий скрипт курса, добавлен для воспроизводимости.

Обучение выполнено из выданного base.pt при chunk=4, left=128, 1000 шагов,
batch_sec=200, seed=0. Итоговый режим chunk=8 выбран по результатам
инференса на тех же весах, без дополнительного обучения. Поэтому chunk=4
в run_config.json описывает обучение, а chunk=8 в final_metrics.json — итоговую оценку.
Сравнение причинной и chunk-masked свёрток выполнено на dev при chunk=4,
без отдельного дообучения причинного варианта.

## Получение и проверка

Для скачивания весов необходим Git LFS:

```bash
git clone --branch hw2 git@github.com:howard-ab/spech.git
cd spech
git lfs pull
```

Используйте отдельное Python-окружение с зависимостями из requirements.txt.
Фактические версии: torch/torchaudio 2.8.0+cu128, Python 3.12, CUDA runtime 12.8.
Выданные данные не включены в репозиторий. После размещения данных в data/:

```bash
python check.py --ckpt stream.pt --data data --out verified_metrics.json
```

Исходный чекпоинт и датасет доступны по ссылкам в условии задания.
