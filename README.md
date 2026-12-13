# MIPT RecSys 2026 · R400

Решение [задачи предсказания следующего лайка](https://www.kaggle.com/competitions/mipt-recsys-2026). Public NDCG@10 **0,0536**. На локальном временном срезе 13856400 с горизонтом 7 дней результат составил 0,054732 по 22 412 пользователям.

## Как получаю рекомендации

1. Объединяю доступные истории train и test с учётом кратности событий. Сохраняю исходный порядок при совпадении времени.
2. Собираю до 4000 кандидатов с помощью ALS и аудиопризнаков. Отбираю по 400 треков двумя моделями (H1 и SASRec) и объединяю списки.
3. Для обучения ранжировщика строю прогнозы на последовательных временных срезах. Если целевой трек отсутствует в отборе, пропускаю группу при обучении. В метрике такой пользователь получает ноль.
4. Ранжирую по 41 признаку с помощью CatBoost YetiRank (depth 6, 3200 деревьев, learning rate 0.05, seed 42). Исключаю известные лайки и сохраняю 10 разных треков на пользователя.

## Запуск

В каталоге data должны лежать исходные train.csv, test.csv, item_features.parquet и sample_submission.csv из соревнования. Используйте Linux, Python 3.11 и для полного обучения PyTorch с CUDA. Скрипт проверяет наличие более 24 ГиБ свободного места. Для каждого запуска нужен новый выходной каталог.

~~~bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests
python scripts/train_final_r400.py --data data --out runs/smoke --smoke
python scripts/verify_final_r400.py --data data --run runs/smoke
python scripts/train_final_r400.py --data data --out runs/full --budget-seconds 21600
python scripts/verify_final_r400.py --data data --run runs/full
~~~

Результат записывается в runs/full/submission_R400.csv. Скрипт не отправляет файл на Kaggle. Параметры финального обучения задаются в scripts/train_final_r400.py поверх configs/ranker_night.json.

Код взят из снимка запуска 128456 от 9 декабря 2026 года без EASE. Исходный запуск продолжал обучение из промежуточного состояния. Команды выше запускают обучение с нуля. Версии библиотек и вычисления на GPU могут повлиять на результат.

Отправленный CSV содержал 21 878 пользователей. Его SHA-256 для сверки
`dad0a1b2491cc077b972b373fa8f2088ac094fe65b4c936bcde50cf9f9af16b6`.
