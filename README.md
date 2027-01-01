# Оценка изменений техники приседаний со штангой по видеозаписи с одной камеры

А. Семёнов, М. Клинин. Короткая версия статьи для проверки.

[Открыть PDF](article.pdf) · [Посмотреть сборки GitHub Actions](https://github.com/Metrahol/misis-article-latex/actions)

[Скачать все 31 видео и таблицы (ZIP, 778 МБ)](https://github.com/Metrahol/misis-article-latex/releases/download/data-v1/squats31.zip) · [Описание набора и таблицы](dataset/)

## Проверка результатов

[Код и данные экспериментов](benchmark/) · [Сравнение способов подсчёта](benchmark/metrics.csv) · [Результаты по записям](benchmark/counts.csv)

Из корня репозитория в Python 3.11 или новее выполните

```bash
python -m pip install numpy scipy pandas
python benchmark/compare.py
python benchmark/repeat_check.py
```

Первая программа сравнивает правила подсчёта на готовых траекториях. На 19 из 22 записей вне первоначальной настройки число повторов совпало с ручной разметкой. Вторая проверяет влияние повторных съёмок одних и тех же людей на корреляцию оценок потери скорости. Обе проверки работают без скачивания видео.

## Обработка отдельного видео

[Программа анализа приседаний](squat_analysis.py) извлекает ключевые точки, выделяет повторы и рассчитывает скорость и углы. Для первого запуска с видео нужны веса YOLO11n-pose. Если их нет в рабочем каталоге, библиотека Ultralytics загружает их при запуске.

```bash
python -m pip install numpy scipy pandas matplotlib opencv-python ultralytics
python squat_analysis.py --selftest
python squat_analysis.py 01.mp4 --out results
```

Замените 01.mp4 на путь к видео. В программе сохранён экспериментальный индекс D из ранней версии. В короткой статье он не используется. Для воспроизведения таблицы сравнения используйте готовые траектории из папки benchmark.

## Сборка

Исходник статьи находится в article.tex, литература в references.tex, рисунки в файлах fig3_velocity.png, fig_pose_example.jpg, fig_dataset_frame.jpg, fig_top.jpg и fig_segmentation.png. Workflow Build собирает PDF из актуальных исходников и публикует его как артефакт.

Оформление основано на [шаблоне НИТУ «МИСиС»](https://github.com/sadekovlar/misis-article-latex).

Для локальной сборки запустите `tectonic article.tex` из корня репозитория.

[Расширенная версия до последних правок (Word)](article_extended.docx) · [Пример датасета и описание](example/DATASET.md)
