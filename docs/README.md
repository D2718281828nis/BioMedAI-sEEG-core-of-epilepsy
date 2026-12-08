# sEEG + MRI multimodal laboratory

Двуязычная статическая лаборатория по замороженным результатам `multimodal_result`. Сайт не запускает аналитический pipeline в браузере: он исследует предрассчитанные JSON, MRI-срезы и перестраивает только граф пространственной близости по сохранённым patient coordinates.

## Локальный запуск

Из корня репозитория:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Открыть:

- RU: http://127.0.0.1:8000/?lang=ru
- EN: http://127.0.0.1:8000/?lang=en

Простое открытие `index.html` через `file://` не поддерживается: JSON загружается через `fetch` и требует локальный HTTP-сервер.

## Сценарии

- сравнение right/left по mean/max/p99 anomaly, размеру и artifact fraction;
- вычисление lateralization index в браузере;
- фильтры и сортировка 10 кластеров;
- синхронизация кластера с T1 axial/coronal/sagittal и `depth_mm` каждого узла;
- перестроение графа по distance threshold и top-k, components, isolated nodes и Jaccard с исходным GraphML;
- coarse и voxel-wise проверки гипотезы импланта;
- native/bipolar temporal и structural picks, аннотация 10396.445 s и crop boundary 10550 s;
- RU/EN, светлая/тёмная тема, permalink и экспорт состояния JSON;
- интерактивная EDF recruitment тепловая карта: 97 каналов, фильтры роли/времени/z, поиск и таблица;
- отдельная sEEG/CWT-секция: сырые трассы и CWT только с метками панели A.

CWT вычисляется на лету в браузере через FFT в Web Worker. Доступны Morlet, Mexican hat/Ricker и Gaussian derivative m=1; смена материнского вейвлета запускает пересчёт. Файл `docs/data/seeg-wavelet.json` содержит все 100 не-MKR каналов сырых отсчётов 256 Гц и метки; `wavelet_precomputed=false`. Частотный диапазон, mother wavelet и каналы можно менять без повторного экспорта.

`docs/data/edf-recruitment.json` содержит 97 × 756 z-score из исходной `_beta_gamma_z_scores`; фильтры меняют только отображение и не выбирают новый top N.

`score`, `confidence` и `structural_alignment_score` являются эвристическими величинами, не калиброванными вероятностями.

## Повторный экспорт

Экспорт не изменяет `multimodal_result` и не копирует DICOM, EDF или NPZ в публичную директорию.

```bash
python3 scripts/export_multimodal_lab.py
python3 scripts/export_seeg_wavelet_data.py
python3 scripts/export_edf_recruitment.py
```

Если `dataset/MRI-with-electrodes/DCM` доступен, скрипт использует существующий `multimodal_approach.dicom_geometry` и создаёт 30 срезов. Иначе он переходит на существующие composite PNG и явно записывает `image_mode=composite`.

Принудительный fallback без DICOM:

```bash
python3 scripts/export_multimodal_lab.py --skip-dicom
```

Проверка уже экспортированных JSON и срезов против исходных артефактов:

```bash
python3 scripts/export_multimodal_lab.py --check
python3 scripts/export_seeg_wavelet_data.py --check
python3 scripts/export_edf_recruitment.py --check
```

После пересчёта `multimodal_result` необходимо заново выполнить экспорт, тесты и только затем опубликовать изменения. `docs/data/manifest.json` содержит Git commit, timestamp, SHA-256 источников, версии, единицы, graph config, masking method и список файлов.

## Тесты

```bash
npm ci
npx playwright install chromium
npm run test:graph
npm run test:browser
python3 scripts/export_multimodal_lab.py --check
python3 -m pytest -q tests/test_multimodal_lab_export.py
```

`npm test` запускает численные и браузерные проверки. Playwright используется только для разработки; production-сайт не имеет JavaScript-зависимостей, backend, CDN, API keys или телеметрии.

## GitHub Pages

1. Отправить ветку `main` в GitHub-репозиторий.
2. Открыть **Settings → Pages → Build and deployment**.
3. Выбрать **Source: GitHub Actions**.
4. Дождаться workflows **Check multimodal laboratory** и **Deploy multimodal laboratory to GitHub Pages**. Deploy имеет собственную проверку и не запускается при красных тестах.

Ожидаемый URL:

```text
https://<owner>.github.io/BioMedAI-sEEG-core-of-epilepsy/
```

Workflow дописывает `version.json` с branch, commit и build time. `.nojekyll` отключает Jekyll-обработку.

## Структура

```text
docs/index.html                 страница лаборатории
docs/ru/index.html              русская точка входа
docs/css/site.css               темы и адаптивная раскладка
docs/js/app.js                  состояние, рендеринг и i18n
docs/js/graph-core.js           чистые численные функции графа
docs/js/wavelet-core.js         FFT и CWT Morlet в браузере и Node
docs/js/wavelet-worker.js       фоновое вычисление CWT
docs/js/seeg-wavelet.js         сырые трассы, CWT-A и mother wavelet
docs/js/edf-recruitment.js      интерактивная recruitment-тепловая карта
docs/js/data-utils.js           форматирование и JSON download
docs/data/                      browser-friendly результаты и manifest
docs/assets/                    производные PNG, без исходных DICOM/NPZ
scripts/export_multimodal_lab.py offline-экспорт MRI
scripts/export_seeg_wavelet_data.py экспорт сырых sEEG и меток, без wavelet-карт
scripts/export_edf_recruitment.py экспорт исходной recruitment z-матрицы
tests/site/                     Node и Playwright tests
tests/test_multimodal_lab_export.py export/privacy tests
```

## Научные ограничения

Post-implant MRI статична. Asymmetry и heterogeneity не объединяются в один score. Граф описывает 3D-близость, не время и не причинность. Нет CT, pre-implant baseline или независимой lesion mask. Маска импланта эвристическая; brain-shift и bias-field correction не выполнялись. Heterogeneity чувствительна к CSF boundary. Один случай не доказывает клиническую чувствительность или специфичность.

Совпадение native temporal и structural picks не перекрывает аннотированный приступ: согласие эвристик не доказывает правильность. Этот результат и кандидаты из uncropped tail отображаются намеренно, а не скрываются.

Перед публичным deploy необходимо подтвердить допустимость публикации производных медицинских изображений. Исходные DICOM/EDF и идентифицирующие метаданные публиковать запрещено.
