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
- отдельная sEEG/CWT-секция: сырые трассы и CWT только с метками панели A;
- секция 09 «Как работает GNN»: граф объектной модели, признаки узлов, рецептивное поле и oversmoothing, конструктор архитектуры GCN/GATv2 с точным счётом параметров, обучение GCN в браузере и сохранённые запуски PyTorch.

### Элементы управления

Общие контролы находятся в `docs/js/controls.js` и используются во всех секциях:

- `dualRange` — двойной ползунок (диапазон вокселей и пикового z, видимый интервал временной шкалы, окно recruitment по времени и z, окно sEEG, интервалы A/B спектра);
- `checkboxGroup` — группа флажков с кнопками «все/нет» (канал, полушарие, столбцы таблицы, метрики полушарий, слои шкалы, роли и полушария recruitment);
- `searchableListbox` — список с поиском и группами по стволам (каналы sEEG, до 12; стволы recruitment).

Каждый контрол попадает в permalink и в экспорт состояния (`modules`, `permalink`).

### Графики

- 01: столбцы right/left по выбранным метрикам и маркер LI на оси −1…+1;
- 02: scatter «воксели × пиковое z» с прямоугольным выделением (brush), которое фильтрует таблицу и граф;
- 04: node-link или матрица смежности, перебор порога 0–80 мм (рёбра, компоненты, изолированные узлы), гистограмма степеней, раскладки groups/axial/coronal/sagittal;
- 07: растр онсетов, гистограмма латентностей, сводка по стволам;
- 08: band power (delta…HFO) и глобальный вейвлет-спектр для интервалов A/B;
- 03: длины стволов по регистрации электродов.

У каждого графика есть табличная альтернатива и подсказки.

### Синхронный стек sEEG + CWT (секция 08)

Трассы, скалограммы выбранных каналов, band power и обзорная полоса используют одну ось времени (`docs/js/time-axis.js`) и одинаковые поля слева/справа, поэтому работают как subplots с общей осью x:

- колесо — масштаб вокруг курсора; перетаскивание — сдвиг; Shift+перетаскивание — выделение интервала; двойной щелчок — сброс;
- кисть обзорной полосы задаёт окно; перекрестие и readout показывают время, амплитуду, частоту и мощность;
- щелчок по трассе делает канал активным; ←/→ сдвиг, +/− масштаб, кнопка воспроизведения прокручивает окно;
- CWT считается один раз на канал (LRU-кэш 12 записей) в одном переиспользуемом Web Worker; масштаб и сдвиг не запускают пересчёт;
- опционально рисуется cone of influence (√2·center/f), трассы прореживаются min/max;
- предобработка (по порядку): референс — исходный, общий средний (CAR), средний по стволу или биполярный (контакт − соседний контакт ствола); удаление DC или линейного тренда (по умолчанию); режекция сети 50/60 Гц с гармониками (по умолчанию 50 Гц — в записи пики 50 и 100 Гц); полосовой Butterworth (filtfilt, нулевая фаза); кнопка «Клинический вид» = биполярный + тренд + 50 Гц + 0,5–120 Гц;
- та же предобработка используется для трасс, обзора, readout, CWT, band power и спектра; экспортированные данные не меняются;
- «Устойчивая амплитуда» масштабирует дорожку по 99,5-му перцентилю, чтобы одиночный артефакт не сжимал трассу;
- материнские вейвлеты: Morlet, Mexican hat, Gaussian derivative и db4 (ψ(t) Добеши-4 из каскадного алгоритма как в PyWavelets, центральная частота 0,714; грубое частотное разрешение).

Данные sEEG и MRI загружаются лениво, при приближении к секции.

### Как работает GNN (секция 09)

Данные: `docs/data/gnn.json` — граф `object_model_graph_dfa.graphml` (97 каналов + PEAK, 370 рёбер), матрица признаков в том же виде, что строит `gnn_model.data` (z-score непрерывных признаков, флаги наличия слоёв, one-hot полушария, нулевая строка PEAK), и 8 сохранённых запусков из `gnn_model_result/` (история, матрицы ошибок, конфигурация).

- шаги 1–2: выбор узла, цвет по роли/признаку/признаку после k слоёв/предсказанию; рецептивное поле после k слоёв; переключатели PEAK-хаба и весов рёбер; кривые oversmoothing для α = 0 и residual-смешивания; таблица коэффициентов GCN `w/√(dᵢdⱼ)` для соседей;
- шаг 3: GCN/GATv2, число слоёв, ширина, головы, конкатенация, residual, признаки DFA; счёт параметров по формулам torch_geometric (`docs/js/gnn-core.js`), проверен на 312 конфигурациях (`tests/site/fixtures/gnn-parameter-grid.json`) и на всех сохранённых запусках; совпадение с сохранённым запуском показывается ссылкой;
- шаг 4: обучение GCN той же глубины и ширины в браузере — ручной backprop (проверен конечными разностями), Adam с L2 weight decay, веса классов 1/частота, dropout, DropEdge, early stopping по val_loss/val_macro_f1/val_accuracy, стратифицированное разбиение или разбиение по стволам; кривые потерь, accuracy, macro-F1 и матрицы ошибок. GATv2 в браузере не обучается. ГСЧ и разбиение отличаются от PyTorch, поэтому числа не совпадают с сохранёнными запусками;
- шаг 5: выбор сохранённого запуска, история обучения или эпохи по фолдам, out-of-fold матрица ошибок и сравнение macro-F1 всех запусков.

Метрики описывают согласие с эвристическими ролями recruitment (5 earliest из 97), а не клинический исход.

### Связи между секциями

- кнопка «Показать в sEEG» в таблице кандидатов (06) открывает окно −60…+20 с вокруг аннотации;
- выбор канала в recruitment (07) делает его активным в sEEG; кнопка «Открыть в sEEG» ещё и прокручивает к секции с окном онсет ±5 с;
- выбор кластера (02/04) переводит MRI-просмотрщик (03) на пиковый воксель.

### MRI / DICOM просмотрщик (секция 03)

Порт `OrthogonalViewer` из `src/dicom_viewer` на Canvas: три ортогональные проекции, ползунок и ◀/▶ на каждой, колесо — срез, Ctrl/⌘+колесо — масштаб, Shift- или средняя кнопка — сдвиг, правая кнопка — окно/уровень, щелчок — перекрестие, двойной щелчок — сброс вида. Модальность T1/T2/fused, окно/уровень, инверсия, палитра, сглаживание, оверлеи anomaly/heterogeneity/artifact/brain/CSF с прозрачностью и порогом, маркеры кластеров и стволов, переход к кластеру или стволу, readout воксель/patient xyz/интенсивности/маски. Буквы ориентации вычисляются из аффинной матрицы LPS; верх изображения — superior.

Пока объём не опубликован, вместо просмотрщика показывается заглушка; остальная страница работает.

CWT вычисляется на лету в браузере через FFT в Web Worker. Доступны Morlet, Mexican hat/Ricker и Gaussian derivative m=1; смена материнского вейвлета запускает пересчёт. Файл `docs/data/seeg-wavelet.json` содержит все 100 не-MKR каналов сырых отсчётов 256 Гц и метки; `wavelet_precomputed=false`. Частотный диапазон, mother wavelet и каналы можно менять без повторного экспорта.

`docs/data/edf-recruitment.json` содержит 97 × 756 z-score из исходной `_beta_gamma_z_scores`; фильтры меняют только отображение и не выбирают новый top N.

`score`, `confidence` и `structural_alignment_score` являются эвристическими величинами, не калиброванными вероятностями.

## Повторный экспорт

Экспорт не изменяет `multimodal_result` и не копирует DICOM, EDF или NPZ в публичную директорию.

```bash
python3 scripts/export_multimodal_lab.py
python3 scripts/export_seeg_wavelet_data.py
python3 scripts/export_edf_recruitment.py
python3 scripts/export_electrodes.py
python3 scripts/export_gnn_lab.py
```

`export_gnn_lab.py` пишет `docs/data/gnn.json` из GraphML объектной модели и `gnn_model_result/*/sEEG-HFOs-8/*result.json`; torch не нужен. `--check` также проверяет, что признаки графа без DFA совпадают с признаками DFA-графа без двух DFA-столбцов, а `tests/test_gnn_lab_export.py` сравнивает матрицу с `gnn_model.data` при установленном torch.

`export_electrodes.py` строит `docs/data/electrodes.json` из `electrode_registration_result/electrode_registration_result.json` (12 стволов, длины, полушария, концы в patient-координатах).

### Производный MRI-объём

```bash
python3 scripts/export_mri_volume.py --confirm-derived-publication
```

Без флага `--confirm-derived-publication` скрипт отказывается работать (код 2): решение о публикации производных медицинских изображений принимает владелец данных. Скрипт:

- читает DICOM локально через `multimodal_approach.dicom_geometry` и сохраняет исходную сетку T1 (192×256×256, ≈1,0×0,9×0,9 мм); `--factor N` уменьшает её блочным средним для более лёгкой страницы;
- хранит T1 в uint16 без потерь (исходные целые значения DICOM); T2 переносит на сетку T1 через аффинные матрицы DICOM (гауссов антиалиасинг + трилинейная интерполяция) и тоже хранит в uint16; z-карты anomaly/heterogeneity — uint8 с `scale/offset`, маски brain/CSF/artifact — битовая маска;
- обнуляет воксели дальше 6 мм от маски мозга и артефакта (defacing);
- пишет только `docs/data/mri/volume.json` и сжатые gzip файлы `*.bin.gz` (≈5,8 МБ всего; браузер распаковывает их встроенным `DecompressionStream`), без DICOM-тегов, и проверяет отсутствие идентифицирующих строк;
- записывает SHA-256 в `manifest.additional_exports.mri_volume`; `dicom_source_published` остаётся `false`.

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
python3 scripts/export_electrodes.py --check
python3 scripts/export_mri_volume.py --check
python3 scripts/export_gnn_lab.py --check
```

`export_mri_volume.py --check` проходит и без опубликованного объёма; если объём есть — проверяет допустимые ключи, размеры, хэши и запись в manifest.

После пересчёта `multimodal_result` необходимо заново выполнить экспорт, тесты и только затем опубликовать изменения. `docs/data/manifest.json` содержит Git commit, timestamp, SHA-256 источников, версии, единицы, graph config, masking method и список файлов.

## Тесты

```bash
npm ci
npx playwright install chromium
npm run test:graph
npm run test:browser
python3 scripts/export_multimodal_lab.py --check
python3 -m pytest -q tests/test_multimodal_lab_export.py tests/test_mri_volume_export.py tests/test_gnn_lab_export.py
```

Браузерный тест подставляет синтетический MRI-фантом (`tests/site/mri-fixture.mjs`) и проверяет синхронность стека sEEG, кэш CWT, связи между секциями, просмотрщик, permalink, RU/EN, тёмную тему, отсутствие внешних запросов и переполнения на 360 px.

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
docs/js/controls.js             dualRange, checkboxGroup, searchableListbox
docs/js/chart-utils.js          шкалы, оси, палитры, подсказки, canvas DPR
docs/js/time-axis.js            общая ось времени (zoom/pan/ticks)
docs/js/filter-core.js          biquad Butterworth и filtfilt для отображения
docs/js/url-state.js            permalink и реестр экспортируемого состояния
docs/js/volume-core.js          геометрия срезов, LPS-аффинная матрица, LUT
docs/js/dicom-viewer.js         ортогональный MRI-просмотрщик
docs/js/gnn-core.js             параметры GCN/GATv2, нормализация GCN, рецептивное поле, обучение GCN
docs/js/gnn-lab.js              секция 09 «Как работает GNN»
docs/data/                      browser-friendly результаты и manifest
docs/assets/                    производные PNG, без исходных DICOM/NPZ
scripts/export_multimodal_lab.py offline-экспорт MRI
scripts/export_seeg_wavelet_data.py экспорт сырых sEEG и меток, без wavelet-карт
scripts/export_edf_recruitment.py экспорт исходной recruitment z-матрицы
scripts/export_electrodes.py    экспорт регистрации стволов электродов
scripts/export_mri_volume.py    экспорт обезличенного MRI-объёма в исходном разрешении
scripts/export_gnn_lab.py       экспорт графа, признаков и сохранённых запусков GNN
tests/site/                     Node и Playwright tests
tests/test_multimodal_lab_export.py export/privacy tests
tests/test_mri_volume_export.py MRI/electrode export и privacy tests
tests/test_gnn_lab_export.py    GNN export: совпадение с gnn_model.data
```

## Научные ограничения

Post-implant MRI статична. Asymmetry и heterogeneity не объединяются в один score. Граф описывает 3D-близость, не время и не причинность. Нет CT, pre-implant baseline или независимой lesion mask. Маска импланта эвристическая; brain-shift и bias-field correction не выполнялись. Heterogeneity чувствительна к CSF boundary. Один случай не доказывает клиническую чувствительность или специфичность. Просмотрщик MRI показывает обезличенный объём (T2 — пересэмплированный на сетку T1) и не предназначен для диагностики. Регистрация электродов эвристическая.

Совпадение native temporal и structural picks не перекрывает аннотированный приступ: согласие эвристик не доказывает правильность. Этот результат и кандидаты из uncropped tail отображаются намеренно, а не скрываются.

Перед публичным deploy необходимо подтвердить допустимость публикации производных медицинских изображений. Исходные DICOM/EDF и идентифицирующие метаданные публиковать запрещено.
