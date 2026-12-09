# Prompt: enhance the GitHub Pages laboratory (`docs/`) — richer controls, more charts, synced sEEG + wavelet subplots, and a browser DICOM viewer

> Paste everything below to whoever implements this (Claude Code or a person). It was written after reading the current `docs/` code, the export scripts, `src/dicom_viewer/viewer.py`, the data schemas in `docs/data/*.json`, and the live site at `https://d2718281828nis.github.io/BioMedAI-sEEG-core-of-epilepsy/` (commit `4e5b29f`). File names, functions and JSON fields below are taken from the code, not guessed.

---

## 1. What exists today (read before changing anything)

**Architecture.** A static site with no dependencies: `docs/index.html` loads native ES modules. There is no bundler, no framework, no CDN, no backend. `tests/site/browser.test.mjs` fails the build on **any external network request** and on any console error. Keep it that way: every new chart and the DICOM viewer are written by hand in SVG or Canvas 2D.

| File | Role |
|---|---|
| `docs/js/app.js` | global `state`, RU/EN `I18N`, URL permalink (`readState`/`updateUrl`), export-state JSON, sections 01–05 and 08 |
| `docs/js/graph-core.js` | pure functions `buildProximityGraph`, `jaccard`, `neighborsOf`, `edgeKey` (Node-tested) |
| `docs/js/edf-recruitment.js` | section 06: a Canvas heatmap of 97 × 756 z-scores, with role, search, start/end and z-max filters |
| `docs/js/seeg-wavelet.js` | section 07: an SVG raw-trace plot (up to 6 channels, `<select multiple>`) plus **one** CWT canvas |
| `docs/js/wavelet-core.js`, `wavelet-worker.js` | FFT-based CWT (Morlet `cmor1.5-1.0`, `mexh`, `gaus1`) in a Web Worker |
| `docs/js/data-utils.js` | formatting, `downloadJson`, `sourceTag` |
| `scripts/export_*.py` | offline exporters; each has a `--check` mode that the CI runs; `docs/data/manifest.json` records SHA-256 hashes of the sources |
| `.github/workflows/pages.yml`, `site-check.yml` | export `--check`, then pytest, then node tests, then Playwright, then deploy |

Each module has its own i18n table (`data-i18n`, `data-recruitment-i18n`, `data-seeg-i18n`) and listens for the `lab-language` CustomEvent. Light and dark themes come from CSS variables in `docs/css/site.css`.

**Data available to the browser:**
- `seeg-wavelet.json` (15.7 MB): 100 non-MKR channels × 20 481 samples at 256 Hz, covering −60…+20 s around the event at 10396.445 s. It also holds the `annotations`, `a_earliest_latency_seconds` and the per-channel `a_onset_seconds`, `a_earliest`, `a_prior` and `d_*` fields.
- `edf-recruitment.json`: `times_seconds[756]` and, per channel, `{id, role, hemisphere, in_prior, onset_latency_seconds, peak_z, z[756]}`.
- `clusters.json`: 10 clusters. Each has `peak_voxel_kij`, `peak_patient_xyz_mm`, `centroid_voxel_kij` and `views.{axial,coronal,sagittal}.depth_nodes`, with PNG slices in `assets/clusters/`.
- `graph.json`, `candidates.json` and `summary.json`.
- Not yet exported, but present in the repo: `electrode_registration_result/electrode_registration_result.json`, which has 12 shafts with `candidates[].endpoint_a/b_patient_xyz_mm`, `centroid_patient_xyz_mm` and `registrations[].length_error_mm`. Also `multimodal_result/structural_anomaly.npz`, which has `combined_anomaly`, `combined_heterogeneity`, `brain_mask`, `csf_mask` and `artifact_mask`.

**Specific weaknesses found in the current code:**
1. **The trace and the CWT are not synchronized.** `renderRawTraces` maps time to x = 120…970 in a 1000-wide SVG and honours `seeg-start`/`seeg-end`. `renderCwt`/`markerX` always maps the full −60…+20 s window to x = 70…940 in a 960-wide canvas. Different margins, different ranges and hard-coded ticks (`[-60,-40,-20,0,20]`) mean the two plots never line up, and narrowing the trace window does nothing to the CWT.
2. Only one CWT panel exists, and its channel is chosen separately from the trace channels.
3. Channel selection uses a plain `<select multiple size=6>` capped at 6 channels, with no search and no grouping by shaft (R, FP, FD, PM, CC, SA, PA, …).
4. In recruitment, start/end are bare `<input type=number>` fields, and there is no sort, no hemisphere filter, no `in_prior` filter and no shaft filter.
5. The 15.7 MB `seeg-wavelet.json` is fetched on page load even if the user never scrolls to section 07.
6. MRI is shown only as pre-rendered PNGs, one per cluster and view. There is no slice navigation, even though `src/dicom_viewer/viewer.py` already defines the interaction model locally.
7. The live site serves `/version.json` as 404, although `pages.yml` writes that file. Check whether Pages is set to "GitHub Actions" or to "Deploy from branch"; the README requires Actions.

---

## 2. Hard constraints (do not break)

- **No runtime dependencies, no CDN, no external requests.** Use vanilla ES modules, SVG and Canvas 2D. Playwright stays a dev-only dependency.
- **Never publish raw DICOM, EDF or identifying metadata.** `manifest.json` must keep `dicom_source_published: false`. Any new MRI asset is a *derived* and de-identified volume (§6.2).
- **Do not change the analysis packages**: `multimodal_approach/`, `electrode_registration/`, `extreme_event_agent/`, `gnn_model/`, `src/dicom_viewer/`. New exporters may *import* them.
- Every new user-visible string needs both **RU and EN** entries in the relevant i18n table. Every new colour must work in **light and dark** themes.
- Every new control is stored in the **URL permalink** and in **"Export state"** JSON, and is restored from it.
- **Scientific honesty notices stay.** Proximity is not causality, scores are heuristics, and a display filter is not a new detection. New charts get the same kind of caption, plus a `sourceTag` that names the source JSON.
- **Accessibility.** Every new canvas or SVG chart has an `aria-label` and a table or text alternative (the existing `<details class="table-details">` pattern). Every control is keyboard-operable. Sliders show their value in an `<output>`.
- Pure numeric or geometric logic goes in `*-core.js` modules with Node tests. DOM code stays thin.

---

## 3. Task A: more interactive controls (checkboxes, sliders, listboxes)

Build a small shared helper module `docs/js/controls.js`, used by every section:
- `dualRange({min, max, step, value:[lo,hi]})`: a two-handle range slider made of two overlaid `<input type=range>`, with `<output>` labels and keyboard support. It replaces paired start/end number inputs.
- `checkboxGroup(options)`: a fieldset of checkboxes with "all / none" toggles.
- `searchableListbox({items, groups, multi, max})`: a filterable list with a search box, collapsible groups, check-to-select, a "select group" action, and a counter showing selected/max.

Apply it as follows:

| Section | Add |
|---|---|
| 01 Hemispheres | Checkbox group for metrics (mean / max / p99 / artifact fraction). A listbox for scale (linear / log). |
| 02 Clusters | Channel and hemisphere as **checkbox groups** instead of selects. A **dual slider** for voxel count and another for peak z. A listbox for table columns (show/hide). |
| 03 Graph | Checkboxes: show labels, show edge distances, show components (colour by component), highlight selected neighbourhood. A listbox for layout (current, or anatomical projection axial / coronal / sagittal from `peak_patient_xyz_mm`). Sliders for edge opacity and label size. |
| 05 Timeline | Checkboxes for layers: blind candidates, temporal pick, structural pick, annotation, crop boundary. A **dual slider** for the visible time range, replacing the full / event select (keep both presets as buttons). |
| 06 Recruitment | **Dual slider** for time (replaces `recruitment-start`/`end`). Checkboxes: hemisphere R/L, `in_prior`, each role. A **shaft multi-listbox** with shafts derived from channel ids by regex, e.g. `EEG PM3` → `PM`. A sort listbox: data order / onset latency / peak z / name / shaft. A colormap listbox (inferno, the current one; viridis; a diverging map). A **dual slider** for z min/max, replacing the single `recruitment-zmax`. |
| 07 sEEG / CWT | Replace `<select multiple>` with `searchableListbox` grouped by shaft, with the cap raised to **12** channels. Add a gain slider, and a checkbox for a per-channel vs common amplitude scale. Add an optional display-only band-pass, written as a Butterworth biquad in a new `filter-core.js` and listed with its parameters in the caption. Keep the mother-wavelet, frequency min/max and bin controls, and add a slider for the colour-limit percentile (currently fixed at 2–98 %). |

---

## 4. Task B: more graph visualisations

Each chart has a caption, a source tag, a table alternative, theme-aware colours, and hover tooltips with exact values. Charts in the same section are **linked**: hovering or selecting in one highlights the same entity in the others.

1. **Hemispheres (01):** a grouped bar chart of R vs L for the metrics chosen in §3, with the LI value drawn as an annotated marker.
2. **Clusters (02):** a scatter plot of voxel count against peak z, with marker shape for the channel and ring colour for the hemisphere. **Brushing** a rectangle filters the table and dims nodes in the graph (03), and clicking a point selects the cluster everywhere.
3. **Graph (03):**
   - (a) A toggle between node-link and **adjacency-matrix heatmap** views, with cells showing distance in mm.
   - (b) A **threshold-sweep chart**: edge count, component count and isolated-node count as functions of the distance threshold 0–80 mm, for the current k. Compute it with a new pure function `thresholdSweep(nodes, k, thresholds)` in `graph-core.js`, and draw a vertical cursor at the current slider value.
   - (c) A degree histogram.
4. **Recruitment (06):**
   - (a) A **recruitment cascade / raster**: channels sorted by `onset_latency_seconds`, one dot per channel at its onset, coloured by role, with markers for the annotations and τmin.
   - (b) A histogram of onset latencies, split by hemisphere.
   - (c) Per-shaft summary bars: earliest onset and max peak z for each shaft.
   - (d) Clicking any channel (heatmap row, raster dot or table row) makes it the **active channel** in section 07 and scrolls there (§5.4).
5. **sEEG / CWT (07):**
   - (a) A **band-power time course**: delta, theta, alpha, beta, gamma and HFO band power, averaged from the computed CWT rows of the active channel and drawn as a stacked-lines subplot under the scalogram (part of the synced stack in §5).
   - (b) A **global wavelet spectrum**: mean power against frequency for two user-chosen intervals, by default baseline −60…−30 s and ictal 0…+7 s. The intervals are set by dragging shaded regions on the time axis.
6. **Electrodes (new small panel in 08, or in the new DICOM section):** a bar chart of `length_error_mm` per shaft from `electrode_registration_result.json`, plus a matched / unmatched table. This needs a small exporter `scripts/export_electrodes.py` with a `--check` mode and an entry in the manifest.

---

## 5. Task C: synchronized time series and wavelet subplots (the most important task)

Rebuild section 07 as **one vertically stacked figure with a shared x-axis**, like matplotlib `subplots(sharex=True)`:

```
┌ toolbar: [channels listbox] [mother ▼] [f min–max] [bins] [reset zoom] [⟲ play]  ┐
│ Row 1  raw traces (N lanes, SVG or canvas)                                          │
│ Row 2… CWT scalogram per selected channel (stacked, collapsible; default = active)  │
│ Row k  band-power time course of the active channel                                 │
│ Row k+1 overview strip: full −60…+20 s with a draggable/resizable brush window      │
└ shared time axis, shared left gutter (labels) and right gutter (colourbar)          ┘
```

### 5.1 One time axis for everything
- Add a new pure module `docs/js/time-axis.js` with `createTimeAxis({domain:[t0,t1], range:[x0,x1]})`. It exposes `toX`, `toT`, `ticks(nice)` and `zoom(factor, anchorT)`, and `pan(dt)` with clamping to the −60…+20 s data window. Write Node tests for it.
- **All rows use identical left and right gutters** in CSS pixels, as one CSS grid column: same plot width, same `toX`. All rows draw their annotation, τmin and channel-onset markers through the same `toX`.
- Ticks are computed (nice 1/2/5 steps), not hard-coded.

### 5.2 Interactions, all synced across every row
- **Wheel**: zoom the time axis around the cursor. **Drag**: pan. **Shift-drag**: box-zoom on time. **Double-click** or the **Reset** button: full window.
- The **overview brush** at the bottom shows and controls the same window. Its `dualRange` mirror, which replaces `seeg-start`/`seeg-end`, stays in sync both ways.
- A **vertical crosshair** follows the mouse through all rows at the same t. A readout shows t (s from event), the µV value of each trace at t, and, on a scalogram row, the frequency under the cursor and the log-amplitude.
- **Click** a trace lane to make that channel the active channel. Its scalogram and band-power rows update.
- Keyboard: ←/→ pan, +/- zoom, Home resets.
- An optional **play** button animates a moving window, for example 5 s wide at 1× or 4× speed.

### 5.3 Performance and correctness
- Compute the CWT **once over the full −60…+20 s window** for each (channel, mother, fmin, fmax, bins), then **cache** it: an LRU of about 12 entries keyed by those values. Zoom and pan only re-crop and re-draw the cached matrix. They never recompute. This also keeps the boundary effect identical whatever the zoom, so note in the caption that the edges of the full window are a cone-of-influence region.
- Add an optional **cone-of-influence** overlay (checkbox) that hatches the edge-affected region.
- Run the CWT for several channels through a worker queue, reusing one worker rather than terminating it on every request as `computeCwt` does now. Show per-channel progress.
- Downsample traces for drawing: min/max per pixel column instead of the current stride, so spikes are not lost when zoomed out.
- **Lazy-load** `seeg-wavelet.json` with an `IntersectionObserver` when section 07 (or the recruitment link) is first approached. Show the loading status.

### 5.4 Cross-section links
- Recruitment (06) → sEEG (07): clicking a channel sets it as active, adds it to the trace selection, and sets the window to its onset ±5 s.
- Timeline (05): candidates whose interval falls inside −60…+20 s around the event get a "show in sEEG" action.
- Store everything in the URL: `ch=…`, `active=…`, `t0=…&t1=…`, `mother=…`, `fmin=…&fmax=…&bins=…`.

---

## 6. Task D: new section "MRI / DICOM viewer", a browser port of `src/dicom_viewer/viewer.py`

### 6.1 Behaviour: copy `OrthogonalViewer`
Reproduce the local viewer's interaction model faithfully, adapted to the web:
- **Three linked orthogonal views** side by side: axial (k), coronal (i), sagittal (j). Each view's title shows `Axial z=…/…`, as the Python version does.
- Under each view: **◀ / ▶ step buttons** and a **slider** for that view's slice index, as in `_build_controls`.
- **Wheel** over a view, or **↑/↓/+/-** while hovering it, steps that view's slice (`_on_scroll`, `_on_key`).
- **Click** in a view moves the **shared crosshair**, and the other two views jump to that position (`_on_click`). Yellow crosshair lines are drawn in all three views.
- Physical aspect ratio comes from voxel spacing, the `extent=` logic in the Python version. Default window is the 1st–99th percentile (`np.percentile(volume,[1,99])`).

Add web-specific features on top:
- A **modality listbox**: T1 (series 5, `t1_mprage_tra_p2_iso`, 192×256×256 at 0.898 mm), T2 (series 6, `t2_space_TR_p2_iso`, resampled onto the T1 grid), and T1/T2 fused.
- **Window and level sliders**, plus right-drag on a view to adjust window/level. An invert checkbox. A colormap listbox (gray, inferno, bone).
- **Overlay checkboxes**, each with an opacity slider and, for the z-maps, a |z| threshold slider: asymmetry anomaly z, heterogeneity z, artifact (implant) mask, brain mask, CSF mask. All come from `structural_anomaly.npz` on the same grid.
- **Marker layers** (checkboxes):
  - (a) the 10 cluster peaks from `clusters.json` (`peak_voxel_kij`), using the asymmetry/heterogeneity shape and ring code from the graph legend;
  - (b) electrode shafts from `electrode_registration_result.json`, drawn as the segment `endpoint_a → endpoint_b`, projected and clipped against each slice, fading with distance from the slice exactly like the existing `on_slice_tolerance_mm = 3` and depth-alpha rule in `export_multimodal_lab.py`.
- **Jump-to listboxes**: "go to cluster" and "go to shaft centroid". Selecting a cluster in section 02 or a node in graph 03 also moves the DICOM crosshair.
- A **readout**: voxel (k, i, j), patient xyz in mm, intensity, and the overlay values under the cursor.
- A zoom and pan per view, a reset button, and a checkbox to show or hide the crosshair. A single-view enlarged mode is optional.
- A notice, in RU and EN: these are *derived, de-identified, downsampled* slices for education and research, not for diagnosis. The reslices are axis-aligned voxel-grid slices, as `viewer.py` documents. They are not true anatomical planes; the tilt in this acquisition is a few degrees.

### 6.2 Data export: privacy first
Create `scripts/export_mri_volume.py`:
- Reuse `dicom_viewer.viewer.find_dicom_files`, `group_series`, `load_series` and `multimodal_approach.dicom_geometry` for voxel-to-patient geometry. Do not modify them.
- Write **only** pixel data plus geometry: `docs/data/mri/t1.u8.bin`, `t2.u8.bin`, overlay `*.u8.bin` files (z-maps quantized with a stored scale and offset), and `docs/data/mri/volume.json` with shape, spacing, the voxel-to-patient affine, quantization parameters and percentile window.
- Store **no DICOM tags**: no names, dates, UIDs, institution or device. Add a test that greps the output for any DICOM tag value read from the source headers (PatientName, StudyDate, SeriesInstanceUID, InstitutionName and so on) and fails if one appears.
- Target size is **≤ 4 MB per modality**. The default is resampling to isotropic **1.5 mm**, about 128×154×154 for uint8. Offer a `--spacing` flag. Volumes load lazily with `fetch` into `arrayBuffer` and a `Uint8Array` only when the section is opened. Render with Canvas 2D `ImageData` using nearest or bilinear sampling. WebGL is not required.
- Publishing needs an explicit **`--confirm-derived-publication`** flag. Without it the script refuses to write. This matches the README requirement to confirm that derived medical images may be published before deploy.
- `--check` mode: the dataset is git-ignored and absent in CI. `--check` must therefore validate `volume.json` against the `.bin` sizes and hashes recorded in `manifest.json`, plus the `structural_anomaly.npz` hash, which is tracked. When `dataset/MRI-with-electrodes/DCM` exists locally, it must also check that the volumes match a fresh export.
- Update `manifest.json`: keep `dicom_source_published: false` and add `derived_mri_volume_published: true`, `derived_mri_spacing_mm` and the file hashes. Add the new script to the `paths:` and `check` steps in both workflows.

### 6.3 Code layout
- `docs/js/volume-core.js` (pure, Node-tested): slice extraction per axis, index↔mm↔patient conversions using the affine, window/level LUT, overlay compositing, and segment-vs-slice projection and clipping for electrodes.
- `docs/js/dicom-viewer.js`: DOM, canvas and events. Put the section between 02 Clusters and 03 Graph, or as a new numbered section, and add it to the nav.

---

## 7. Tests and acceptance criteria

Extend `npm test`, `pytest` and the export `--check` steps so that CI stays green.

**Node, pure functions:**
- `time-axis.js`: `toT(toX(t)) ≈ t`, zoom keeps the anchor fixed, and clamping holds.
- `graph-core.thresholdSweep` matches `buildProximityGraph` at sampled thresholds.
- `volume-core.js`: round trip of index → patient → index, slice dimensions per axis, and electrode-segment clipping.
- `filter-core.js`: a band-pass at the centre frequency has gain ≈ 1.

**Playwright, in `browser.test.mjs`, in both RU and EN, and in light and dark:**
1. **Sync**: zooming the trace by wheel changes the `data-t0`/`data-t1` attributes that every CWT and band-power row exposes, to the same values. Moving the brush does the same. The crosshair x is identical in every row.
2. Clicking a trace lane changes the active channel and the scalogram row label.
3. Changing the mother wavelet recomputes. Zooming afterwards uses the cache: no new worker message, which tests can count through a `data-cwt-computations` counter.
4. Clicking a channel in recruitment activates it in sEEG and sets the window to its onset ±5 s.
5. In the DICOM viewer: the axial slider changes `z` in the title, ◀/▶ step by one, wheel steps, clicking in axial moves the coronal and sagittal indices, toggling an overlay checkbox changes canvas pixels, and "go to cluster asym_0" puts the crosshair at `peak_voxel_kij`.
6. Every new dual slider, checkbox and listbox survives a permalink reload and appears in exported state.
7. There are still **zero external requests and zero console errors**. The initial page load does **not** fetch `seeg-wavelet.json` or `data/mri/*` until their sections are approached.

**Python:**
- `tests/test_mri_volume_export.py`: no DICOM tag values in the outputs, the refusal without `--confirm-derived-publication`, and `--check` passing without the dataset.

**Definition of done:** all checks pass locally with the commands in `docs/README.md` (updated for the new scripts and sections), the site works when served with `python3 -m http.server --directory docs`, and `docs/README.md` gains short RU documentation of the new sections, controls and limitations.

## 8. Non-goals

- No recomputation of the analysis pipeline in the browser. Recruitment, clusters, anomaly maps and candidates stay frozen. Only display, the proximity graph, the CWT and the display filter run client-side, as today.
- No true oblique MPR or 3D volume rendering. A 3D electrode or cluster scene can be proposed later as a separate task.
- No new "detection" claims. Any new chart that could look like a detector must carry the same "display, not detection" caption.

## 9. Suggested order of work (one commit per step, tests green at each)

1. `controls.js` and `time-axis.js`, with tests.
2. The synced sEEG/CWT stack, with caching and lazy loading (§5).
3. Recruitment controls and charts, and the 06→07 linking.
4. Graph, cluster and hemisphere charts and controls.
5. The electrodes exporter and its chart.
6. The MRI volume exporter with privacy tests, then the DICOM viewer section.
7. Documentation, the manifest, the workflow paths, and a final Playwright pass in both languages and themes.
