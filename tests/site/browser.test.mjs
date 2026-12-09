import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { chromium } from "playwright";
import { routeMriFixture } from "./mri-fixture.mjs";

const PORT = 8765;
const BASE = `http://127.0.0.1:${PORT}`;
const server = spawn("python3", ["-m", "http.server", String(PORT), "--bind", "127.0.0.1", "--directory", "docs"], {
  stdio: "ignore",
});
let browser;
let checks = 0;
const check = (condition, message) => {
  assert.ok(condition, message);
  checks += 1;
};
const setRange = async (page, selector, value) => {
  await page.locator(selector).evaluate((element, next) => {
    element.value = String(next);
    element.dispatchEvent(new Event("input", { bubbles: true }));
    element.dispatchEvent(new Event("change", { bubbles: true }));
  }, value);
};
const setCheckbox = async (page, group, value, checked) => {
  const box = page.locator(`#${group} input[type="checkbox"][value="${value}"]`);
  if ((await box.isChecked()) !== checked) await box.click();
};
const rowCount = (page) => page.locator("#cluster-table tbody tr[data-cluster]").count();
const stackDomain = (page) => page.locator("#seeg-stack").evaluate((stack) => ({
  stack: [Number(stack.dataset.t0), Number(stack.dataset.t1)],
  rows: [...stack.querySelectorAll(".sync-row[data-t0]")].map((row) => [Number(row.dataset.t0), Number(row.dataset.t1)]),
  computations: Number(stack.dataset.cwtComputations || 0),
  active: stack.dataset.active,
}));
const waitCwtIdle = (page) => page.waitForFunction(() => {
  const stack = document.querySelector("#seeg-stack");
  return stack?.dataset.ready === "true" && stack.dataset.cwtPending === "0"
    && [...document.querySelectorAll("#seeg-scalogram-rows canvas")].every((canvas) => canvas.dataset.computed === "true");
}, null, { timeout: 60000 });

try {
  for (let attempt = 0; attempt < 50; attempt += 1) {
    try {
      const response = await fetch(BASE);
      if (response.ok) break;
    } catch {
      // The static server is still starting.
    }
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  browser = await chromium.launch({ headless: true, args: ["--no-sandbox"] });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  const externalRequests = [];
  const dataRequests = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("request", (request) => {
    const url = request.url();
    if (!url.startsWith(BASE) && !url.startsWith("blob:") && !url.startsWith("data:")) externalRequests.push(url);
    if (url.startsWith(`${BASE}/data/`)) dataRequests.push(url.slice(BASE.length));
  });
  await routeMriFixture(page, BASE);
  const nextFrame = () => page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));

  // --- Initial load, lazy loading -------------------------------------------------
  await page.goto(`${BASE}/?lang=ru`);
  await page.waitForFunction(() => document.querySelectorAll("#cluster-table tbody tr[data-cluster]").length === 10);
  check((await page.locator("html").getAttribute("lang")) === "ru", "Russian is the default language");
  check((await page.locator("#li-value").textContent()).replace("−", "-").includes("-0,109738"), "LI is computed in the browser");
  check(!dataRequests.some((url) => url.includes("seeg") && !url.includes("recruitment")), `Raw sEEG is lazy (${dataRequests.join(" ")})`);
  check(!dataRequests.some((url) => url.includes("/data/mri/")), "MRI volume is lazy");
  check(!dataRequests.some((url) => url.includes("gnn.json")), "GNN data is lazy");
  check((await page.locator("#graph-stats .stat-box strong").nth(0).textContent()) === "9", "Default graph has nine edges");
  check((await page.locator("#graph-stats .stat-box strong").nth(1).textContent()) === "4", "Default graph has four components");
  check((await page.locator("#view-axial img").getAttribute("src")).includes("asym_0-axial.png"), "Default MRI card belongs to asym_0");

  // --- Section 01: hemisphere chart --------------------------------------------------
  check((await page.locator("#hemisphere-chart rect").count()) >= 4, "Hemisphere chart draws bars");
  check((await page.locator("#hemisphere-chart-table tbody tr").count()) >= 2, "Hemisphere chart has a table alternative");

  // --- Section 02: cluster filters ----------------------------------------------------
  await page.locator('tr[data-cluster="het_0"]').click();
  check((await page.locator("#cluster-detail").textContent()).includes("het_0"), "Cluster table selects het_0");
  check((await page.locator("#view-coronal img").getAttribute("src")).includes("het_0-coronal.png"), "Cluster selection updates MRI card");
  await setCheckbox(page, "channel-filter", "asymmetry", false);
  check((await rowCount(page)) === 5, "Channel checkbox selects five heterogeneity clusters");
  await setCheckbox(page, "side-filter", "right", false);
  check((await rowCount(page)) === 4, "Side checkbox selects four left heterogeneity clusters");
  await setRange(page, "#voxel-range-input-lo", 14);
  check((await rowCount(page)) === 1, "Voxel dual range filters clusters");
  check(new URL(page.url()).searchParams.has("vox"), "Voxel range is in the permalink");
  await page.locator("#channel-filter [data-action=all]").click();
  await page.locator("#side-filter [data-action=all]").click();
  await setRange(page, "#voxel-range-input-lo", await page.locator("#voxel-range-input-lo").getAttribute("min"));
  check((await rowCount(page)) === 10, "Filters restore all ten clusters");
  check((await page.locator("#cluster-scatter [data-cluster]").count()) === 10, "Scatter plot shows ten clusters");
  const scatterBox = await page.locator("#cluster-scatter").boundingBox();
  await page.mouse.move(scatterBox.x + scatterBox.width * 0.12, scatterBox.y + scatterBox.height * 0.05);
  await page.mouse.down();
  await page.mouse.move(scatterBox.x + scatterBox.width * 0.98, scatterBox.y + scatterBox.height * 0.85, { steps: 6 });
  await page.mouse.up();
  const brushed = await rowCount(page);
  check(brushed >= 1 && brushed <= 10, `Scatter brush filters the table (${brushed})`);
  await page.locator("#clear-brush").click();
  check((await rowCount(page)) === 10, "Clearing the brush restores the table");
  await page.locator("#node-search").fill("asym_2");
  check((await rowCount(page)) === 1, "Node search filters the table");
  await page.locator("#node-search").fill("");

  // --- Section 04: graph -----------------------------------------------------------------
  await setRange(page, "#distance-threshold", 0);
  check((await page.locator("#graph-stats .stat-box strong").nth(0).textContent()) === "0", "Zero threshold removes all edges");
  check((await page.locator("#threshold-sweep").getAttribute("data-current")).startsWith("0,"), "Threshold sweep follows the slider");
  await page.locator("#reset-graph").click();
  check((await page.locator("#graph-stats .stat-box strong").nth(0).textContent()) === "9", "Reset restores nine edges");
  await page.locator('[data-graph-view="matrix"]').click();
  check(await page.locator("#adjacency-matrix").isVisible(), "Adjacency matrix view is shown");
  check(!(await page.locator("#proximity-graph").isVisible()), "Node-link view is hidden in matrix mode");
  await page.locator('[data-graph-view="nodes"]').click();
  check((await page.locator("#degree-histogram rect").count()) >= 1, "Degree histogram is drawn");
  await page.locator('g[data-node="asym_2"]').click();
  check((await page.locator("#cluster-detail").textContent()).includes("asym_2"), "Graph selection synchronizes cluster details");

  // --- Section 06: temporal ----------------------------------------------------------------
  await page.locator("#montage-select").selectOption("bipolar");
  check((await page.locator("#candidate-table tbody tr").count()) === 5, "Bipolar montage has five candidates");
  await page.locator("#montage-select").selectOption("none");
  check((await page.locator("#candidate-table tbody tr").count()) === 2, "Native montage has two candidates");
  check((await page.locator("#overlap-count").textContent()) === "0", "Annotation overlap is shown as zero");
  await page.locator('[data-evidence="voxel"]').click();
  check((await page.locator("#implant-correlation").textContent()).includes("0,0178469"), "Voxel-wise implant correlation is shown");
  await page.locator('[data-evidence="coarse"]').click();

  // --- Section 03: MRI viewer (synthetic fixture) --------------------------------------
  await page.locator("#mri-viewer").scrollIntoViewIfNeeded();
  await page.waitForFunction(() => document.querySelector("#mri-viewer-grid")?.dataset.ready === "true", null, { timeout: 30000 });
  const axialSlice = async () => Number(await page.locator("#mri-canvas-axial").getAttribute("data-slice"));
  const startSlice = await axialSlice();
  await page.locator("#mri-next-axial").click();
  await nextFrame();
  check((await axialSlice()) === startSlice + 1, "▶ steps the axial slice");
  await page.locator("#mri-prev-axial").click();
  await nextFrame();
  check((await axialSlice()) === startSlice, "◀ steps the axial slice back");
  await setRange(page, "#mri-slider-axial", 20);
  await nextFrame();
  check((await axialSlice()) === 20, "Axial slider sets the slice");
  await page.locator("#mri-canvas-axial").hover();
  await page.mouse.wheel(0, 120);
  await nextFrame();
  check((await axialSlice()) !== 20, "Wheel steps the slice");
  const crossBefore = await page.locator("#mri-canvas-coronal").getAttribute("data-crosshair");
  const coronalBox = await page.locator("#mri-canvas-coronal").boundingBox();
  await page.mouse.click(coronalBox.x + coronalBox.width * 0.3, coronalBox.y + coronalBox.height * 0.4);
  await nextFrame();
  check((await page.locator("#mri-canvas-coronal").getAttribute("data-crosshair")) !== crossBefore, "Click moves the crosshair");
  const pixelSum = () => page.locator("#mri-canvas-axial").evaluate((canvas) => {
    const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    let red = 0;
    for (let i = 0; i < pixels.length; i += 4) red += pixels[i] - pixels[i + 2];
    return red;
  });
  const plainSum = await pixelSum();
  await page.locator("#mri-overlay-anomaly").check();
  await nextFrame();
  check((await pixelSum()) !== plainSum, "Anomaly overlay changes rendered pixels");
  await page.locator("#mri-jump-cluster").selectOption("asym_0");
  await nextFrame();
  check((await page.locator("#mri-readout").textContent()).length > 0, "Jump to asym_0 updates the readout");
  check(new URL(page.url()).searchParams.has("mpos"), "MRI position is in the permalink");

  // --- Section 07: recruitment ---------------------------------------------------------
  await page.locator("#edf-recruitment").scrollIntoViewIfNeeded();
  await page.waitForFunction(() => document.querySelector("#recruitment-canvas")?.dataset.ready === "true");
  check((await page.locator("#recruitment-canvas").getAttribute("data-rows")) === "97", "Recruitment starts with all 97 channels");
  await page.locator("#recruitment-roles [data-action=none]").click();
  await setCheckbox(page, "recruitment-roles", "earliest", true);
  check((await page.locator("#recruitment-table tbody tr").count()) === 5, "Recruitment role checkbox selects five earliest channels");
  await page.locator("#recruitment-reset").click();
  check((await page.locator("#recruitment-table tbody tr").count()) === 97, "Recruitment reset restores all channels");
  check((await page.locator("#recruitment-raster [data-channel]").count()) > 0, "Recruitment raster is drawn");
  check((await page.locator("#recruitment-shaft-table tbody tr").count()) > 0, "Shaft summary is drawn");

  // --- Section 08: synced sEEG stack ---------------------------------------------------
  await page.locator("#seeg-wavelet").scrollIntoViewIfNeeded();
  await waitCwtIdle(page);
  let domain = await stackDomain(page);
  check(domain.rows.length >= 3, `Synced rows expose the time domain (${domain.rows.length})`);
  check(domain.rows.every(([a, b]) => a === domain.stack[0] && b === domain.stack[1]), "All rows share the initial domain");
  const computationsBefore = domain.computations;
  const traceBox = await page.locator("#seeg-row-traces").boundingBox();
  await page.mouse.move(traceBox.x + traceBox.width * 0.5, traceBox.y + traceBox.height * 0.5);
  await page.mouse.wheel(0, -240);
  await page.waitForFunction((span) => {
    const stack = document.querySelector("#seeg-stack");
    return Number(stack.dataset.t1) - Number(stack.dataset.t0) < span - 1e-6;
  }, domain.stack[1] - domain.stack[0]);
  await page.waitForTimeout(200);
  domain = await stackDomain(page);
  check(domain.rows.every(([a, b]) => a === domain.stack[0] && b === domain.stack[1]), "Wheel zoom changes every row identically");
  check(domain.computations === computationsBefore, "Zoom reuses cached CWT (no recompute)");
  await page.mouse.move(traceBox.x + traceBox.width * 0.6, traceBox.y + traceBox.height * 0.5);
  check((await page.locator("#seeg-stack").getAttribute("data-crosshair-t")) !== null, "Crosshair follows the pointer");
  await page.locator("#seeg-stack").dblclick({ position: { x: traceBox.width * 0.5, y: 20 } });
  await page.waitForTimeout(200);
  const resetDomain = await stackDomain(page);
  check(resetDomain.stack[1] - resetDomain.stack[0] > domain.stack[1] - domain.stack[0], "Double-click resets the zoom");
  const lanes = Number(await page.locator("#seeg-row-traces").getAttribute("data-lanes"));
  const activeBefore = resetDomain.active;
  const laneBox = await page.locator("#seeg-row-traces").boundingBox();
  for (let lane = 0; lane < lanes; lane += 1) {
    await page.mouse.click(laneBox.x + laneBox.width * 0.5, laneBox.y + (lane + 0.5) * (laneBox.height / lanes));
    await nextFrame();
    if ((await page.locator("#seeg-stack").getAttribute("data-active")) !== activeBefore) break;
  }
  check((await page.locator("#seeg-stack").getAttribute("data-active")) !== activeBefore, "Clicking a trace lane changes the active channel");
  await page.locator("#cwt-mother").selectOption("mexh");
  await waitCwtIdle(page);
  check((await stackDomain(page)).computations > computationsBefore, "Changing the mother wavelet recomputes CWT");
  const scalogramPixels = () => page.locator("#seeg-scalogram-rows canvas").first().evaluate((canvas) => {
    const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    let hash = 0;
    for (let i = 0; i < pixels.length; i += 97) hash = (hash * 31 + pixels[i]) >>> 0;
    return hash;
  });
  const beforeFilter = { pixels: await scalogramPixels(), computations: (await stackDomain(page)).computations };
  await page.locator("#seeg-bp-low").fill("30");
  await page.locator("#seeg-bp-high").fill("60");
  await page.locator("#seeg-bp-high").dispatchEvent("change");
  if (!(await page.locator("#seeg-bp").isChecked())) await page.locator("#seeg-bp").check();
  await waitCwtIdle(page);
  await nextFrame();
  check((await stackDomain(page)).computations > beforeFilter.computations, "Band-pass filter recomputes the CWT");
  check((await scalogramPixels()) !== beforeFilter.pixels, "Band-pass filter changes the scalogram");
  await page.locator("#seeg-bp").uncheck();
  await waitCwtIdle(page);
  const beforeReref = { pixels: await scalogramPixels(), computations: (await stackDomain(page)).computations };
  await page.locator("#seeg-reref").selectOption("bipolar");
  await waitCwtIdle(page);
  await nextFrame();
  check((await stackDomain(page)).computations > beforeReref.computations, "Bipolar re-reference recomputes the CWT");
  check((await scalogramPixels()) !== beforeReref.pixels, "Bipolar re-reference changes the scalogram");
  check((await page.locator("#seeg-caption").textContent()).toLowerCase().includes("bipolar") || (await page.locator("#seeg-caption").textContent()).includes("биполяр"), "Caption lists the preprocessing chain");
  check(new URL(page.url()).searchParams.get("srr") === "bipolar", "Re-reference is in the permalink");
  await page.locator("#seeg-notch").selectOption("0");
  await waitCwtIdle(page);
  await page.locator("#seeg-notch").selectOption("50");
  await page.locator("#seeg-reref").selectOption("none");
  await waitCwtIdle(page);
  await page.locator("#cwt-mother").selectOption("db4");
  await waitCwtIdle(page);
  check((await page.locator("#seeg-caption").textContent()).includes("db4"), "db4 mother wavelet is computed and explained");
  await page.locator("#seeg-preset").click();
  await waitCwtIdle(page);
  check((await page.locator("#seeg-reref").inputValue()) === "bipolar" && (await page.locator("#seeg-bp").isChecked()), "Clinical-view preset applies preprocessing");
  await page.locator("#seeg-reref").selectOption("none");
  await page.locator("#seeg-bp").uncheck();
  await page.locator("#cwt-mother").selectOption("mexh");
  await waitCwtIdle(page);
  // Frequency / scale range: both inputs are linked and both recompute the scalogram.
  const beforeRange = { pixels: await scalogramPixels(), computations: (await stackDomain(page)).computations };
  await page.locator("#cwt-freq-min").fill("30");
  await page.locator("#cwt-freq-max").fill("40");
  await page.locator("#cwt-freq-max").dispatchEvent("change");
  await waitCwtIdle(page);
  await nextFrame();
  check((await stackDomain(page)).computations > beforeRange.computations, "Changing the frequency range recomputes the CWT");
  check((await scalogramPixels()) !== beforeRange.pixels, "Changing the frequency range changes the scalogram");
  const scaleMin = Number(await page.locator("#cwt-scale-min").inputValue());
  check(Math.abs(scaleMin - 0.25 * 256 / 40) < 0.01, `Scale min follows a = C·fs/f_max (${scaleMin})`);
  const beforeScale = { pixels: await scalogramPixels(), computations: (await stackDomain(page)).computations };
  await page.locator("#cwt-scale-min").fill("1");
  await page.locator("#cwt-scale-max").fill("16");
  await page.locator("#cwt-scale-max").dispatchEvent("change");
  await waitCwtIdle(page);
  await nextFrame();
  check((await page.locator("#cwt-freq-max").inputValue()) === "64" && (await page.locator("#cwt-freq-min").inputValue()) === "4", "Scale range 1–16 converts to 4–64 Hz for mexh");
  check((await stackDomain(page)).computations > beforeScale.computations, "Changing the scale range recomputes the CWT");
  check((await scalogramPixels()) !== beforeScale.pixels, "Changing the scale range changes the scalogram");
  check(new URL(page.url()).searchParams.get("sf")?.startsWith("4,64"), "Range is in the permalink");
  await page.locator("#cwt-freq-min").fill("2");
  await page.locator("#cwt-freq-max").fill("100");
  await page.locator("#cwt-freq-max").dispatchEvent("change");
  await waitCwtIdle(page);

  // --- Recruitment → sEEG link -------------------------------------------------------
  await page.locator("#edf-recruitment").scrollIntoViewIfNeeded();
  await page.locator("#recruitment-search").fill("EEG R1");
  await page.locator('tr[data-recruitment-channel="EEG R1"]').click();
  check((await page.locator("#recruitment-detail").textContent()).includes("EEG R1"), "Recruitment table and details are synchronized");
  await page.locator("#recruitment-open-seeg").click();
  await page.waitForFunction(() => document.querySelector("#seeg-stack")?.dataset.active === "EEG R1");
  const onset = await page.evaluate(async () => {
    const data = await (await fetch("data/edf-recruitment.json")).json();
    return data.channels.find((channel) => channel.id === "EEG R1").onset_latency_seconds;
  });
  domain = await stackDomain(page);
  if (Number.isFinite(onset)) {
    check(Math.abs((domain.stack[0] + domain.stack[1]) / 2 - onset) < 0.6, `sEEG window is centred on the EEG R1 onset (${domain.stack} vs ${onset})`);
  } else {
    check(domain.active === "EEG R1", "Recruitment link activates EEG R1");
  }
  await page.locator("#recruitment-reset").click();

  // --- Language, theme, permalink -------------------------------------------------------
  await page.locator("#language-toggle").click();
  check((await page.locator("html").getAttribute("lang")) === "en", "Language switches to English");
  check((await page.locator("#mri-title-axial").textContent()).startsWith("Axial"), "MRI titles are translated");
  await page.locator("#theme-toggle").click();
  check((await page.locator("html").getAttribute("data-theme")) === "dark", "Dark theme is applied");
  await setRange(page, "#distance-threshold", 55);
  await setRange(page, "#top-k", 2);
  await page.locator('tr[data-cluster="asym_3"]').focus();
  await page.keyboard.press("Enter");
  check((await page.locator("#cluster-detail").textContent()).includes("asym_3"), "Keyboard selection works");
  await page.waitForTimeout(400);
  const permalink = page.url();
  await page.goto(permalink);
  await page.waitForFunction(() => document.querySelector("#cluster-detail")?.textContent.includes("asym_3"));
  check((await page.locator("#distance-threshold").inputValue()) === "55", "Permalink restores threshold");
  check((await page.locator("#top-k").inputValue()) === "2", "Permalink restores top-k");
  check((await page.locator("#cwt-mother").inputValue()) === "mexh", "Permalink restores the mother wavelet");
  check((await page.locator("#mri-overlay-anomaly").isChecked()), "Permalink restores the MRI overlay");
  check((await page.locator("html").getAttribute("lang")) === "en", "Permalink restores language");
  check((await page.locator("html").getAttribute("data-theme")) === "dark", "Permalink restores theme");

  const downloadPromise = page.waitForEvent("download");
  await page.locator("#export-state").click();
  const download = await downloadPromise;
  check(download.suggestedFilename() === "seeg-mri-lab-state.json", "State export downloads JSON");

  // --- Section 09: GNN -----------------------------------------------------------------------
  await page.locator("#gnn").scrollIntoViewIfNeeded();
  await page.waitForFunction(() => document.querySelector("#gnn")?.dataset.ready === "true", null, { timeout: 30000 });
  check((await page.locator("#gnn-graph [data-gnn-node]").count()) === 98, "GNN graph draws 97 channels and PEAK");
  check((await page.locator("#gnn-receptive").getAttribute("data-counts")) === "1,5,97,97,97", "PEAK hub makes the whole graph reachable in two layers");
  await page.locator("#gnn-peak").uncheck();
  check((await page.locator("#gnn-graph [data-gnn-node]").count()) === 97, "Removing PEAK hides the hub node");
  check((await page.locator("#gnn-receptive").getAttribute("data-counts")) !== "1,5,97,97,97", "Without PEAK the receptive field grows more slowly");
  await page.locator("#gnn-peak").check();
  await page.locator("#gnn-node").selectOption("EEG CC8");
  check((await page.locator("#gnn-graph").getAttribute("data-selected")) === "EEG CC8", "Node select drives the graph");
  check((await page.locator("#gnn-node-detail").textContent()).includes("EEG CC8"), "Node detail follows the selection");
  check((await page.locator("#gnn-coef-table tbody tr").count()) >= 2, "GCN coefficient table lists neighbours and the self loop");
  await page.locator('[data-gnn-arch="gat"]').click();
  await setRange(page, "#gnn-layers", 3);
  await page.locator("#gnn-hidden").selectOption("8");
  await setRange(page, "#gnn-heads", 2);
  await page.locator("#gnn-residual").check();
  check((await page.locator("#gnn-param-total").textContent()).replace(/\D/g, "") === "1658", "GATv2 3x(8x2)+residual+DFA has 1658 parameters like the saved run");
  check((await page.locator("#gnn-arch-stats").textContent()).includes("DFA"), "Architecture is matched to the saved DFA runs");
  await page.locator("#gnn-dfa").uncheck();
  check((await page.locator("#gnn-param-total").textContent()).replace(/\D/g, "") === "1562", "Without DFA features the same model has 1562 parameters");
  await setRange(page, "#gnn-epochs", 40);
  await page.locator("#gnn-train").click();
  await page.waitForFunction(() => document.querySelector("#gnn-train-status")?.dataset.state === "done", null, { timeout: 60000 });
  check((await page.locator("#gnn-loss").getAttribute("data-epochs")) === "40", "Browser training runs the requested epochs");
  check((await page.locator("#gnn-confusion table").count()) === 2, "Training shows train and validation confusion matrices");
  check((await page.locator("#gnn-color").inputValue()) === "prediction", "Graph switches to predictions after training");
  await page.locator("#gnn-run").selectOption("baseline_overfit");
  check((await page.locator("#gnn-run-chart").getAttribute("data-run")) === "baseline_overfit", "Saved run select drives the run chart");
  check((await page.locator("#gnn-run-chart polyline").count()) === 2, "Single-split run shows train and val loss curves");
  check((await page.locator("#gnn-compare [data-gnn-run]").count()) === 8, "Comparison chart lists all eight saved runs");
  check(new URL(page.url()).searchParams.get("gar") === "gat" && new URL(page.url()).searchParams.get("grun") === "baseline_overfit", "GNN controls are in the permalink");
  const gnnUrl = page.url();
  const restored = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  await routeMriFixture(restored, BASE);
  await restored.goto(gnnUrl.replace(/#.*$/, "") + "#gnn");
  await restored.waitForFunction(() => document.querySelector("#gnn")?.dataset.ready === "true", null, { timeout: 30000 });
  check((await restored.locator("#gnn-param-total").textContent()).replace(/\D/g, "") === "1562", "Permalink restores the GNN architecture");
  check((await restored.locator("#gnn-graph").getAttribute("data-selected")) === "EEG CC8", "Permalink restores the selected GNN node");
  await restored.close();

  await page.setViewportSize({ width: 360, height: 780 });
  await page.waitForTimeout(300);
  const dimensions = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, inner: window.innerWidth }));
  check(dimensions.scroll <= dimensions.inner, `No horizontal overflow at 360 px (${dimensions.scroll}/${dimensions.inner})`);
  check(errors.length === 0, `No browser errors: ${errors.join(" | ")}`);
  check(externalRequests.length === 0, `No external requests: ${externalRequests.join(" | ")}`);

  // --- Placeholder without a published MRI volume ---------------------------------------
  const plain = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const plainErrors = [];
  plain.on("pageerror", (error) => plainErrors.push(error.message));
  await plain.goto(`${BASE}/?lang=en#mri-viewer`);
  await plain.locator("#mri-viewer").scrollIntoViewIfNeeded();
  await plain.waitForFunction(() => ["true", "placeholder"].includes(document.querySelector("#mri-viewer-grid")?.dataset.ready), null, { timeout: 30000 });
  const state = await plain.locator("#mri-viewer-grid").getAttribute("data-ready");
  const published = (await (await fetch(`${BASE}/data/mri/volume.json`)).status) === 200;
  if (published) check(state === "true", "Published MRI volume loads in the viewer");
  if (published) {
    const info = await plain.evaluate(async () => {
      const meta = await (await fetch("data/mri/volume.json")).json();
      return { shape: meta.grid.shape, dtype: meta.volumes.t1.dtype, slider: document.querySelector("#mri-window").max };
    });
    check(info.shape.join("x") === "192x256x256" && info.dtype === "uint16", `Published MRI is native-resolution uint16 (${info.shape} ${info.dtype})`);
    check(Number(info.slider) > 255, "Window slider spans the 16-bit intensity range");
  }
  else check(await plain.locator("#mri-placeholder").isVisible(), "Missing MRI volume shows the placeholder");
  check(plainErrors.length === 0, `No page errors with the real data: ${plainErrors.join(" | ")}`);
  console.log(`Browser checks passed: ${checks}`);
} finally {
  if (browser) await browser.close();
  server.kill("SIGTERM");
}
