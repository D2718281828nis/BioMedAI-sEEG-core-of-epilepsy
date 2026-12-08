import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { chromium } from "playwright";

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
  }, value);
};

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
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("request", (request) => {
    if (!request.url().startsWith(BASE) && !request.url().startsWith("blob:")) externalRequests.push(request.url());
  });

  await page.goto(`${BASE}/?lang=ru`);
  await page.waitForFunction(() => document.querySelectorAll("#cluster-table tbody tr[data-cluster]").length === 10);
  check((await page.locator("html").getAttribute("lang")) === "ru", "Russian is the default language");
  check((await page.locator("#li-value").textContent()).replace("−", "-").includes("-0,109738"), "LI is computed in the browser");
  check((await page.locator("#graph-stats .stat-box strong").nth(0).textContent()) === "9", "Default graph has nine edges");
  check((await page.locator("#graph-stats .stat-box strong").nth(1).textContent()) === "4", "Default graph has four components");
  check((await page.locator("#view-axial img").getAttribute("src")).includes("asym_0-axial.png"), "Default MRI view belongs to asym_0");

  await page.locator('tr[data-cluster="het_0"]').click();
  check((await page.locator("#cluster-detail").textContent()).includes("het_0"), "Cluster table selects het_0");
  check((await page.locator("#view-coronal img").getAttribute("src")).includes("het_0-coronal.png"), "Cluster selection updates MRI image");
  check((await page.locator("#view-axial .depth-list span").count()) === 10, "Per-node depths are available");

  await page.locator("#channel-filter").selectOption("heterogeneity");
  check((await page.locator("#cluster-table tbody tr[data-cluster]").count()) === 5, "Channel filter selects five heterogeneity clusters");
  await page.locator("#side-filter").selectOption("left");
  check((await page.locator("#cluster-table tbody tr[data-cluster]").count()) === 4, "Side filter selects four left heterogeneity clusters");
  await page.locator("#min-voxels").fill("14");
  check((await page.locator("#cluster-table tbody tr[data-cluster]").count()) === 1, "Minimum voxel filter works");
  await page.locator("#channel-filter").selectOption("all");
  await page.locator("#side-filter").selectOption("all");
  await page.locator("#min-voxels").fill("0");
  await page.locator("#node-search").fill("asym_2");
  check((await page.locator("#cluster-table tbody tr[data-cluster]").count()) === 1, "Node search filters the table");
  check((await page.locator('g[data-node="asym_2"]').getAttribute("opacity")) === "1", "Searched graph node remains visible");
  await page.locator("#node-search").fill("");

  await setRange(page, "#distance-threshold", 0);
  check((await page.locator("#graph-stats .stat-box strong").nth(0).textContent()) === "0", "Zero threshold removes all edges");
  await page.locator("#reset-graph").click();
  check((await page.locator("#graph-stats .stat-box strong").nth(0).textContent()) === "9", "Reset restores nine edges");
  await setRange(page, "#top-k", 1);
  check(new URL(page.url()).searchParams.get("k") === "1", "Top-k is serialized in the permalink");
  await page.locator("#reset-graph").click();
  await page.locator('g[data-node="asym_2"]').click();
  check((await page.locator("#cluster-detail").textContent()).includes("asym_2"), "Graph selection synchronizes cluster details");

  await page.locator("#montage-select").selectOption("bipolar");
  check((await page.locator("#candidate-table tbody tr").count()) === 5, "Bipolar montage has five candidates");
  await page.locator("#montage-select").selectOption("none");
  check((await page.locator("#candidate-table tbody tr").count()) === 2, "Native montage has two candidates");
  check((await page.locator("#overlap-count").textContent()) === "0", "Annotation overlap is shown as zero");

  await page.locator('[data-evidence="voxel"]').click();
  check((await page.locator("#implant-correlation").textContent()).includes("0,0178469"), "Voxel-wise implant correlation is shown");
  await page.locator('[data-evidence="coarse"]').click();
  await page.locator("#language-toggle").click();
  check((await page.locator("html").getAttribute("lang")) === "en", "Language switches to English");
  check((await page.locator("#cluster-detail").textContent()).includes("asym_2"), "Language switch preserves selected cluster");
  await page.locator("#theme-toggle").click();
  check((await page.locator("html").getAttribute("data-theme")) === "dark", "Dark theme is applied");

  await setRange(page, "#distance-threshold", 55);
  await setRange(page, "#top-k", 2);
  await page.locator('tr[data-cluster="asym_3"]').focus();
  await page.keyboard.press("Enter");
  check((await page.locator("#cluster-detail").textContent()).includes("asym_3"), "Keyboard selection works");
  const permalink = page.url();
  await page.goto(permalink);
  await page.waitForFunction(() => document.querySelector("#cluster-detail")?.textContent.includes("asym_3"));
  check((await page.locator("#distance-threshold").inputValue()) === "55", "Permalink restores threshold");
  check((await page.locator("#top-k").inputValue()) === "2", "Permalink restores top-k");
  check((await page.locator("#montage-select").inputValue()) === "none", "Permalink restores montage");
  check((await page.locator("html").getAttribute("lang")) === "en", "Permalink restores language");
  check((await page.locator("html").getAttribute("data-theme")) === "dark", "Permalink restores theme");

  const downloadPromise = page.waitForEvent("download");
  await page.locator("#export-state").click();
  const download = await downloadPromise;
  check(download.suggestedFilename() === "seeg-mri-lab-state.json", "State export downloads JSON");

  await page.waitForFunction(() => document.querySelector("#cwt-a-canvas")?.dataset.computed === "true");
  check((await page.locator("#seeg-channels option").count()) === 100, "Raw sEEG export provides all 100 non-MKR channels");
  check((await page.locator("#seeg-trace path").count()) === 4, "Four raw sEEG traces are rendered");
  check((await page.locator("#cwt-a-markers .marker-card").count()) === 5, "CWT-A shows three annotations, global tau, and channel recruitment");
  check((await page.locator("#compute-cwt-d").count()) === 0, "CWT-D is removed from the page");
  for (const mother of ["mexh", "gaus1"]) {
    await page.locator("#cwt-mother").selectOption(mother);
    await page.waitForFunction(() => document.querySelector("#cwt-a-canvas")?.dataset.computed === "true");
    check((await page.locator("#cwt-mother").inputValue()) === mother, `CWT-A recomputes with ${mother}`);
  }
  check((await page.locator("#cwt-a-canvas").evaluate((canvas) => canvas.width)) === 960, "CWT-A scalogram canvas is rendered");
  await page.locator("#cwt-a-channel").selectOption("EEG R10");
  await page.waitForFunction(() => document.querySelector("#cwt-a-canvas")?.dataset.computed === "true");
  check((await page.locator("#cwt-a-status").textContent()).includes("EEG R10"), "CWT-A computes a channel outside the original A/D subset");
  await page.waitForFunction(() => document.querySelector("#recruitment-canvas")?.dataset.ready === "true");
  check((await page.locator("#recruitment-canvas").getAttribute("data-rows")) === "97", "Recruitment starts with all 97 channels");
  await page.locator("#recruitment-role").selectOption("earliest");
  check((await page.locator("#recruitment-table tbody tr").count()) === 5, "Recruitment earliest filter selects five channels");
  await page.locator("#recruitment-reset").click();
  check((await page.locator("#recruitment-table tbody tr").count()) === 97, "Recruitment reset restores all channels");
  await page.locator("#recruitment-search").fill("EEG R1");
  await page.locator('tr[data-recruitment-channel="EEG R1"]').click();
  check((await page.locator("#recruitment-detail").textContent()).includes("EEG R1"), "Recruitment table and details are synchronized");
  await page.locator("#recruitment-reset").click();

  await page.setViewportSize({ width: 360, height: 780 });
  const dimensions = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, inner: window.innerWidth }));
  check(dimensions.scroll <= dimensions.inner, `No horizontal overflow at 360 px (${dimensions.scroll}/${dimensions.inner})`);
  check(errors.length === 0, `No browser errors: ${errors.join(" | ")}`);
  check(externalRequests.length === 0, `No external requests: ${externalRequests.join(" | ")}`);
  console.log(`Browser checks passed: ${checks}`);
} finally {
  if (browser) await browser.close();
  server.kill("SIGTERM");
}
