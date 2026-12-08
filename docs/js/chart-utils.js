// Small hand-written chart helpers shared by the sections (no external libraries).
import { niceTicks } from "./time-axis.js";

export { niceTicks };

const STOPS = {
  inferno: [[0, 0, 4], [40, 11, 84], [86, 28, 129], [137, 49, 125], [183, 65, 105], [221, 87, 70], [245, 132, 38], [252, 194, 100], [252, 255, 164]],
  viridis: [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [110, 206, 88], [181, 222, 43], [253, 231, 37]],
  diverging: [[33, 102, 172], [103, 169, 207], [209, 229, 240], [247, 247, 247], [253, 219, 199], [239, 138, 98], [178, 24, 43]],
  gray: [[0, 0, 0], [255, 255, 255]],
  bone: [[0, 0, 0], [84, 84, 116], [169, 200, 200], [255, 255, 255]],
};

export const COLORMAPS = Object.keys(STOPS);

export function colormap(name = "inferno") {
  const stops = STOPS[name] ?? STOPS.inferno;
  return (value) => {
    const scaled = Math.max(0, Math.min(0.999999, Number.isFinite(value) ? value : 0)) * (stops.length - 1);
    const index = Math.floor(scaled);
    const fraction = scaled - index;
    const left = stops[index];
    const right = stops[Math.min(index + 1, stops.length - 1)];
    return [0, 1, 2].map((axis) => Math.round(left[axis] + (right[axis] - left[axis]) * fraction));
  };
}

export function colormapLut(name) {
  const lookup = colormap(name);
  const lut = new Uint8Array(256 * 3);
  for (let value = 0; value < 256; value += 1) lut.set(lookup(value / 255), value * 3);
  return lut;
}

export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function linearScale([d0, d1], [r0, r1]) {
  const span = d1 - d0 || 1;
  return (value) => r0 + (value - d0) / span * (r1 - r0);
}

export function esc(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[character]));
}

let tooltip;
export function showTooltip(event, html) {
  if (!tooltip) {
    tooltip = document.createElement("div");
    tooltip.className = "chart-tooltip";
    tooltip.setAttribute("role", "tooltip");
    document.body.append(tooltip);
  }
  tooltip.innerHTML = html;
  tooltip.hidden = false;
  const x = Math.min(window.innerWidth - tooltip.offsetWidth - 8, event.clientX + 14);
  tooltip.style.left = `${Math.max(4, x)}px`;
  tooltip.style.top = `${event.clientY + 14}px`;
}

export function hideTooltip() {
  if (tooltip) tooltip.hidden = true;
}

// Bind tooltips to every element with data-tip inside a container (SVG or HTML).
export function bindTooltips(container) {
  container.querySelectorAll("[data-tip]").forEach((element) => {
    element.addEventListener("mousemove", (event) => showTooltip(event, element.dataset.tip));
    element.addEventListener("mouseleave", hideTooltip);
    element.addEventListener("focus", () => {
      const box = element.getBoundingClientRect();
      showTooltip({ clientX: box.right, clientY: box.top }, element.dataset.tip);
    });
    element.addEventListener("blur", hideTooltip);
  });
}

// Canvas sized in CSS pixels with a device-pixel-ratio backing store.
export function prepareCanvas(canvas, cssWidth, cssHeight) {
  const ratio = window.devicePixelRatio || 1;
  canvas.style.width = `${cssWidth}px`;
  canvas.style.height = `${cssHeight}px`;
  const width = Math.round(cssWidth * ratio);
  const height = Math.round(cssHeight * ratio);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return context;
}

export function svgAxisY(scale, ticks, x, format, width = 0) {
  return ticks.map((tick) => `<g class="axis-tick"><line x1="${x}" x2="${x + width}" y1="${scale(tick)}" y2="${scale(tick)}" class="grid-line"/><text x="${x - 6}" y="${scale(tick) + 4}" text-anchor="end">${format(tick)}</text></g>`).join("");
}

export function svgAxisX(scale, ticks, y, format, height = 0) {
  return ticks.map((tick) => `<g class="axis-tick"><line x1="${scale(tick)}" x2="${scale(tick)}" y1="${y - height}" y2="${y}" class="grid-line"/><text x="${scale(tick)}" y="${y + 15}" text-anchor="middle">${format(tick)}</text></g>`).join("");
}
