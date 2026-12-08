// Shared, immutable time axis for every synchronized row (traces, scalograms, band power).

export function niceStep(span, target = 8) {
  if (!(span > 0)) return 1;
  const raw = span / Math.max(1, target);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const residual = raw / magnitude;
  const nice = residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 5 ? 5 : 10;
  return nice * magnitude;
}

export function niceTicks(start, end, target = 8) {
  const step = niceStep(end - start, target);
  const first = Math.ceil(start / step - 1e-9) * step;
  const ticks = [];
  for (let value = first; value <= end + step * 1e-9; value += step) {
    ticks.push(Math.abs(value) < step * 1e-9 ? 0 : Number(value.toFixed(10)));
  }
  return ticks;
}

function clampDomain([t0, t1], [lo, hi], minSpan) {
  let span = Math.min(Math.max(t1 - t0, minSpan), hi - lo);
  let start = t0;
  if (t1 - t0 < minSpan) start = (t0 + t1) / 2 - span / 2;
  start = Math.min(Math.max(start, lo), hi - span);
  return [start, start + span];
}

export function createTimeAxis({ domain, range, limits = domain, minSpan = 0.05 }) {
  if (!(limits[1] > limits[0]) || !(range[1] > range[0])) throw new RangeError("Invalid time axis");
  const [t0, t1] = clampDomain(domain, limits, minSpan);
  const [x0, x1] = range;
  const scale = (x1 - x0) / (t1 - t0);
  const axis = {
    domain: [t0, t1],
    range: [x0, x1],
    limits: [...limits],
    minSpan,
    span: t1 - t0,
    toX: (t) => x0 + (t - t0) * scale,
    toT: (x) => t0 + (x - x0) / scale,
    ticks: (target = 8) => niceTicks(t0, t1, target),
    withDomain: (next) => createTimeAxis({ domain: next, range, limits, minSpan }),
    withRange: (next) => createTimeAxis({ domain: [t0, t1], range: next, limits, minSpan }),
    zoom: (factor, anchorT = (t0 + t1) / 2) => {
      // factor > 1 zooms in; the anchor time keeps its screen position when not clamped.
      const nextSpan = (t1 - t0) / factor;
      const fraction = (anchorT - t0) / (t1 - t0);
      const start = anchorT - fraction * nextSpan;
      return axis.withDomain([start, start + nextSpan]);
    },
    pan: (dt) => axis.withDomain([t0 + dt, t1 + dt]),
    reset: () => axis.withDomain(limits),
  };
  return axis;
}
