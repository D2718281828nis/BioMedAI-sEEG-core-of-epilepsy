// sEEG preprocessing for viewing: re-reference -> detrend -> mains notch -> band-pass.
// All steps are linear, run per channel on the browser copy of the raw samples, and are
// shared by the traces, the CWT and band power. Nothing here changes the exported data.

import { bandpassZeroPhase, notchZeroPhase } from "./filter-core.js";

export const REFERENCES = ["none", "car", "shaft", "bipolar"];
export const DETRENDS = ["none", "mean", "linear"];

export const shaftOf = (id) => id.replace(/^EEG\s+/, "").replace(/\d+$/, "");
export const contactOf = (id) => Number((id.match(/(\d+)$/) ?? [0, NaN])[1]);

export function detrend(values, mode = "linear") {
  const n = values.length;
  const out = Float64Array.from(values);
  if (mode === "none" || !n) return out;
  let mean = 0;
  for (let i = 0; i < n; i += 1) mean += values[i];
  mean /= n;
  if (mode === "mean" || n < 2) {
    for (let i = 0; i < n; i += 1) out[i] -= mean;
    return out;
  }
  // Least-squares line through (i, x_i).
  const centre = (n - 1) / 2;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i += 1) {
    sxy += (i - centre) * (values[i] - mean);
    sxx += (i - centre) * (i - centre);
  }
  const slope = sxy / sxx;
  for (let i = 0; i < n; i += 1) out[i] = values[i] - mean - slope * (i - centre);
  return out;
}

function meanOf(channels) {
  const n = channels[0].values_uv.length;
  const mean = new Float64Array(n);
  for (const channel of channels) {
    const values = channel.values_uv;
    for (let i = 0; i < n; i += 1) mean[i] += values[i];
  }
  for (let i = 0; i < n; i += 1) mean[i] /= channels.length;
  return mean;
}

// Bipolar partner: the next contact on the same shaft, otherwise the previous one.
export function bipolarPartner(channel, channels) {
  const shaft = shaftOf(channel.id);
  const contact = contactOf(channel.id);
  const sameShaft = channels.filter((other) => other.id !== channel.id && shaftOf(other.id) === shaft && Number.isFinite(contactOf(other.id)));
  return sameShaft.find((other) => contactOf(other.id) === contact + 1)
    ?? sameShaft.find((other) => contactOf(other.id) === contact - 1)
    ?? null;
}

export function referenceLabel(channel, channels, reference) {
  if (reference === "car") return `${channel.id} − CAR`;
  if (reference === "shaft") return `${channel.id} − ${shaftOf(channel.id)}̄`;
  if (reference === "bipolar") {
    const partner = bipolarPartner(channel, channels);
    return partner ? `${channel.id}−${partner.id.replace(/^EEG\s+/, "")}` : channel.id;
  }
  return channel.id;
}

// Creates a memoising preprocessor over one recording.
export function createPreprocessor(channels, sfreq, { cacheSize = 128 } = {}) {
  const means = new Map();
  const cache = new Map();
  const reference = (channel, mode) => {
    if (mode === "none") return channel.values_uv;
    let subtract = null;
    if (mode === "car") {
      if (!means.has("car")) means.set("car", meanOf(channels));
      subtract = means.get("car");
    } else if (mode === "shaft") {
      const key = `shaft:${shaftOf(channel.id)}`;
      if (!means.has(key)) means.set(key, meanOf(channels.filter((other) => shaftOf(other.id) === shaftOf(channel.id))));
      subtract = means.get(key);
    } else if (mode === "bipolar") {
      subtract = bipolarPartner(channel, channels)?.values_uv ?? null;
    }
    if (!subtract) return channel.values_uv;
    const out = new Float64Array(channel.values_uv.length);
    for (let i = 0; i < out.length; i += 1) out[i] = channel.values_uv[i] - subtract[i];
    return out;
  };
  return {
    key(options) {
      const { reref, detrend: mode, notch, harmonics, bp, bpLow, bpHigh } = options;
      return `${reref}|${mode}|${notch ? `${notch}${harmonics ? "h" : ""}` : "0"}|${bp ? `${bpLow}-${bpHigh}` : "raw"}`;
    },
    process(channel, options) {
      const key = `${channel.id}|${this.key(options)}`;
      if (cache.has(key)) {
        const hit = cache.get(key);
        cache.delete(key);
        cache.set(key, hit);
        return hit;
      }
      let signal = reference(channel, options.reref);
      signal = detrend(signal, options.detrend);
      if (options.notch) {
        const frequencies = [];
        for (let f = options.notch; f < sfreq / 2; f += options.notch) {
          frequencies.push(f);
          if (!options.harmonics) break;
        }
        signal = notchZeroPhase(signal, sfreq, frequencies);
      }
      if (options.bp) signal = bandpassZeroPhase(signal, sfreq, options.bpLow, options.bpHigh);
      cache.set(key, signal);
      while (cache.size > cacheSize) cache.delete(cache.keys().next().value);
      return signal;
    },
  };
}

// 99.5th percentile of |x - median| / scale: robust amplitude used to size a trace lane
// so that one artifact spike does not flatten the rest of the trace.
export function robustAmplitude(values, first, last, median, scale, percentile = 0.995) {
  const stride = Math.max(1, Math.floor((last - first + 1) / 6000));
  const sample = [];
  for (let i = first; i <= last; i += stride) sample.push(Math.abs((values[i] - median) / scale));
  if (!sample.length) return 1e-9;
  sample.sort((a, b) => a - b);
  return Math.max(sample[Math.min(sample.length - 1, Math.floor(percentile * (sample.length - 1)))], 1e-9);
}
