export function nextPowerOfTwo(value) {
  let result = 1;
  while (result < value) result *= 2;
  return result;
}

export function fft(real, imaginary, inverse = false) {
  const n = real.length;
  if (n !== imaginary.length || n < 1 || (n & (n - 1)) !== 0) throw new RangeError("FFT length must be a power of two");
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imaginary[i], imaginary[j]] = [imaginary[j], imaginary[i]];
    }
  }
  for (let length = 2; length <= n; length *= 2) {
    const angle = (inverse ? 2 : -2) * Math.PI / length;
    const wReal = Math.cos(angle);
    const wImaginary = Math.sin(angle);
    for (let start = 0; start < n; start += length) {
      let wr = 1;
      let wi = 0;
      for (let offset = 0; offset < length / 2; offset += 1) {
        const even = start + offset;
        const odd = even + length / 2;
        const tr = real[odd] * wr - imaginary[odd] * wi;
        const ti = real[odd] * wi + imaginary[odd] * wr;
        real[odd] = real[even] - tr;
        imaginary[odd] = imaginary[even] - ti;
        real[even] += tr;
        imaginary[even] += ti;
        const nextWr = wr * wReal - wi * wImaginary;
        wi = wr * wImaginary + wi * wReal;
        wr = nextWr;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i += 1) {
      real[i] /= n;
      imaginary[i] /= n;
    }
  }
}

export function logarithmicFrequencies(minimum, maximum, count) {
  if (!(minimum > 0 && maximum > minimum && count >= 2)) throw new RangeError("Invalid frequency range");
  const low = Math.log(minimum);
  const high = Math.log(maximum);
  return Array.from({ length: count }, (_, index) => Math.exp(low + (high - low) * index / (count - 1)));
}

function robustLimits(power) {
  const stride = Math.max(1, Math.floor(power.length / 100000));
  const sample = [];
  for (let index = 0; index < power.length; index += stride) sample.push(power[index]);
  sample.sort((left, right) => left - right);
  const low = sample[Math.floor((sample.length - 1) * 0.02)];
  const high = sample[Math.floor((sample.length - 1) * 0.98)];
  return { low, high: high > low ? high : low + 1e-9 };
}

export const MOTHER_WAVELETS = {
  "cmor1.5-1.0": { label: "Morlet B=1.5, C=1.0", center: 1.0 },
  mexh: { label: "Mexican hat / Ricker", center: 0.25 },
  gaus1: { label: "Gaussian derivative m=1", center: 0.2 },
  db4: { label: "Daubechies db4", center: 0.7142857142857143 },
};

// scale2freq / freq2scale (as pywt.scale2frequency): f = C * fs / a, with a in samples and
// C the mother wavelet's centre frequency in cycles per unit time of psi.
export function scaleToFrequency(scale, mother, sfreq) {
  const center = MOTHER_WAVELETS[mother]?.center;
  if (center === undefined) throw new RangeError(`Unknown mother wavelet: ${mother}`);
  return center * sfreq / scale;
}

export function frequencyToScale(frequency, mother, sfreq) {
  const center = MOTHER_WAVELETS[mother]?.center;
  if (center === undefined) throw new RangeError(`Unknown mother wavelet: ${mother}`);
  return center * sfreq / frequency;
}

// 1-2-5 ticks inside [low, high] on a log axis; falls back to the end points for narrow ranges.
export function logTicks(low, high, maxTicks = 7) {
  const ticks = [];
  for (let decade = Math.floor(Math.log10(low)); decade <= Math.ceil(Math.log10(high)); decade += 1) {
    for (const mantissa of [1, 2, 5]) {
      const value = mantissa * 10 ** decade;
      if (value >= low * (1 - 1e-9) && value <= high * (1 + 1e-9)) ticks.push(value);
    }
  }
  if (ticks.length < 2) {
    const mid = Math.sqrt(low * high);
    return [low, mid, high].map((value) => Number(value.toPrecision(3)));
  }
  while (ticks.length > maxTicks) ticks.splice(1, 1);
  return ticks;
}

// Daubechies-4 reconstruction low-pass filter (8 taps, sum = sqrt 2), as in PyWavelets.
export const DB4_LOWPASS = [
  0.23037781330885523, 0.7148465705525415, 0.6308807679295904, -0.02798376941698385,
  -0.18703481171888114, 0.030841381835986965, 0.032883011666982945, -0.010597401784997278,
];

let db4Table = null;
// psi(t) of db4 on its support [0, 7] by the cascade algorithm (as pywt.Wavelet("db4").wavefun):
// phi(n / 2^L) ~ 2^(L/2) (h * h↑2 * ... * h↑2^(L-1))[n], psi(t) = sqrt2 * sum_k g_k phi(2t - k).
export function db4WaveletFunction(level = 10) {
  if (db4Table && db4Table.level === level) return db4Table;
  const h = DB4_LOWPASS;
  let phi = Float64Array.of(1);
  for (let j = 0; j < level; j += 1) {
    const step = 2 ** j;
    const next = new Float64Array(phi.length + (h.length - 1) * step);
    for (let n = 0; n < phi.length; n += 1) {
      if (!phi[n]) continue;
      for (let k = 0; k < h.length; k += 1) next[n + k * step] += phi[n] * h[k];
    }
    phi = next;
  }
  const norm = 2 ** (level / 2);
  for (let n = 0; n < phi.length; n += 1) phi[n] *= norm;
  const resolution = 2 ** level;
  const g = h.map((_, k) => (k % 2 ? -1 : 1) * h[h.length - 1 - k]);
  const support = h.length - 1;
  const psi = new Float64Array(support * resolution + 1);
  for (let n = 0; n < psi.length; n += 1) {
    let value = 0;
    for (let k = 0; k < g.length; k += 1) {
      const index = 2 * n - k * resolution;
      if (index >= 0 && index < phi.length) value += g[k] * phi[index];
    }
    psi[n] = Math.SQRT2 * value;
  }
  db4Table = { level, resolution, support, psi };
  return db4Table;
}

function db4At(time) {
  // Centre the support [0, 7] on t = 0 and interpolate linearly.
  const { resolution, support, psi } = db4WaveletFunction();
  const position = (time + support / 2) * resolution;
  if (position < 0 || position > psi.length - 1) return 0;
  const left = Math.floor(position);
  const fraction = position - left;
  return left + 1 < psi.length ? psi[left] * (1 - fraction) + psi[left + 1] * fraction : psi[left];
}

function evaluateMotherWavelet(mother, time, scale, bandwidth, center) {
  if (mother === "mexh") {
    const value = 2 / (Math.sqrt(3) * Math.pow(Math.PI, 0.25)) * (1 - time * time)
      * Math.exp(-time * time / 2) / Math.sqrt(scale);
    return [value, 0];
  }
  if (mother === "db4") {
    // Kernel for convolution = time-reversed wavelet, so the result is the CWT correlation.
    return [db4At(-time) / Math.sqrt(scale), 0];
  }
  if (mother === "gaus1") {
    const value = -Math.sqrt(2) * time * Math.exp(-time * time / 2) / Math.sqrt(scale);
    return [value, 0];
  }
  const envelope = Math.pow(Math.PI, -0.25) * Math.exp(-time * time / bandwidth) / Math.sqrt(scale);
  const phase = 2 * Math.PI * center * time;
  return [envelope * Math.cos(phase), envelope * Math.sin(phase)];
}

export function cwtMorlet(input, sfreq, frequencies, { bandwidth = 1.5, center = 1.0, mother = "cmor1.5-1.0", onProgress } = {}) {
  const values = input instanceof Float64Array ? input : Float64Array.from(input);
  if (!values.length || !(sfreq > 0) || !frequencies.length) throw new RangeError("Invalid CWT input");
  if (Math.max(...frequencies) >= sfreq / 2) throw new RangeError("CWT frequencies must be below Nyquist");
  if (!MOTHER_WAVELETS[mother]) throw new RangeError(`Unknown mother wavelet: ${mother}`);
  const centralFrequency = mother === "cmor1.5-1.0" ? center : MOTHER_WAVELETS[mother].center;
  const scales = frequencies.map((frequency) => centralFrequency / (frequency / sfreq));
  const maximumRadius = Math.ceil(Math.max(...scales) * 4);
  const fftLength = nextPowerOfTwo(values.length + 2 * maximumRadius);
  const signalReal = new Float64Array(fftLength);
  const signalImaginary = new Float64Array(fftLength);
  signalReal.set(values);
  fft(signalReal, signalImaginary);
  const originalReal = signalReal.slice();
  const originalImaginary = signalImaginary.slice();
  const logPower = new Float32Array(values.length * frequencies.length);
  for (let band = 0; band < frequencies.length; band += 1) {
    signalReal.set(originalReal);
    signalImaginary.set(originalImaginary);
    const scale = scales[band];
    const radius = Math.min(Math.ceil(4 * scale), values.length - 1);
    const kernelReal = new Float64Array(fftLength);
    const kernelImaginary = new Float64Array(fftLength);
    for (let offset = -radius; offset <= radius; offset += 1) {
      const time = offset / scale;
      const [real, imaginary] = evaluateMotherWavelet(mother, time, scale, bandwidth, center);
      const index = offset >= 0 ? offset : fftLength + offset;
      kernelReal[index] = real;
      kernelImaginary[index] = imaginary;
    }
    fft(kernelReal, kernelImaginary);
    for (let index = 0; index < fftLength; index += 1) {
      const real = signalReal[index] * kernelReal[index] - signalImaginary[index] * kernelImaginary[index];
      const imaginary = signalReal[index] * kernelImaginary[index] + signalImaginary[index] * kernelReal[index];
      signalReal[index] = real;
      signalImaginary[index] = imaginary;
    }
    fft(signalReal, signalImaginary, true);
    // The kernel is centred on index 0 (negative offsets wrap around), so output sample `time`
    // is aligned with input sample `time`; the zero padding absorbs the circular wrap.
    for (let time = 0; time < values.length; time += 1) {
      const amplitude = Math.hypot(signalReal[time], signalImaginary[time]);
      logPower[band * values.length + time] = Math.log10(amplitude + 1e-12);
    }
    onProgress?.((band + 1) / frequencies.length);
  }
  const limits = robustLimits(logPower);
  return {
    power: logPower,
    width: values.length,
    height: frequencies.length,
    frequencies: Float64Array.from(frequencies),
    low: limits.low,
    high: limits.high,
    bandwidth,
    center: centralFrequency,
    mother,
    fftLength,
  };
}

// Edge-affected half-width (s) of the cone of influence: sqrt(2) * scale / sfreq = sqrt(2) * center / f.
export function coneOfInfluenceSeconds(frequency, mother = "cmor1.5-1.0") {
  if (!(frequency > 0)) throw new RangeError("frequency must be positive");
  const center = MOTHER_WAVELETS[mother]?.center;
  if (center === undefined) throw new RangeError(`Unknown mother wavelet: ${mother}`);
  return Math.SQRT2 * center / frequency;
}

export const BANDS = [
  { id: "delta", low: 1, high: 4 },
  { id: "theta", low: 4, high: 8 },
  { id: "alpha", low: 8, high: 13 },
  { id: "beta", low: 13, high: 30 },
  { id: "gamma", low: 30, high: 80 },
  { id: "hfo", low: 80, high: 128 },
];

// Mean CWT power (dB, 20*log10 amplitude) per band and time sample from a log10-amplitude matrix.
export function bandPowerSeries(power, width, frequencies, bands = BANDS) {
  return bands.map((band) => {
    const rows = [];
    frequencies.forEach((frequency, row) => { if (frequency >= band.low && frequency < band.high) rows.push(row); });
    if (!rows.length) return { ...band, rows: 0, values: null };
    const values = new Float32Array(width);
    for (let time = 0; time < width; time += 1) {
      let sum = 0;
      for (const row of rows) sum += 10 ** (2 * power[row * width + time]);
      values[time] = 10 * Math.log10(sum / rows.length + 1e-24);
    }
    return { ...band, rows: rows.length, values };
  });
}

// Time-averaged power (dB) per frequency row over sample range [first, last].
export function globalSpectrum(power, width, height, first, last) {
  const lo = Math.max(0, Math.min(first, last));
  const hi = Math.min(width - 1, Math.max(first, last));
  const out = new Float64Array(height);
  for (let row = 0; row < height; row += 1) {
    let sum = 0;
    for (let time = lo; time <= hi; time += 1) sum += 10 ** (2 * power[row * width + time]);
    out[row] = 10 * Math.log10(sum / Math.max(1, hi - lo + 1) + 1e-24);
  }
  return out;
}

export function percentileLimits(power, lowPercent = 2, highPercent = 98) {
  const stride = Math.max(1, Math.floor(power.length / 100000));
  const sample = [];
  for (let index = 0; index < power.length; index += stride) sample.push(power[index]);
  sample.sort((left, right) => left - right);
  const low = sample[Math.floor((sample.length - 1) * lowPercent / 100)];
  const high = sample[Math.floor((sample.length - 1) * highPercent / 100)];
  return { low, high: high > low ? high : low + 1e-9 };
}
