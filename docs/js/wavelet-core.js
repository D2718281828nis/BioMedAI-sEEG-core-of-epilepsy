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

export function cwtMorlet(input, sfreq, frequencies, { bandwidth = 1.5, center = 1.0, onProgress } = {}) {
  const values = input instanceof Float64Array ? input : Float64Array.from(input);
  if (!values.length || !(sfreq > 0) || !frequencies.length) throw new RangeError("Invalid CWT input");
  if (Math.max(...frequencies) >= sfreq / 2) throw new RangeError("CWT frequencies must be below Nyquist");
  const scales = frequencies.map((frequency) => center / (frequency / sfreq));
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
      const envelope = Math.pow(Math.PI, -0.25) * Math.exp(-time * time / bandwidth) / Math.sqrt(scale);
      const phase = 2 * Math.PI * center * time;
      const index = offset >= 0 ? offset : fftLength + offset;
      kernelReal[index] = envelope * Math.cos(phase);
      kernelImaginary[index] = envelope * Math.sin(phase);
    }
    fft(kernelReal, kernelImaginary);
    for (let index = 0; index < fftLength; index += 1) {
      const real = signalReal[index] * kernelReal[index] - signalImaginary[index] * kernelImaginary[index];
      const imaginary = signalReal[index] * kernelImaginary[index] + signalImaginary[index] * kernelReal[index];
      signalReal[index] = real;
      signalImaginary[index] = imaginary;
    }
    fft(signalReal, signalImaginary, true);
    for (let time = 0; time < values.length; time += 1) {
      const index = time + radius;
      const amplitude = Math.hypot(signalReal[index], signalImaginary[index]);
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
    center,
    fftLength,
  };
}
