// Display-only zero-phase Butterworth band-pass: second-order high-pass then low-pass
// biquads (RBJ cookbook, Q = 1/sqrt(2)), applied forward and backward.

const Q = Math.SQRT1_2;

export function biquadCoefficients(type, cutoff, sfreq) {
  if (!(cutoff > 0 && cutoff < sfreq / 2)) throw new RangeError("Cutoff must be between 0 and Nyquist");
  const w0 = 2 * Math.PI * cutoff / sfreq;
  const cos = Math.cos(w0);
  const alpha = Math.sin(w0) / (2 * Q);
  const a0 = 1 + alpha;
  const b = type === "lowpass"
    ? [(1 - cos) / 2, 1 - cos, (1 - cos) / 2]
    : [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2];
  return { b: b.map((value) => value / a0), a: [1, -2 * cos / a0, (1 - alpha) / a0] };
}

function runBiquad(input, { b, a }) {
  const output = new Float64Array(input.length);
  let x1 = input[0] ?? 0;
  let x2 = x1;
  // Initialise at steady state for a constant input to limit the start transient.
  const dcGain = (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2]);
  let y1 = x1 * dcGain;
  let y2 = y1;
  for (let index = 0; index < input.length; index += 1) {
    const x0 = input[index];
    const y0 = b[0] * x0 + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
    output[index] = y0;
    x2 = x1; x1 = x0; y2 = y1; y1 = y0;
  }
  return output;
}

function reverse(values) {
  const out = new Float64Array(values.length);
  for (let index = 0; index < values.length; index += 1) out[index] = values[values.length - 1 - index];
  return out;
}

export function bandpassZeroPhase(values, sfreq, low, high) {
  if (!(low > 0 && high > low && high < sfreq / 2)) throw new RangeError("Invalid band: 0 < low < high < Nyquist");
  const stages = [biquadCoefficients("highpass", low, sfreq), biquadCoefficients("lowpass", high, sfreq)];
  let signal = Float64Array.from(values);
  for (let pass = 0; pass < 2; pass += 1) {
    for (const stage of stages) signal = runBiquad(signal, stage);
    signal = reverse(signal);
  }
  return signal;
}
