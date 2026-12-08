import test from "node:test";
import assert from "node:assert/strict";
import { cwtMorlet, fft, logarithmicFrequencies, nextPowerOfTwo } from "../../docs/js/wavelet-core.js";

test("FFT inverse restores the input", () => {
  const expected = [0.25, -1, 3, 2, 0, 0.5, -0.75, 1.25];
  const real = Float64Array.from(expected);
  const imaginary = new Float64Array(real.length);
  fft(real, imaginary);
  fft(real, imaginary, true);
  real.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-10));
  imaginary.forEach((value) => assert.ok(Math.abs(value) < 1e-10));
});

test("CWT Morlet concentrates energy near the sinusoid frequency", () => {
  const sfreq = 256;
  const frequency = 20;
  const values = Float64Array.from({ length: 2048 }, (_, index) => Math.sin(2 * Math.PI * frequency * index / sfreq));
  const frequencies = logarithmicFrequencies(4, 60, 36);
  const result = cwtMorlet(values, sfreq, frequencies);
  const meanPower = frequencies.map((_, band) => {
    let total = 0;
    for (let time = 256; time < values.length - 256; time += 1) total += result.power[band * values.length + time];
    return total / (values.length - 512);
  });
  const peakBand = meanPower.indexOf(Math.max(...meanPower));
  assert.ok(Math.abs(frequencies[peakBand] - frequency) < 1.5, `peak=${frequencies[peakBand]}`);
  assert.equal(result.width, values.length);
  assert.equal(result.height, frequencies.length);
  assert.ok(result.high > result.low);
});

test("CWT validates Nyquist and helper ranges", () => {
  assert.equal(nextPowerOfTwo(20481), 32768);
  assert.throws(() => cwtMorlet([1, 2, 3], 100, [60]), RangeError);
  assert.throws(() => logarithmicFrequencies(0, 100, 20), RangeError);
});
