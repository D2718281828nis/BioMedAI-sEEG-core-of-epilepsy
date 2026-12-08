import test from "node:test";
import assert from "node:assert/strict";
import { detrend, createPreprocessor, bipolarPartner, referenceLabel, robustAmplitude } from "../../docs/js/eeg-preprocess.js";
import { notchZeroPhase } from "../../docs/js/filter-core.js";
import { cwtMorlet, db4WaveletFunction, DB4_LOWPASS, MOTHER_WAVELETS, coneOfInfluenceSeconds } from "../../docs/js/wavelet-core.js";

const SF = 256;
const sine = (f, n = 4096, amplitude = 1) => Float64Array.from({ length: n }, (_, i) => amplitude * Math.sin(2 * Math.PI * f * i / SF));
const rms = (values, a = 512, b = values.length - 512) => {
  let sum = 0;
  for (let i = a; i < b; i += 1) sum += values[i] * values[i];
  return Math.sqrt(sum / (b - a));
};

test("detrend removes mean and linear trend", () => {
  const values = Float64Array.from({ length: 1000 }, (_, i) => 5 + 0.02 * i + Math.sin(i / 7));
  const flat = detrend(values, "linear");
  const mean = flat.reduce((a, b) => a + b, 0) / flat.length;
  assert.ok(Math.abs(mean) < 1e-9);
  assert.ok(Math.abs(flat[999] - flat[0]) < 2.5, "trend removed");
  assert.ok(Math.abs(detrend(values, "mean").reduce((a, b) => a + b, 0)) < 1e-6);
  assert.deepEqual([...detrend(values, "none")], [...values]);
});

test("50 Hz notch removes mains and its harmonic but keeps neighbours", () => {
  const mains = sine(50).map((v, i) => v + sine(100)[i]);
  const filtered = notchZeroPhase(mains, SF, [50, 100]);
  assert.ok(rms(filtered) < 0.03 * rms(mains), `mains residual ${rms(filtered)}`);
  const kept = notchZeroPhase(sine(40), SF, [50, 100]);
  assert.ok(rms(kept) > 0.95 * rms(sine(40)), "40 Hz is preserved");
});

test("re-referencing: CAR, shaft and bipolar", () => {
  const common = sine(3, 2048, 10);
  const channels = ["EEG A1", "EEG A2", "EEG A3", "EEG B1"].map((id, index) => ({
    id, values_uv: Float64Array.from(common, (value, i) => value + (index + 1) * Math.sin(2 * Math.PI * (7 + index) * i / SF)),
  }));
  const pre = createPreprocessor(channels, SF);
  const base = { detrend: "none", notch: 0, harmonics: false, bp: false };
  const car = pre.process(channels[0], { ...base, reref: "car" });
  assert.ok(rms(car) < rms(channels[0].values_uv) / 3, "CAR removes the shared component");
  assert.equal(bipolarPartner(channels[0], channels).id, "EEG A2");
  assert.equal(bipolarPartner(channels[2], channels).id, "EEG A2", "last contact pairs with previous");
  assert.equal(bipolarPartner(channels[3], channels), null, "single-contact shaft has no partner");
  const bipolar = pre.process(channels[0], { ...base, reref: "bipolar" });
  for (let i = 0; i < bipolar.length; i += 97) assert.ok(Math.abs(bipolar[i] - (channels[0].values_uv[i] - channels[1].values_uv[i])) < 1e-9);
  assert.equal(referenceLabel(channels[0], channels, "bipolar"), "EEG A1−A2");
  assert.equal(pre.process(channels[0], { ...base, reref: "bipolar" }), bipolar, "result is cached");
});

test("robust amplitude ignores a single artifact", () => {
  const values = sine(5, 4096);
  values[2000] = 500;
  assert.ok(robustAmplitude(values, 0, values.length - 1, 0, 1) < 2);
});

test("db4 wavelet function: unit energy, zero mean, PyWavelets centre frequency", () => {
  assert.ok(Math.abs(DB4_LOWPASS.reduce((a, b) => a + b, 0) - Math.SQRT2) < 1e-12);
  const { psi, resolution } = db4WaveletFunction();
  let energy = 0;
  let mean = 0;
  for (const value of psi) { energy += value * value / resolution; mean += value / resolution; }
  assert.ok(Math.abs(energy - 1) < 0.01, `energy ${energy}`);
  assert.ok(Math.abs(mean) < 0.01, `mean ${mean}`);
  assert.ok(Math.abs(MOTHER_WAVELETS.db4.center - 0.7142857) < 1e-6);
  assert.ok(coneOfInfluenceSeconds(10, "db4") > 0);
});

test("db4 CWT peaks at the sine frequency", () => {
  const frequencies = [5, 10, 20, 40, 80];
  const result = cwtMorlet(sine(20), SF, frequencies, { mother: "db4" });
  const means = frequencies.map((_, band) => {
    let sum = 0;
    for (let t = 500; t < 3500; t += 1) sum += result.power[band * result.width + t];
    return sum / 3000;
  });
  assert.equal(means.indexOf(Math.max(...means)), 2);
});

test("CWT output is time-aligned with the input", () => {
  const impulse = new Float64Array(4000);
  impulse[2000] = 1;
  for (const mother of ["cmor1.5-1.0", "mexh"]) {
    const result = cwtMorlet(impulse, SF, [2, 10, 60], { mother });
    for (let band = 0; band < 3; band += 1) {
      let best = -Infinity;
      let at = 0;
      for (let t = 0; t < result.width; t += 1) {
        const value = result.power[band * result.width + t];
        if (value > best) { best = value; at = t; }
      }
      assert.ok(Math.abs(at - 2000) <= 1, `${mother} band ${band}: peak at ${at}`);
    }
  }
});

test("scale2freq and freq2scale are inverse and follow f = C fs / a", async () => {
  const { scaleToFrequency, frequencyToScale, logTicks } = await import("../../docs/js/wavelet-core.js");
  for (const mother of Object.keys(MOTHER_WAVELETS)) {
    const scale = frequencyToScale(20, mother, SF);
    assert.ok(Math.abs(scale - MOTHER_WAVELETS[mother].center * SF / 20) < 1e-12);
    assert.ok(Math.abs(scaleToFrequency(scale, mother, SF) - 20) < 1e-12);
  }
  assert.deepEqual(logTicks(2, 100), [2, 5, 10, 20, 50, 100]);
  assert.ok(logTicks(30, 40).length >= 2, "narrow ranges still get ticks");
});
