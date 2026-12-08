import { cwtMorlet } from "./wavelet-core.js";

self.onmessage = (event) => {
  const { id, values, sfreq, frequencies, mother } = event.data;
  try {
    const result = cwtMorlet(new Float64Array(values), sfreq, frequencies, {
      mother,
      onProgress: (progress) => self.postMessage({ id, progress }),
    });
    self.postMessage({ id, result }, [result.power.buffer, result.frequencies.buffer]);
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
};
