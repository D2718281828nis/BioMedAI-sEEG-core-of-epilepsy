// Shared permalink + exported-state registry. Every module owns a prefix of URL parameters.

const providers = new Map();

export function params() {
  return new URLSearchParams(window.location.search);
}

export function setParams(values) {
  const url = new URL(window.location.href);
  for (const [key, value] of Object.entries(values)) {
    if (value === null || value === undefined || value === "") url.searchParams.delete(key);
    else url.searchParams.set(key, Array.isArray(value) ? value.join(",") : String(value));
  }
  window.history.replaceState(null, "", url);
}

export function listParam(search, key, fallback) {
  if (!search.has(key)) return fallback;
  const raw = search.get(key);
  return raw === "" ? [] : raw.split(",");
}

export function numberListParam(search, key, fallback) {
  const values = listParam(search, key, null);
  if (!values || values.length !== fallback.length) return fallback;
  const numbers = values.map(Number);
  return numbers.every(Number.isFinite) ? numbers : fallback;
}

export function numberParam(search, key, fallback, min = -Infinity, max = Infinity) {
  if (!search.has(key)) return fallback;
  const value = Number(search.get(key));
  return Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback;
}

export function registerState(name, provider) {
  providers.set(name, provider);
}

export function collectState() {
  return Object.fromEntries([...providers].map(([name, provider]) => [name, provider()]));
}
