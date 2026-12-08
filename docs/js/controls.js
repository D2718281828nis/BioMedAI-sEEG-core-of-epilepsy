// Reusable accessible controls: dual-handle range, checkbox group, searchable listbox.
import { esc } from "./chart-utils.js";

let uid = 0;

// Two overlaid native range inputs; each handle stays keyboard-operable on its own.
export function dualRange(container, { id, min, max, step = 1, value = [min, max], format = String, labels = ["min", "max"], onInput }) {
  const handleLabel = typeof labels === "function" ? labels : () => labels;
  container.classList.add("dual-range");
  container.innerHTML = `<div class="dual-range-track"><div class="dual-range-fill"></div><input type="range" id="${id}-lo" min="${min}" max="${max}" step="${step}"><input type="range" id="${id}-hi" min="${min}" max="${max}" step="${step}"></div><div class="dual-range-values"><output id="${id}-lo-output" for="${id}-lo"></output><span aria-hidden="true">–</span><output id="${id}-hi-output" for="${id}-hi"></output></div>`;
  const lo = container.querySelector(`#${CSS.escape(id)}-lo`);
  const hi = container.querySelector(`#${CSS.escape(id)}-hi`);
  const fill = container.querySelector(".dual-range-fill");
  const outputs = [container.querySelector(`#${CSS.escape(id)}-lo-output`), container.querySelector(`#${CSS.escape(id)}-hi-output`)];
  let current = [...value];
  const paint = () => {
    lo.value = current[0];
    hi.value = current[1];
    const span = max - min || 1;
    fill.style.left = `${(current[0] - min) / span * 100}%`;
    fill.style.right = `${100 - (current[1] - min) / span * 100}%`;
    outputs[0].value = format(current[0]);
    outputs[1].value = format(current[1]);
    const [loLabel, hiLabel] = handleLabel();
    lo.setAttribute("aria-label", loLabel);
    hi.setAttribute("aria-label", hiLabel);
    lo.setAttribute("aria-valuetext", format(current[0]));
    hi.setAttribute("aria-valuetext", format(current[1]));
  };
  const update = (source) => {
    let a = Number(lo.value);
    let b = Number(hi.value);
    if (a > b - step) {
      if (source === lo) a = Math.max(min, b - step); else b = Math.min(max, a + step);
    }
    current = [a, b];
    paint();
    onInput?.([...current]);
  };
  lo.addEventListener("input", () => update(lo));
  hi.addEventListener("input", () => update(hi));
  paint();
  return {
    get: () => [...current],
    set: (next, notify = false) => {
      current = [Math.max(min, Math.min(max, next[0])), Math.max(min, Math.min(max, next[1]))];
      if (current[0] > current[1]) current.reverse();
      paint();
      if (notify) onInput?.([...current]);
    },
    refresh: paint,
    inputs: [lo, hi],
  };
}

// Fieldset of checkboxes with all/none actions. labelFn(value) keeps labels translatable.
export function checkboxGroup(container, { id, options, value = options, labelFn = String, legendFn = () => "", allLabel = () => "all", noneLabel = () => "none", onChange }) {
  let selected = new Set(value);
  const render = () => {
    container.innerHTML = `<fieldset class="checkbox-group" id="${id}"><legend>${esc(legendFn())}</legend><div class="checkbox-options">${options.map((option, index) => `<label class="checkbox"><input type="checkbox" value="${esc(option)}" id="${id}-${index}" ${selected.has(option) ? "checked" : ""}><span>${esc(labelFn(option))}</span></label>`).join("")}</div><div class="checkbox-actions"><button type="button" class="link-button" data-action="all">${esc(allLabel())}</button><button type="button" class="link-button" data-action="none">${esc(noneLabel())}</button></div></fieldset>`;
    container.querySelectorAll("input[type=checkbox]").forEach((input) => input.addEventListener("change", () => {
      if (input.checked) selected.add(input.value); else selected.delete(input.value);
      onChange?.(options.filter((option) => selected.has(option)));
    }));
    container.querySelectorAll("[data-action]").forEach((button) => button.addEventListener("click", () => {
      selected = new Set(button.dataset.action === "all" ? options : []);
      render();
      onChange?.(options.filter((option) => selected.has(option)));
    }));
  };
  render();
  return {
    get: () => options.filter((option) => selected.has(option)),
    set: (next) => { selected = new Set(next); render(); },
    refresh: render,
  };
}

// Filterable, grouped multi-select with a selection cap.
export function searchableListbox(container, { id, items, value = [], max = Infinity, labelFn = (item) => item.label ?? item.value, groupLabelFn = String, placeholderFn = () => "", selectGroupLabel = () => "select group", counterLabel = () => "selected", onChange }) {
  const listId = `${id}-list-${uid += 1}`;
  let selected = value.filter((entry) => items.some((item) => item.value === entry)).slice(0, max);
  let query = "";
  const open = new Set();
  container.classList.add("listbox");
  container.innerHTML = `<input type="search" class="listbox-search" id="${id}-search" aria-controls="${listId}"><div class="listbox-counter" aria-live="polite"></div><div class="listbox-groups" id="${listId}" role="group"></div>`;
  const search = container.querySelector(".listbox-search");
  const groupsElement = container.querySelector(".listbox-groups");
  const counter = container.querySelector(".listbox-counter");
  const groups = [...new Set(items.map((item) => item.group ?? ""))];
  const emit = () => onChange?.([...selected]);
  const render = () => {
    search.placeholder = placeholderFn();
    search.setAttribute("aria-label", placeholderFn());
    counter.textContent = `${counterLabel()}: ${selected.length}${Number.isFinite(max) ? ` / ${max}` : ""}`;
    const q = query.trim().toLowerCase();
    groupsElement.innerHTML = groups.map((group) => {
      const members = items.filter((item) => (item.group ?? "") === group && (!q || String(labelFn(item)).toLowerCase().includes(q) || item.value.toLowerCase().includes(q)));
      if (!members.length) return "";
      const count = members.filter((item) => selected.includes(item.value)).length;
      const isOpen = q || groups.length === 1 || open.has(group) || count > 0;
      return `<details class="listbox-group" data-group="${esc(group)}" ${isOpen ? "open" : ""}><summary><span>${esc(groupLabelFn(group))}</span><small>${count}/${members.length}</small><button type="button" class="link-button" data-select-group="${esc(group)}">${esc(selectGroupLabel())}</button></summary>${members.map((item) => {
        const checked = selected.includes(item.value);
        const disabled = !checked && selected.length >= max;
        return `<label class="checkbox listbox-item"><input type="checkbox" value="${esc(item.value)}" ${checked ? "checked" : ""} ${disabled ? "disabled" : ""}><span>${esc(labelFn(item))}</span></label>`;
      }).join("")}</details>`;
    }).join("");
    groupsElement.querySelectorAll("details").forEach((details) => details.addEventListener("toggle", () => {
      if (details.open) open.add(details.dataset.group); else open.delete(details.dataset.group);
    }));
    groupsElement.querySelectorAll("input[type=checkbox]").forEach((input) => input.addEventListener("change", () => {
      if (input.checked && selected.length < max) selected.push(input.value);
      else selected = selected.filter((entry) => entry !== input.value);
      render();
      emit();
    }));
    groupsElement.querySelectorAll("[data-select-group]").forEach((button) => button.addEventListener("click", (event) => {
      event.preventDefault();
      const group = button.dataset.selectGroup;
      for (const item of items.filter((entry) => (entry.group ?? "") === group)) {
        if (selected.length >= max) break;
        if (!selected.includes(item.value)) selected.push(item.value);
      }
      open.add(group);
      render();
      emit();
    }));
  };
  search.addEventListener("input", () => { query = search.value; render(); });
  render();
  return {
    get: () => [...selected],
    set: (next, notify = false) => {
      selected = next.filter((entry) => items.some((item) => item.value === entry)).slice(0, max);
      render();
      if (notify) emit();
    },
    add: (entry, notify = false) => {
      if (!selected.includes(entry) && items.some((item) => item.value === entry)) {
        if (selected.length >= max) selected.shift();
        selected.push(entry);
      }
      render();
      if (notify) emit();
    },
    refresh: render,
  };
}
