// Progress lives in this browser only. Nothing here is sent to the server.

const KEY = "veriscore.learn.v1";
const DAY = 86_400_000;
// Days until the next review, by how many times in a row the answer was right.
const INTERVALS = [0, 1, 3, 7, 14, 30, 60];
const MAX_ESSAYS = 60;

const empty = () => ({
  version: 1,
  lessons: {}, // id -> { done: "2026-01-31", best: first-try answers, total }
  days: {}, // "2026-01-31" -> answers given that day
  steps: {}, // "lesson#index" -> { box, due }, for questions missed at first
  words: {}, // id -> { box, due }
  essays: [], // newest first
  drafts: {}, // prompt id -> unfinished text
  settings: { theme: "auto", goal: 20 },
});

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

// Accepts only the known shape, so a damaged or foreign file cannot break the app.
export function clean(raw) {
  const state = empty();
  if (!isObject(raw) || raw.version !== 1) return null;
  const date = /^\d{4}-\d\d-\d\d$/;
  for (const [id, item] of Object.entries(isObject(raw.lessons) ? raw.lessons : {})) {
    if (isObject(item) && date.test(item.done)) {
      state.lessons[id] = { done: item.done, best: Number(item.best) || 0, total: Number(item.total) || 0 };
    }
  }
  for (const [day, count] of Object.entries(isObject(raw.days) ? raw.days : {})) {
    if (date.test(day) && Number(count) > 0) state.days[day] = Number(count);
  }
  for (const name of ["steps", "words"]) {
    for (const [id, item] of Object.entries(isObject(raw[name]) ? raw[name] : {})) {
      if (isObject(item) && Number.isInteger(item.box) && date.test(item.due)) {
        state[name][id] = { box: Math.min(Math.max(item.box, 0), INTERVALS.length - 1), due: item.due };
      }
    }
  }
  if (Array.isArray(raw.essays)) {
    state.essays = raw.essays.filter(
      (e) => isObject(e) && typeof e.id === "string" && typeof e.prompt === "string" &&
        (e.task === "task1" || e.task === "task2") && Array.isArray(e.drafts) && e.drafts.length > 0 &&
        e.drafts.every((d) => isObject(d) && typeof d.text === "string" && typeof d.at === "string" &&
          Number.isFinite(d.words) && Array.isArray(d.failed) && Number.isFinite(d.checks)),
    ).slice(0, MAX_ESSAYS);
  }
  for (const [id, draft] of Object.entries(isObject(raw.drafts) ? raw.drafts : {})) {
    if (isObject(draft) && typeof draft.text === "string") state.drafts[id] = draft;
  }
  if (isObject(raw.settings)) {
    if (["auto", "light", "dark"].includes(raw.settings.theme)) state.settings.theme = raw.settings.theme;
    if ([10, 20, 30].includes(raw.settings.goal)) state.settings.goal = raw.settings.goal;
  }
  return state;
}

function load() {
  try {
    return clean(JSON.parse(localStorage.getItem(KEY))) ?? empty();
  } catch {
    return empty();
  }
}

export let state = load();
const listeners = new Set();
export const onChange = (listener) => listeners.add(listener);

let saveFailed = () => {};
export const onSaveError = (handler) => { saveFailed = handler; };

export function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify(state));
  } catch {
    saveFailed();
  }
  for (const listener of listeners) listener();
}

// Another tab saved: take its state instead of overwriting it later.
window.addEventListener("storage", (event) => {
  if (event.key === KEY || event.key === null) {
    state = load();
    for (const listener of listeners) listener();
  }
});

export function replaceState(raw) {
  const next = clean(raw);
  if (!next) return false;
  state = next;
  save();
  return true;
}

export function reset() {
  state = empty();
  save();
}

// Local calendar days: a streak should follow the learner's midnight, not UTC's.
export function day(offset = 0, from = new Date()) {
  const d = new Date(from.getFullYear(), from.getMonth(), from.getDate() + offset);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

export function countAnswer(amount = 1) {
  state.days[day()] = (state.days[day()] ?? 0) + amount;
  save();
}

export function streak() {
  let length = 0;
  // A day that has not been used yet does not break the streak.
  for (let offset = state.days[day()] ? 0 : -1; state.days[day(offset)]; offset--) length++;
  return length;
}

export function review(kind, id, right) {
  const box = right ? Math.min((state[kind][id]?.box ?? 0) + 1, INTERVALS.length - 1) : 0;
  state[kind][id] = { box, due: day(INTERVALS[box]) };
  save();
}

export const due = (kind) =>
  Object.entries(state[kind]).filter(([, item]) => item.due <= day()).map(([id]) => id);

export function finishLesson(id, firstTry, total) {
  const best = Math.max(firstTry, state.lessons[id]?.best ?? 0);
  state.lessons[id] = { done: state.lessons[id]?.done ?? day(), best, total };
  save();
}

export function saveDraft(id, draft) {
  if (draft && draft.text.trim()) state.drafts[id] = draft;
  else delete state.drafts[id];
  save();
}

// Adds a draft to the open essay on this prompt, or starts a new essay.
export function recordDraft(essay, draft) {
  let entry = state.essays.find((e) => e.id === essay.id);
  if (!entry) {
    entry = { ...essay, drafts: [] };
    state.essays.unshift(entry);
    state.essays.length = Math.min(state.essays.length, MAX_ESSAYS);
  }
  entry.drafts.push(draft);
  save();
  return entry;
}

export const daysBetween = (a, b) => Math.round((new Date(`${b}T12:00`) - new Date(`${a}T12:00`)) / DAY);
