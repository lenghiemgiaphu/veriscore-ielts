// The interactive steps of a lesson. Every builder returns
//   { node, ready(), check(), lock(), onKey?(key) }
// where check() gives { right, message } and marks the answer on the page.
import { disableTextButton, h, inline, number, paragraphs, setContent, shuffled, textButton } from "./dom.js";
import { drawVisual } from "./visual.js";

export const BLANK = "___";
export const wordCount = (text) => text.split(/\s+/).filter(Boolean).length;

const isWord = /[\p{L}\p{N}_]/u;

// Whole phrases, ignoring case. The same rule as `passes` in learn/content.py.
export function hasPhrase(text, phrase) {
  const body = text.toLowerCase().replaceAll("’", "'"), wanted = phrase.toLowerCase();
  for (let at = body.indexOf(wanted); at >= 0; at = body.indexOf(wanted, at + 1)) {
    if (!isWord.test(body[at - 1] ?? " ") && !isWord.test(body[at + wanted.length] ?? " ")) return true;
  }
  return false;
}

export function checkText(check, text) {
  if (check.type === "min_words") return wordCount(text) >= check.value;
  if (check.type === "max_words") return wordCount(text) <= check.value;
  const found = check.value.some((phrase) => hasPhrase(text, phrase));
  return check.type === "includes_any" ? found : !found;
}

const isEnglish = (text) => !/[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]/i.test(text);
const langOf = (text) => (isEnglish(text) ? "en" : undefined);
const passage = (text) => text && h("blockquote", { class: "passage", lang: langOf(text) }, paragraphs(text));

function mark(node, right) {
  node.classList.toggle("right", right);
  node.classList.toggle("wrong", !right);
}

function choice(step, changed) {
  const several = step.options.filter((o) => o.correct).length > 1;
  const picked = new Set();
  const buttons = step.options.map((option, i) =>
    h("button", {
      type: "button", class: "option", "aria-pressed": "false", lang: langOf(option.text),
      onclick: () => {
        if (!several) picked.clear();
        if (picked.has(i)) picked.delete(i);
        else picked.add(i);
        buttons.forEach((b, k) => {
          b.setAttribute("aria-pressed", picked.has(k));
          b.classList.remove("right", "wrong");
        });
        changed();
      },
    }, inline(option.text)));
  return {
    node: [passage(step.passage), several && h("p", { class: "hint" }, "Chọn tất cả ý đúng."), h("div", { class: "options" }, buttons)],
    ready: () => picked.size > 0,
    check() {
      const wrong = [...picked].filter((i) => !step.options[i].correct);
      const missed = step.options.filter((o, i) => o.correct && !picked.has(i)).length;
      picked.forEach((i) => mark(buttons[i], step.options[i].correct));
      const right = wrong.length === 0 && missed === 0;
      const notes = (right ? [...picked] : wrong).map((i) => step.options[i].feedback).filter(Boolean);
      if (!wrong.length && missed) notes.push(`Đúng hướng rồi, nhưng còn thiếu ${missed} ý.`);
      return { right, message: notes.join(" ") };
    },
    lock: () => buttons.forEach((b) => { b.disabled = true; }),
    onKey(key) {
      const i = Number(key) - 1;
      if (buttons[i] && !buttons[i].disabled) buttons[i].click();
    },
  };
}

function tap(step, changed) {
  const picked = new Set();
  const total = step.segments.filter((x) => x.correct).length;
  let locked = false;
  const buttons = step.segments.map((segment, i) =>
    textButton({
      class: "segment", "aria-pressed": "false",
      onclick: () => {
        if (locked) return;
        if (picked.has(i)) picked.delete(i);
        else picked.add(i);
        buttons[i].setAttribute("aria-pressed", picked.has(i));
        buttons.forEach((b) => b.classList.remove("right", "wrong"));
        changed();
      },
    }, segment.text));
  const english = langOf(step.segments.map((x) => x.text).join(" "));
  return {
    node: [
      h("p", { class: "hint" }, total > 1 ? `Chạm vào ${total} chỗ để tô.` : "Chạm vào một chỗ để tô."),
      h("p", { class: "tap-text", lang: english }, buttons.flatMap((b) => [b, " "])),
    ],
    ready: () => picked.size > 0,
    check() {
      const wrong = [...picked].filter((i) => !step.segments[i].correct);
      const missed = total - (picked.size - wrong.length);
      picked.forEach((i) => mark(buttons[i], step.segments[i].correct));
      const right = wrong.length === 0 && missed === 0;
      const notes = (right ? [...picked] : wrong).map((i) => step.segments[i].feedback).filter(Boolean);
      if (!wrong.length && missed) notes.push(`Đúng rồi, còn ${missed} chỗ nữa.`);
      return { right, message: notes.join(" ") };
    },
    lock() { locked = true; buttons.forEach(disableTextButton); },
  };
}

function order(step, changed) {
  let pool = shuffled(step.items);
  if (pool.every((item, i) => item === step.items[i])) pool = [...pool.slice(1), pool[0]];
  const placed = [];
  const answer = h("ol", { class: "order-answer" });
  const bank = h("div", { class: "bank" });
  let locked = false;
  function draw(focus) {
    setContent(answer, ...placed.map((item) =>
      h("li", {}, h("button", {
        type: "button", class: "option", disabled: locked, lang: langOf(item), "aria-label": `Bỏ ra: ${item}`,
        onclick: () => { placed.splice(placed.indexOf(item), 1); draw(item); changed(); },
      }, inline(item)))),
      ...step.items.slice(placed.length).map(() => h("li", { class: "slot", "aria-hidden": "true" })));
    setContent(bank, ...pool.filter((item) => !placed.includes(item)).map((item) =>
      h("button", {
        type: "button", class: "option", lang: langOf(item), "data-item": item,
        onclick: () => { placed.push(item); draw(); (bank.querySelector("button") ?? answer.querySelector("button"))?.focus(); changed(); },
      }, inline(item))));
    if (focus) [...bank.children].find((b) => b.dataset.item === focus)?.focus();
  }
  draw();
  return {
    node: [h("p", { class: "hint" }, "Chọn lần lượt theo đúng thứ tự. Chạm lại để bỏ ra."), answer, bank],
    ready: () => placed.length === step.items.length,
    check() {
      const right = placed.every((item, i) => item === step.items[i]);
      placed.forEach((item, i) => mark(answer.children[i].firstChild, item === step.items[i]));
      const good = placed.filter((item, i) => item === step.items[i]).length;
      return { right, message: right ? "" : `${good} trên ${placed.length} mục đã đứng đúng chỗ.` };
    },
    lock() { locked = true; answer.querySelectorAll("button").forEach((b) => { b.disabled = true; }); },
  };
}

function fill(step, changed) {
  const filled = step.answers.map(() => null); // index into the bank
  const words = shuffled([...step.answers, ...step.distractors]);
  const pieces = step.template.split(BLANK);
  const blanks = step.answers.map((_, i) =>
    h("button", {
      type: "button", class: "blank", "aria-label": `Ô trống ${i + 1}`,
      onclick: () => { filled[i] = null; draw(); changed(); },
    }));
  const tokens = words.map((word, k) =>
    h("button", {
      type: "button", class: "token", lang: langOf(word),
      onclick: () => {
        const free = filled.indexOf(null);
        // With a single blank, choosing another word replaces the first choice.
        filled[free >= 0 ? free : filled.length - 1] = k;
        draw();
        changed();
      },
    }, word));
  let locked = false;
  function draw() {
    blanks.forEach((blank, i) => {
      blank.textContent = filled[i] === null ? "\u00a0" : words[filled[i]];
      blank.setAttribute("aria-label", filled[i] === null ? `Ô trống ${i + 1}` : `Ô ${i + 1}: ${words[filled[i]]}. Chạm để bỏ.`);
      blank.classList.remove("right", "wrong");
      blank.disabled = locked || filled[i] === null;
    });
    tokens.forEach((token, k) => { token.disabled = locked || filled.includes(k); });
  }
  draw();
  const text = pieces.flatMap((piece, i) => [inline(piece), blanks[i]]);
  return {
    node: [h("p", { class: "fill-text", lang: langOf(step.template) }, text), h("div", { class: "bank tokens" }, tokens)],
    ready: () => !filled.includes(null),
    check() {
      const results = filled.map((k, i) => words[k] === step.answers[i]);
      results.forEach((right, i) => mark(blanks[i], right));
      return { right: results.every(Boolean), message: results.length > 1 && !results.every(Boolean) ? `Đúng ${results.filter(Boolean).length} trên ${results.length} chỗ trống.` : "" };
    },
    lock() { locked = true; [...blanks, ...tokens].forEach((b) => { b.disabled = true; }); },
  };
}

function match(step, changed) {
  const left = step.pairs.map(([a]) => a);
  const right = shuffled(step.pairs.map(([, b]) => b));
  const links = new Map(); // left index -> right index
  let active = 0, locked = false;
  const L = left.map((text, i) => h("button", { type: "button", class: "option", lang: langOf(text), onclick: () => { active = i; links.delete(i); draw(); changed(); } }, h("span", { class: "tag" }), h("span", {}, inline(text))));
  const R = right.map((text, k) => h("button", {
    type: "button", class: "option", lang: langOf(text),
    onclick: () => {
      for (const [i, linked] of links) if (linked === k) links.delete(i);
      links.set(active, k);
      const next = left.findIndex((_, i) => !links.has(i));
      if (next >= 0) active = next;
      draw();
      changed();
    },
  }, h("span", { class: "tag" }), h("span", {}, inline(text))));
  function draw() {
    L.forEach((b, i) => {
      b.classList.remove("right", "wrong");
      b.classList.toggle("active", !locked && i === active);
      b.setAttribute("aria-pressed", i === active);
      b.firstChild.textContent = i + 1;
    });
    R.forEach((b, k) => {
      const owner = [...links].find(([, linked]) => linked === k)?.[0];
      b.classList.remove("right", "wrong");
      b.firstChild.textContent = owner === undefined ? "" : owner + 1;
      b.classList.toggle("linked", owner !== undefined);
    });
  }
  draw();
  return {
    node: [h("p", { class: "hint" }, "Chọn một ô bên trái, rồi chọn ô khớp với nó bên phải."), h("div", { class: "match" }, h("div", {}, L), h("div", {}, R))],
    ready: () => links.size === left.length,
    check() {
      let good = 0;
      for (const [i, k] of links) {
        const ok = right[k] === step.pairs[i][1];
        good += ok;
        mark(L[i], ok);
        mark(R[k], ok);
      }
      return { right: good === left.length, message: good === left.length ? "" : `Đúng ${good} trên ${left.length} cặp.` };
    },
    lock() { locked = true; [...L, ...R].forEach((b) => { b.disabled = true; b.classList.remove("active"); }); },
  };
}

function slider(step, changed, setGuide) {
  let moved = false;
  const unit = step.unit === "%" ? "%" : step.unit ? ` ${step.unit}` : "";
  const start = step.min + Math.round((step.max - step.min) / 2 / step.step) * step.step;
  const output = h("output", {}, number(start) + unit);
  const input = h("input", {
    type: "range", min: step.min, max: step.max, step: step.step, "aria-label": "Giá trị ước lượng",
    oninput: () => {
      moved = true;
      output.textContent = number(Number(input.value)) + unit;
      input.setAttribute("aria-valuetext", output.textContent);
      setGuide?.(Number(input.value));
      changed();
    },
  });
  input.value = start;
  return {
    node: h("div", { class: "slider" }, output, input, h("div", { class: "ends" }, h("span", {}, number(step.min) + unit), h("span", {}, number(step.max) + unit))),
    ready: () => moved,
    check() {
      const value = Number(input.value), gap = value - step.answer;
      const right = Math.abs(gap) <= step.tolerance + 1e-9;
      if (right) return { right, message: `Đáp án: ${number(step.answer)}${unit}.` };
      return { right, message: gap > 0 ? "Hơi cao. Thử kéo xuống." : "Hơi thấp. Thử kéo lên." };
    },
    lock() { input.disabled = true; },
  };
}

function write(step, changed) {
  const items = step.checks.map((check) => h("li", {}, check.label));
  const area = h("textarea", {
    rows: 4, lang: "en", spellcheck: "true", "aria-label": "Câu của bạn", placeholder: "Viết bằng tiếng Anh ở đây",
    oninput: () => {
      step.checks.forEach((check, i) => items[i].classList.toggle("met", area.value.trim() !== "" && checkText(check, area.value)));
      changed();
    },
  });
  const sample = h("div", {});
  return {
    node: [passage(step.passage), area, h("ul", { class: "checks" }, items), sample],
    ready: () => wordCount(area.value) >= 3,
    check() {
      const failed = step.checks.filter((check) => !checkText(check, area.value));
      if (failed.length) return { right: false, message: `Còn thiếu: ${failed.map((c) => c.label.toLowerCase()).join("; ")}.` };
      setContent(sample, h("div", { class: "sample" }, h("h3", {}, "Một cách viết khác"), h("p", { lang: "en" }, step.sample)));
      return { right: true, title: "Đã đủ yêu cầu", message: "Trang chỉ kiểm tra các yêu cầu ở trên, không chấm câu này. Hãy so câu của bạn với câu mẫu." };
    },
    lock() { area.readOnly = true; },
  };
}

function info(step) {
  return {
    node: [paragraphs(step.body), step.example && h("blockquote", { class: "passage", lang: langOf(step.example) }, paragraphs(step.example))],
    ready: () => true, check: () => ({ right: true }), lock() {},
  };
}

const BUILDERS = { info, choice, tap, order, fill, match, slider, write };

export function buildStep(step, changed) {
  const visual = step.visual && drawVisual(step.visual, { hideValues: step.kind === "slider" });
  const built = BUILDERS[step.kind](step, changed, visual?.setGuide);
  const title = h("h1", { class: "step-title", tabindex: "-1" }, inline(step.kind === "info" ? step.title : step.prompt.split(/\n\s*\n/)[0]));
  const rest = step.kind === "info" ? null : paragraphs(step.prompt.split(/\n\s*\n/).slice(1).join("\n\n"));
  return { ...built, title, node: h("div", { class: `step step-${step.kind}` }, title, rest, visual?.node, built.node) };
}
