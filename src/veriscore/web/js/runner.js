// Plays a list of steps with feedback after every answer. Used by lessons and by review.
import { h, inline, setContent } from "./dom.js";
import { countAnswer } from "./store.js";
import { buildStep } from "./steps.js";

// items: [{ key, step }]. onAnswer(key, firstTry) runs once per question, onDone(results) at the end.
export function runSteps(root, { title, items, exit, onAnswer, onDone }) {
  let index = 0, attempts = 0, solved = false, built = null;
  const results = [];
  const bar = h("div", { class: "bar", role: "progressbar", "aria-label": "Tiến độ", "aria-valuemin": 0, "aria-valuemax": items.length },
    items.map(() => h("span")));
  const stage = h("div", { class: "stage" });
  const feedback = h("div", { class: "feedback", role: "status" });
  const primary = h("button", { type: "button", class: "button", onclick: advance });
  const reveal = h("button", { type: "button", class: "button quiet", hidden: true, onclick: () => finish(false) }, "Xem lời giải");
  const footer = h("div", { class: "runner-foot" }, h("div", {}, feedback, h("div", { class: "actions" }, reveal, primary)));
  setContent(root, h("section", { class: "runner", "aria-label": title },
    h("div", { class: "runner-top" }, h("a", { class: "close", href: exit, "aria-label": "Thoát" }, "✕"), bar), stage, footer));

  const current = () => items[index].step;

  function show() {
    attempts = 0;
    solved = false;
    built = buildStep(current(), refresh);
    setContent(stage, built.node);
    setContent(feedback);
    footer.className = "runner-foot";
    reveal.hidden = true;
    primary.textContent = current().kind === "info" ? "Tiếp tục" : "Kiểm tra";
    [...bar.children].forEach((part, i) => part.classList.toggle("done", i < index));
    bar.setAttribute("aria-valuenow", index);
    refresh();
    window.scrollTo(0, 0);
    built.title.focus({ preventScroll: true });
  }

  function refresh() {
    if (solved) return;
    primary.disabled = !built.ready();
    if (attempts) {
      setContent(feedback);
      footer.className = "runner-foot";
    }
  }

  function finish(right, note = {}) {
    solved = true;
    const step = current();
    built.lock();
    reveal.hidden = true;
    const firstTry = right && attempts === 1;
    results.push(firstTry);
    onAnswer?.(items[index].key, firstTry);
    countAnswer();
    footer.className = `runner-foot ${right ? "is-right" : "is-shown"}`;
    setContent(feedback, 
      h("strong", {}, note.title ?? (right ? "Đúng rồi" : "Lời giải")),
      !right && solution(step),
      note.message && h("p", {}, inline(note.message)),
      h("p", {}, inline(step.explain)));
    primary.textContent = index + 1 < items.length ? "Tiếp tục" : "Hoàn thành";
    primary.disabled = false;
    primary.focus({ preventScroll: true });
  }

  function advance() {
    if (current().kind !== "info" && !solved) {
      attempts++;
      const outcome = built.check();
      if (outcome.right) finish(true, outcome);
      else {
        footer.className = "runner-foot is-wrong";
        setContent(feedback, h("strong", {}, "Chưa đúng, thử lại nhé"), outcome.message && h("p", {}, inline(outcome.message)));
        reveal.hidden = false;
        primary.disabled = true; // until the answer changes
        if (current().kind === "write") primary.disabled = false;
      }
      return;
    }
    index++;
    if (index < items.length) show();
    else onDone(results);
  }

  function onKey(event) {
    if (!root.contains(stage)) {
      document.removeEventListener("keydown", onKey);
      return;
    }
    if (event.ctrlKey || event.altKey || event.metaKey || /^(TEXTAREA|INPUT)$/.test(event.target.tagName)) return;
    if (event.key === "Enter" && !primary.disabled && !event.target.closest("button, a, summary, [role=button]")) {
      event.preventDefault();
      advance();
    } else built.onKey?.(event.key);
  }
  document.addEventListener("keydown", onKey);
  show();
}

// The right answer in words, for a learner who asked to see it.
function solution(step) {
  const list = (texts) => h("p", { class: "solution" }, texts.map((text) => h("span", {}, inline(text))));
  switch (step.kind) {
    case "choice": return list(step.options.filter((o) => o.correct).map((o) => o.text));
    case "tap": return list(step.segments.filter((x) => x.correct).map((x) => x.text));
    case "order": return h("ol", { class: "solution" }, step.items.map((item) => h("li", {}, inline(item))));
    case "fill": return list([step.answers.join(", ")]);
    case "match": return h("ul", { class: "solution" }, step.pairs.map(([a, b]) => h("li", {}, inline(a), ": ", inline(b))));
    case "slider": return list([`${step.answer.toLocaleString("vi-VN")}${step.unit === "%" ? "%" : ` ${step.unit}`}`]);
    case "write": return list([step.sample]);
    default: return null;
  }
}
