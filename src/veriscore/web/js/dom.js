// Small DOM helpers. Text always goes in as text nodes, never as HTML.

export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key === "style") for (const [k, v] of Object.entries(value)) node.style.setProperty(k, v);
    else if (key === "value" || key === "checked" || key === "disabled") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  add(node, children);
  return node;
}

function add(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

// A button that wraps like the words around it. A real <button> is always one solid box.
export function textButton(props, ...children) {
  const node = h("span", { role: "button", tabindex: "0", ...props }, ...children);
  node.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      node.click();
    }
  });
  return node;
}

export function disableTextButton(node) {
  node.setAttribute("aria-disabled", "true");
  node.removeAttribute("tabindex");
}

// Replaces the content of a node. Unlike replaceChildren, it skips false and null.
export function setContent(node, ...children) {
  node.replaceChildren();
  add(node, children);
}

const SVG = "http://www.w3.org/2000/svg";

export function s(tag, props = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  add(node, children);
  return node;
}

// **bold** and *italic* inside one paragraph.
export function inline(text) {
  return text.split(/(\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/).filter(Boolean).map((part) => {
    if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) {
      return h("strong", {}, part.slice(2, -2));
    }
    if (part.length > 2 && part.startsWith("*") && part.endsWith("*")) {
      return h("em", {}, part.slice(1, -1));
    }
    return part;
  });
}

export const paragraphs = (text) =>
  text.split(/\n\s*\n/).filter((p) => p.trim()).map((p) => h("p", {}, inline(p.trim())));

export function shuffled(items, random = Math.random) {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

let timer;
export function toast(message) {
  const box = document.getElementById("toast");
  box.textContent = message;
  box.classList.add("shown");
  clearTimeout(timer);
  timer = setTimeout(() => box.classList.remove("shown"), 4000);
}

export const number = (value) => value.toLocaleString("vi-VN", { maximumFractionDigits: 2 });

export const CRITERIA = {
  tr: { name: "Trả lời đề", english: "Task response" },
  cc: { name: "Mạch lạc", english: "Coherence and cohesion" },
  lr: { name: "Từ vựng", english: "Lexical resource" },
  gra: { name: "Ngữ pháp", english: "Grammatical range and accuracy" },
};
