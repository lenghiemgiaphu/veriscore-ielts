// Draws the charts of Task 1 from their data.
import { h, number, s } from "./dom.js";

const W = 640, H = 340, LEFT = 52, RIGHT = 16, TOP = 16, BOTTOM = 44;

function niceScale(values) {
  const high = Math.max(...values, 0), low = Math.min(...values, 0);
  const raw = (high - low || 1) / 6;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((candidate) => candidate >= raw);
  return { low: Math.floor(low / step) * step, high: Math.ceil(high / step) * step, step };
}

const withUnit = (value, unit) => (unit === "%" ? `${number(value)}%` : number(value));

function legend(names) {
  return h("ul", { class: "legend" },
    names.map((name, i) => h("li", {}, h("span", { class: `swatch s${i + 1}` }), h("span", { lang: "en" }, name))));
}

function axes(visual, scale) {
  const y = (v) => H - BOTTOM - ((v - scale.low) / (scale.high - scale.low)) * (H - TOP - BOTTOM);
  const band = (W - LEFT - RIGHT) / visual.x.length;
  const x = (i) => LEFT + band * (i + 0.5);
  const parts = [];
  for (let k = 0; scale.low + k * scale.step <= scale.high + scale.step / 1e6; k++) {
    const v = scale.low + k * scale.step;
    parts.push(
      s("line", { x1: LEFT, x2: W - RIGHT, y1: y(v), y2: y(v), class: Math.abs(v) < 1e-9 ? "axis" : "grid" }),
      s("text", { x: LEFT - 8, y: y(v) + 5, "text-anchor": "end" }, withUnit(v, visual.unit)),
    );
  }
  const long = Math.max(...visual.x.map((label) => label.length)) * 8 > band - 6;
  visual.x.forEach((label, i) => {
    if (!long) {
      parts.push(s("text", { x: x(i), y: H - BOTTOM + 22, "text-anchor": "middle" }, label));
      return;
    }
    // Two lines are enough for the category names in the course.
    const words = label.split(" "), half = Math.ceil(words.length / 2);
    [words.slice(0, half), words.slice(half)].forEach((line, row) =>
      parts.push(s("text", { x: x(i), y: H - BOTTOM + 18 + row * 16, "text-anchor": "middle", class: "small" }, line.join(" "))));
  });
  return { x, y, band, parts };
}

function lineOrBar(visual, tips) {
  const scale = niceScale(visual.series.flatMap((one) => one.values));
  const { x, y, band, parts } = axes(visual, scale);
  const count = visual.series.length;
  visual.series.forEach((series, k) => {
    if (visual.type === "line") {
      parts.push(s("polyline", { class: `line s${k + 1}`, points: series.values.map((v, i) => `${x(i)},${y(v)}`).join(" ") }));
      series.values.forEach((v, i) =>
        parts.push(s("circle", { class: `dot s${k + 1}`, cx: x(i), cy: y(v), r: 4.5 },
          tips && s("title", {}, `${series.name}, ${visual.x[i]}: ${withUnit(v, visual.unit)}`))));
      return;
    }
    const width = Math.min((band * 0.74) / count, 46);
    series.values.forEach((v, i) => {
      const left = x(i) - (width * count) / 2 + k * width;
      const top = Math.min(y(v), y(0)), height = Math.abs(y(v) - y(0));
      const r = Math.min(4, height);
      parts.push(s("path", {
        class: `bar s${k + 1}`,
        d: `M${left + 1},${top + height}v${r - height}q0,${-r} ${r},${-r}h${width - 2 - 2 * r}q${r},0 ${r},${r}v${height - r}z`,
      }, tips && s("title", {}, `${series.name}, ${visual.x[i]}: ${withUnit(v, visual.unit)}`)));
    });
  });
  const guide = s("line", { class: "guide", x1: LEFT, x2: W - RIGHT, y1: 0, y2: 0, visibility: "hidden" });
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": visual.title }, parts, guide);
  const setGuide = (value) => {
    const inside = value >= scale.low && value <= scale.high;
    guide.setAttribute("visibility", inside ? "visible" : "hidden");
    if (inside) for (const end of ["y1", "y2"]) guide.setAttribute(end, y(value));
  };
  return { node: h("div", {}, count > 1 && legend(visual.series.map((one) => one.name)), svg), setGuide };
}

function pie(visual, showValues) {
  const values = visual.series[0].values, total = values.reduce((a, b) => a + b, 0);
  const R = 110, C = 125;
  let angle = -Math.PI / 2;
  const slices = values.map((v, i) => {
    const next = angle + (v / total) * 2 * Math.PI;
    const point = (a) => `${C + R * Math.cos(a)},${C + R * Math.sin(a)}`;
    const path = s("path", {
      class: `slice s${i + 1}`,
      d: `M${C},${C}L${point(angle)}A${R},${R} 0 ${next - angle > Math.PI ? 1 : 0} 1 ${point(next)}Z`,
    });
    angle = next;
    return path;
  });
  return h("div", { class: "pie" },
    s("svg", { viewBox: "0 0 250 250", role: "img", "aria-label": visual.title }, slices),
    legend(visual.x.map((name, i) => (showValues ? `${name}: ${withUnit(values[i], visual.unit)}` : name))));
}

function table(visual) {
  return h("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": visual.title },
    h("table", { lang: "en" },
      h("thead", {}, h("tr", {}, h("td", {}), visual.x.map((x) => h("th", { scope: "col" }, x)))),
      h("tbody", {}, visual.series.map((series) =>
        h("tr", {}, h("th", { scope: "row" }, series.name),
          series.values.map((v) => h("td", {}, withUnit(v, visual.unit))))))));
}

// hideValues: the question asks the learner to read a value, so no table and no tooltips.
export function drawVisual(visual, { hideValues = false } = {}) {
  let body, setGuide = null, extra = null;
  if (visual.type === "table") body = table(visual);
  else if (visual.type === "process") {
    body = h("ol", { class: "process", lang: "en" }, visual.x.map((stage) => h("li", {}, stage)));
  } else if (visual.type === "pie") body = pie(visual, !hideValues);
  else {
    ({ node: body, setGuide } = lineOrBar(visual, !hideValues));
    if (!hideValues) extra = h("details", {}, h("summary", {}, "Xem bảng số liệu"), table(visual));
  }
  const unit = visual.unit && visual.unit !== "%" && visual.type !== "process" ? ` (${visual.unit})` : "";
  const node = h("figure", { class: "visual" }, h("figcaption", { lang: "en" }, visual.title + unit), body, extra);
  return { node, setGuide };
}
