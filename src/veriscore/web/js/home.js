import { CRITERIA, disableTextButton, h, setContent, textButton } from "./dom.js";
import { day, due, state, streak } from "./store.js";

const WEEKDAYS = ["CN", "T2", "T3", "T4", "T5", "T6", "T7"];

// One question a newcomer can answer before knowing anything about the site.
function opener() {
  const parts = [
    ["Cities around the world are growing quickly.", "Câu này chỉ nêu bối cảnh. Người đọc chưa biết người viết nghĩ gì."],
    ["I believe that governments should invest in public transport before building new roads.", null],
    ["This essay will discuss the topic of transport.", "Câu này báo trước chủ đề, nhưng chưa cho biết ý kiến nào."],
  ];
  const note = h("p", { class: "opener-note", role: "status" }, "Chạm vào câu mà bạn cho là đúng.");
  const buttons = parts.map(([text, why]) =>
    textButton({
      class: "segment",
      onclick: (event) => {
        if (event.currentTarget.getAttribute("aria-disabled")) return;
        const right = why === null;
        event.currentTarget.classList.add(right ? "right" : "wrong");
        if (!right) {
          note.textContent = why;
          return;
        }
        buttons.forEach(disableTextButton);
        setContent(note, "Đúng rồi: câu này nêu rõ quan điểm, tức là thesis. Đó là việc đầu tiên mà mở bài Task 2 cần làm. ",
          h("a", { href: "#/lesson/f-criteria" }, "Vào bài học đầu tiên"));
      },
    }, text));
  return h("section", { class: "opener" },
    h("h1", {}, "Câu nào cho giám khảo biết bạn nghĩ gì?"),
    h("p", { class: "tap-text", lang: "en" }, buttons.flatMap((b) => [b, " "])), note);
}

function today(course) {
  const count = state.days[day()] ?? 0, goal = state.settings.goal;
  const waiting = due("steps").filter((key) => course.step(key)).length + due("words").filter((id) => course.words.has(id)).length;
  const next = course.order.find((id) => !state.lessons[id]);
  const week = [-6, -5, -4, -3, -2, -1, 0].map((offset) => {
    const key = day(offset), used = Boolean(state.days[key]);
    return h("li", { class: used ? "used" : "", "aria-label": `${key}: ${used ? "có học" : "chưa học"}` },
      WEEKDAYS[new Date(`${key}T12:00`).getDay()]);
  });
  return h("aside", { class: "today", "aria-label": "Hôm nay" },
    h("h2", {}, "Hôm nay"),
    h("p", {}, h("strong", {}, count), ` trên ${goal} câu`),
    h("div", { class: "meter", role: "progressbar", "aria-label": "Mục tiêu hôm nay", "aria-valuemin": 0, "aria-valuemax": goal, "aria-valuenow": Math.min(count, goal) },
      h("span", { style: { "--share": Math.min(count / goal, 1) } })),
    h("ul", { class: "week" }, week),
    h("p", {}, streak() ? `Chuỗi ${streak()} ngày liên tiếp.` : "Trả lời một câu để bắt đầu chuỗi ngày học."),
    next
      ? h("a", { class: "button", href: `#/lesson/${next}` }, Object.keys(state.lessons).length ? "Học tiếp" : "Bắt đầu học")
      : h("a", { class: "button", href: "#/write" }, "Viết một bài"),
    waiting > 0 && h("a", { class: "button quiet", href: "#/review" }, `Ôn ${waiting} mục đến hạn`));
}

export function homeView(root, course) {
  document.title = "VeriScore: học viết IELTS";
  const next = course.order.find((id) => !state.lessons[id]);
  const lines = course.units.map((unit) => {
    const finished = unit.lessons.filter((lesson) => state.lessons[lesson.id]).length;
    return h("section", { class: "unit" },
      h("div", { class: "unit-head" }, h("h2", {}, unit.title), h("span", {}, `${finished}/${unit.lessons.length}`)),
      h("p", { class: "unit-summary" }, unit.summary),
      h("ol", {}, unit.lessons.map((lesson) => {
        const done = state.lessons[lesson.id];
        return h("li", { class: `line${lesson.id === next ? " next" : ""}` },
          h("a", { href: `#/lesson/${lesson.id}`, title: lesson.goal, "aria-current": lesson.id === next ? "step" : null },
            h("span", { class: "tick", "aria-hidden": "true" }, done ? "✓" : ""),
            h("span", { class: "line-title" }, h("span", { class: `swipe ${lesson.criterion}${done ? " drawn" : ""}` }, lesson.title),
              done && h("span", { class: "sr" }, " (đã học)")),
            h("span", { class: "line-meta" }, lesson.id === next ? "Bài tiếp theo" : done ? `${done.best}/${done.total}` : `${lesson.minutes} phút`)));
      })));
  });
  setContent(root,
    !Object.keys(state.lessons).length && opener(),
    h("div", { class: "home" },
      h("div", { class: "sheet course" }, lines,
        h("ul", { class: "key", "aria-label": "Màu bút theo tiêu chí chấm" },
          Object.entries(CRITERIA).map(([id, c]) => h("li", {}, h("span", { class: `swipe drawn ${id}` }, c.name))))),
      today(course)));
}
