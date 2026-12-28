import { CRITERIA, h, setContent } from "./dom.js";
import { finishLesson, review, state, streak } from "./store.js";
import { runSteps } from "./runner.js";

export function lessonView(root, course, id) {
  const lesson = course.lessons.get(id);
  if (!lesson) return false;
  document.title = `${lesson.title} | VeriScore`;
  runSteps(root, {
    title: lesson.title,
    exit: "#/",
    items: lesson.steps.map((step, i) => ({ key: `${id}#${i}`, step })),
    // A question missed at first comes back in review tomorrow at the latest.
    onAnswer: (key, firstTry) => { if (!firstTry || state.steps[key]) review("steps", key, firstTry); },
    onDone: (results) => done(root, course, lesson, results),
  });
  return true;
}

function done(root, course, lesson, results) {
  const right = results.filter(Boolean).length;
  finishLesson(lesson.id, right, results.length);
  const next = course.order[course.order.indexOf(lesson.id) + 1];
  const missed = results.length - right;
  const heading = h("h1", { tabindex: "-1" }, h("span", { class: `swipe drawn ${lesson.criterion}` }, lesson.title));
  setContent(root, h("section", { class: "finish" },
    heading,
    h("p", { class: "lead" }, `Bạn trả lời đúng ngay lần đầu ${right} trên ${results.length} câu.`),
    missed > 0 && h("p", {}, `${missed} câu còn lại đã vào phần Ôn tập.`),
    h("p", {}, `Bài này thuộc tiêu chí ${CRITERIA[lesson.criterion].name.toLowerCase()} (${CRITERIA[lesson.criterion].english}). Chuỗi hiện tại: ${streak()} ngày.`),
    h("div", { class: "actions" },
      next && h("a", { class: "button", href: `#/lesson/${next}` }, `Học tiếp: ${course.lessons.get(next).title}`),
      h("a", { class: next ? "button quiet" : "button", href: "#/" }, "Về lộ trình"),
      h("a", { class: "button quiet", href: "#/write" }, "Viết một bài"))));
  heading.focus();
}
