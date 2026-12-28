import { h, setContent, toast } from "./dom.js";
import { homeView } from "./home.js";
import { lessonView } from "./lesson.js";
import { progressView } from "./progress.js";
import { reviewView } from "./review.js";
import { onChange, onSaveError, streak } from "./store.js";
import { promptsView, writeView } from "./studio.js";

const main = document.getElementById("main");
const NAV = [["#/", "Lộ trình"], ["#/write", "Viết bài"], ["#/review", "Ôn tập"], ["#/progress", "Tiến độ"]];

const links = NAV.map(([href, label]) => h("a", { href }, label));
const flame = h("span", { class: "streak" });
setContent(document.getElementById("top"), 
  h("a", { class: "brand", href: "#/" }, h("span", { class: "swipe drawn tr" }, "VeriScore")),
  h("nav", { "aria-label": "Chính" }, links), flame);
const drawStreak = () => { flame.textContent = streak() ? `${streak()} ngày` : ""; flame.title = "Chuỗi ngày học liên tiếp"; };
onChange(drawStreak);
drawStreak();
onSaveError(() => toast("Trình duyệt không lưu được tiến độ. Có thể bộ nhớ đã đầy hoặc bạn đang ở chế độ ẩn danh."));

function prepare(raw) {
  const lessons = new Map(raw.units.flatMap((unit) => unit.lessons.map((lesson) => [lesson.id, lesson])));
  return {
    units: raw.units, prompts: raw.prompts, lessons,
    order: [...lessons.keys()],
    words: new Map(raw.words.map((word) => [word.id, word])),
    step(key) {
      const [id, index] = key.split("#");
      const step = lessons.get(id)?.steps[Number(index)];
      return step && step.kind !== "info" ? step : undefined;
    },
  };
}

let course = null;

function route() {
  if (!course) return;
  const [view = "", id] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  const section = view === "lesson" ? "" : view;
  links.forEach((link, i) => {
    if (NAV[i][0] === `#/${section}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  document.body.classList.toggle("focus-mode", view === "lesson");
  window.scrollTo(0, 0);
  let shown = true;
  if (view === "lesson") shown = lessonView(main, course, id);
  else if (view === "write" && id) shown = writeView(main, course, id);
  else if (view === "write") promptsView(main, course);
  else if (view === "review") reviewView(main, course);
  else if (view === "progress") progressView(main, course);
  else if (view === "") homeView(main, course);
  else shown = false;
  if (shown === false) {
    document.title = "Không tìm thấy | VeriScore";
    setContent(main, h("div", { class: "page" }, h("h1", {}, "Không có trang này"), h("p", {}, h("a", { href: "#/" }, "Về lộ trình"))));
  }
}

window.addEventListener("hashchange", () => {
  route();
  if (!main.contains(document.activeElement)) main.focus({ preventScroll: true });
});

async function start() {
  try {
    const reply = await fetch("/api/v1/course");
    if (!reply.ok) throw new Error(String(reply.status));
    course = prepare(await reply.json());
    route();
  } catch (error) {
    console.error(error);
    setContent(main, h("div", { class: "page" }, h("h1", {}, "Không tải được bài học"),
      h("p", {}, "Kiểm tra xem máy chủ còn chạy không, rồi thử lại."),
      h("button", { type: "button", class: "button", onclick: start }, "Thử lại")));
  }
}
start();
