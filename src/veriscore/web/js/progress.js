import { CRITERIA, h, setContent, toast } from "./dom.js";
import { clean, day, replaceState, reset, save, saveDraft, state, streak } from "./store.js";

const WEEKS = 12;
const dateText = (iso) => new Date(iso).toLocaleDateString("vi-VN", { day: "numeric", month: "numeric", year: "numeric" });

function calendar() {
  const weekday = (new Date().getDay() + 6) % 7; // Monday first
  const cells = [];
  for (let offset = -(WEEKS - 1) * 7 - weekday; offset <= 6 - weekday; offset++) {
    const key = day(offset), count = state.days[key] ?? 0;
    const level = count === 0 ? 0 : count < state.settings.goal / 2 ? 1 : count < state.settings.goal ? 2 : 3;
    cells.push(h("span", { class: `cell l${level}${offset > 0 ? " future" : ""}`, title: `${dateText(`${key}T12:00`)}: ${count} câu` }));
  }
  const active = Object.keys(state.days).filter((key) => key > day(-7 * WEEKS)).length;
  return h("div", { class: "calendar", role: "img", "aria-label": `Bạn đã học ${active} ngày trong ${WEEKS} tuần gần đây` }, cells);
}

function essays(root, course) {
  if (!state.essays.length) {
    return h("p", {}, "Chưa có bài nào. ", h("a", { href: "#/write" }, "Chọn một đề để viết bài đầu tiên"));
  }
  return h("ul", { class: "essays" }, state.essays.map((essay) => {
    const open = () => {
      const last = essay.drafts.at(-1);
      saveDraft(essay.promptId, { text: last.text, essayId: essay.id, prompt: essay.prompt, description: essay.description });
      location.hash = `#/write/${essay.promptId}`;
    };
    const continued = () => {
      const current = state.drafts[essay.promptId];
      if (current && current.essayId !== essay.id && !window.confirm("Đề này đang có một bài viết dở khác. Mở bài này sẽ thay thế bài đó. Tiếp tục?")) return;
      if (current?.essayId === essay.id) location.hash = `#/write/${essay.promptId}`;
      else open();
    };
    return h("li", {}, h("details", {},
      h("summary", {}, h("strong", {}, essay.title), h("span", {}, `${essay.drafts.length} bản, sửa gần nhất ${dateText(essay.drafts.at(-1).at)}`)),
      h("ol", { class: "drafts" }, essay.drafts.map((draft) => h("li", {}, h("details", {},
        h("summary", {}, `${draft.words} từ, đạt ${draft.checks - draft.failed.length} trên ${draft.checks} mục kiểm tra`),
        h("p", { class: "draft-text", lang: "en" }, draft.text))))),
      h("div", { class: "actions" },
        h("button", { type: "button", class: "button", onclick: continued }, "Viết tiếp bài này"),
        h("button", { type: "button", class: "button quiet", onclick: () => {
          if (!window.confirm("Xóa bài này và mọi bản nháp của nó?")) return;
          state.essays.splice(state.essays.indexOf(essay), 1);
          save();
          progressView(root, course);
        } }, "Xóa bài này"))));
  }));
}

export function progressView(root, course) {
  document.title = "Tiến độ | VeriScore";
  const all = [...course.lessons.values()];
  const picker = h("input", { type: "file", accept: "application/json,.json", hidden: true, onchange: async () => {
    const [file] = picker.files;
    if (!file) return;
    let raw = null;
    try {
      raw = JSON.parse(await file.text());
    } catch {
      // handled below: clean(null) is null
    }
    picker.value = "";
    if (!clean(raw)) return toast("File này không phải bản sao tiến độ của VeriScore.");
    if (!window.confirm("Thay tiến độ hiện tại bằng nội dung trong file?")) return;
    replaceState(raw);
    toast("Đã khôi phục tiến độ.");
    progressView(root, course);
  } });
  const setting = (label, key, options) => h("label", { class: "field" }, label,
    h("select", { onchange: (e) => {
      state.settings[key] = key === "goal" ? Number(e.target.value) : e.target.value;
      if (key === "theme") {
        if (e.target.value === "auto") delete document.documentElement.dataset.theme;
        else document.documentElement.dataset.theme = e.target.value;
      }
      save();
    } }, options.map(([value, text]) => h("option", { value, selected: state.settings[key] === value }, text))));
  const total = Object.values(state.days).reduce((a, b) => a + b, 0);
  setContent(root, h("div", { class: "page" },
    h("h1", {}, streak() ? `Chuỗi ${streak()} ngày` : "Tiến độ của bạn"),
    h("p", { class: "lead" }, total ? `Bạn đã trả lời ${total.toLocaleString("vi-VN")} câu và học xong ${Object.keys(state.lessons).length} trên ${all.length} bài.` : "Học một bài để bắt đầu ghi tiến độ."),
    calendar(),
    h("h2", {}, "Theo tiêu chí chấm"),
    h("ul", { class: "criteria" }, Object.entries(CRITERIA).map(([key, c]) => {
      const lessons = all.filter((l) => l.criterion === key), done = lessons.filter((l) => state.lessons[l.id]).length;
      return h("li", {}, h("span", {}, c.name), h("div", { class: `track ${key}` }, h("span", { style: { "--share": lessons.length ? done / lessons.length : 0 } })), h("span", {}, `${done}/${lessons.length} bài`));
    })),
    h("h2", {}, "Bài đã viết"), essays(root, course),
    h("h2", {}, "Cài đặt"),
    h("div", { class: "settings" },
      setting("Mục tiêu mỗi ngày", "goal", [[10, "10 câu"], [20, "20 câu"], [30, "30 câu"]]),
      setting("Giao diện", "theme", [["auto", "Theo thiết bị"], ["light", "Sáng"], ["dark", "Tối"]])),
    h("p", {}, "Tiến độ và bài viết chỉ nằm trong trình duyệt này. Tải bản sao nếu bạn muốn chuyển sang máy khác hoặc sắp xóa dữ liệu trình duyệt."),
    h("div", { class: "actions" },
      h("button", { type: "button", class: "button quiet", onclick: () => {
        const url = URL.createObjectURL(new Blob([JSON.stringify(state)], { type: "application/json" }));
        h("a", { href: url, download: `veriscore-${day()}.json` }).click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } }, "Tải bản sao"),
      h("button", { type: "button", class: "button quiet", onclick: () => picker.click() }, "Khôi phục từ bản sao"),
      h("button", { type: "button", class: "button quiet danger", onclick: () => {
        if (!window.confirm("Xóa toàn bộ tiến độ, bài viết và từ vựng đang ôn? Không thể hoàn tác.")) return;
        reset();
        delete document.documentElement.dataset.theme;
        progressView(root, course);
      } }, "Xóa toàn bộ dữ liệu"), picker)));
}
