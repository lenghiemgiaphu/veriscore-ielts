// Writing practice: choose a question, write, get feedback, revise.
import { CRITERIA, h, inline, number, paragraphs, setContent, textButton, toast } from "./dom.js";
import { day, recordDraft, review, saveDraft, state } from "./store.js";
import { wordCount } from "./steps.js";
import { drawVisual } from "./visual.js";

const TASKS = {
  task1: { name: "Task 1", minimum: 150, minutes: 20 },
  task2: { name: "Task 2", minimum: 250, minutes: 40 },
};
const LEVELS = { 1: "Dễ", 2: "Vừa", 3: "Khó" };
const MAX_LENGTH = 20000;
const FREE = { task1: "free-task1", task2: "free-task2" };
let filter = "task2";

const newId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

export function promptsView(root, course) {
  document.title = "Viết bài | VeriScore";
  const list = h("ul", { class: "prompts" });
  const tabs = Object.entries(TASKS).map(([id, task]) =>
    h("button", { type: "button", "aria-pressed": filter === id, onclick: () => { filter = id; draw(); } }, task.name));
  function draw() {
    tabs.forEach((tab, i) => tab.setAttribute("aria-pressed", Object.keys(TASKS)[i] === filter));
    const own = FREE[filter];
    setContent(list, 
      ...course.prompts.filter((p) => p.task === filter).map((p) => {
        const essay = state.essays.find((e) => e.promptId === p.id);
        const status = state.drafts[p.id] ? "Đang viết dở" : essay ? `${essay.drafts.length} bản nháp` : LEVELS[p.level];
        return h("li", {}, h("a", { href: `#/write/${p.id}` },
          h("strong", {}, p.title), h("span", { class: "prompt-topic" }, p.topic), h("span", { class: "prompt-status" }, status)));
      }),
      h("li", {}, h("a", { href: `#/write/${own}` },
        h("strong", {}, "Dùng đề của bạn"), h("span", { class: "prompt-topic" }, "Dán đề bất kỳ"),
        h("span", { class: "prompt-status" }, state.drafts[own] ? "Đang viết dở" : ""))));
  }
  draw();
  setContent(root, h("div", { class: "page" },
    h("h1", {}, "Chọn một đề để viết"),
    h("p", { class: "lead" }, "Viết xong, bạn sẽ thấy những chỗ nên xem lại ngay trên bài, rồi sửa và gửi lại."),
    h("div", { class: "segmented", role: "group", "aria-label": "Loại bài" }, tabs),
    h("div", { class: "sheet" }, list)));
}

export function writeView(root, course, id) {
  const custom = Object.entries(FREE).find(([, value]) => value === id)?.[0];
  const known = course.prompts.find((p) => p.id === id);
  if (!custom && !known) return false;
  const saved = state.drafts[id] ?? {};
  const task = custom ?? known.task;
  const text = (value) => (typeof value === "string" ? value : "");
  const question = {
    prompt: known?.prompt ?? text(saved.prompt),
    description: known?.image_description ?? text(saved.description),
  };
  let essay = state.essays.find((e) => e.id === saved.essayId) ?? null;
  let result = null; // { response, marks, text }: marks move when a suggestion is applied
  let busy = false;
  document.title = `${known?.title ?? "Đề của bạn"} | VeriScore`;

  // --- Editor ---
  const area = h("textarea", {
    class: "editor", lang: "en", spellcheck: "false", maxlength: MAX_LENGTH, "aria-label": "Bài viết của bạn",
    placeholder: "Bắt đầu viết ở đây. Bài được lưu trong trình duyệt này khi bạn gõ.",
    value: text(saved.text), oninput: edited,
  });
  const words = h("span", { class: "count" });
  const meter = h("div", { class: "meter" }, h("span"));
  const send = h("button", { type: "button", class: "button", onclick: submit });
  const marked = h("div", { class: "marked", lang: "en", hidden: true });
  const stale = h("p", { class: "stale", hidden: true }, "Bài đã thay đổi sau lần góp ý này. Nhận góp ý lại để cập nhật chỗ tô.");
  const modes = [["write", "Viết"], ["marks", "Bản đã tô"]].map(([mode, label]) =>
    h("button", { type: "button", "aria-pressed": mode === "write", onclick: () => setMode(mode) }, label));
  const modeBar = h("div", { class: "segmented", role: "group", "aria-label": "Cách xem bài", hidden: true }, modes);

  let saving;
  function edited() {
    count();
    clearTimeout(saving);
    saving = setTimeout(keep, 400);
  }
  function keep() {
    clearTimeout(saving);
    saveDraft(id, { text: area.value, essayId: essay?.id, prompt: question.prompt, description: question.description });
  }
  function count() {
    const n = wordCount(area.value), { minimum } = TASKS[task];
    words.textContent = n < minimum ? `${n} từ, cần ít nhất ${minimum}` : `${n} từ`;
    meter.firstChild.style.setProperty("--share", Math.min(n / minimum, 1));
    send.disabled = busy || n < 20;
    send.title = n < 20 ? "Viết ít nhất 20 từ để nhận góp ý" : "";
    send.textContent = busy ? "Đang đọc bài…" : result ? "Nhận góp ý lại" : "Nhận góp ý";
    if (result) stale.hidden = area.value === result.text.join("");
  }
  function setMode(mode) {
    const showMarks = mode === "marks";
    modes.forEach((b, i) => b.setAttribute("aria-pressed", (i === 1) === showMarks));
    area.hidden = showMarks;
    marked.hidden = !showMarks;
  }

  // --- Side panel ---
  const panel = h("div", { class: "panel" });
  const panels = { question: questionPanel, plan: planPanel, words: wordsPanel, feedback: feedbackPanel };
  const names = { question: "Đề bài", plan: "Dàn ý", words: "Từ vựng", feedback: "Góp ý" };
  const tabs = Object.fromEntries(Object.keys(panels).map((name) =>
    [name, h("button", { type: "button", hidden: name === "feedback" || (custom && name !== "question"), onclick: () => open(name) }, names[name])]));
  function open(name) {
    for (const [key, tab] of Object.entries(tabs)) tab.setAttribute("aria-pressed", key === name);
    setContent(panel, ...[panels[name]()].flat(Infinity).filter(Boolean));
  }

  function questionPanel() {
    if (known) {
      return [h("h1", {}, known.title), h("div", { class: "question", lang: "en" }, paragraphs(known.prompt)),
        known.visual && drawVisual(known.visual).node];
    }
    const field = (label, key, hint) => h("label", { class: "field" }, label,
      h("textarea", { rows: 5, lang: "en", maxlength: MAX_LENGTH, value: question[key], oninput: (e) => { question[key] = e.target.value; edited(); } }),
      hint && h("small", {}, hint));
    return [h("h1", {}, "Đề của bạn"), field("Đề bài", "prompt"),
      task === "task1" && field("Mô tả biểu đồ bằng chữ", "description", "Ghi các số liệu chính. Số trong bài sẽ được đối chiếu với phần này.")];
  }
  function planPanel() {
    return [h("h2", {}, "Nghĩ trước khi viết"), h("ul", {}, known.questions.map((q) => h("li", {}, inline(q)))),
      h("h2", {}, "Gợi ý từng đoạn"), h("ol", {}, known.outline.map((o) => h("li", {}, inline(o))))];
  }
  function wordsPanel() {
    const general = task === "task1" ? "Mô tả số liệu" : "Lập luận";
    const useful = [...course.words.values()].filter((w) => w.topic === known.topic || w.topic === general);
    return [h("h2", {}, "Từ có thể dùng cho đề này"),
      h("ul", { class: "words" }, useful.map((w) => h("li", {},
        h("strong", { lang: "en" }, w.term), h("span", {}, w.meaning), h("em", { lang: "en" }, w.example),
        h("button", {
          type: "button", class: "link", disabled: Boolean(state.words[w.id]),
          onclick: (e) => { review("words", w.id, false); e.target.disabled = true; e.target.textContent = "Đã có trong Ôn tập"; },
        }, state.words[w.id] ? "Đã có trong Ôn tập" : "Thêm vào Ôn tập"))))];
  }

  function feedbackPanel() {
    const { response, previous } = result;
    const failed = response.checklist.filter((item) => !item.ok);
    const label = (key) => response.checklist.find((item) => item.id === key)?.label;
    const fixed = (previous?.failed ?? []).filter((key) => response.checklist.find((item) => item.id === key)?.ok);
    return [
      h("h1", { tabindex: "-1" }, failed.length ? `${failed.length} điều nên xem lại trước` : "Các mục kiểm tra đều đạt"),
      fixed.length > 0 && h("p", { class: "fixed" }, `So với bản trước, bạn đã sửa được: ${fixed.map(label).join("; ").toLowerCase()}.`),
      result.marks.length > 0 && h("button", { type: "button", class: "link jump", onclick: () => { setMode("marks"); layout.lastChild.scrollIntoView(); } },
        "Xem các chỗ được tô trong bài"),
      score(response.prediction),
      Object.entries(CRITERIA).map(([key, criterion]) => {
        const items = response.checklist.filter((item) => item.criterion === key).sort((a, b) => a.ok - b.ok);
        const marks = result.marks.filter((m) => m.criterion === key).length;
        return items.length > 0 && h("section", { class: "criterion" },
          h("h2", {}, h("span", { class: `swipe drawn ${key}` }, criterion.name), marks > 0 && h("small", {}, ` ${marks} chỗ được tô`)),
          h("ul", { class: "checklist" }, items.map((item) => h("li", { class: item.ok ? "ok" : "todo" },
            h("strong", {}, h("span", { class: "sr" }, item.ok ? "Đạt: " : "Xem lại: "), item.label), h("p", {}, item.detail),
            !item.ok && course.lessons.has(item.lesson_id) &&
              h("a", { href: `#/lesson/${item.lesson_id}` }, `Bài học: ${course.lessons.get(item.lesson_id).title}`)))));
      }),
      h("p", { class: "small" }, "Các mục này do quy tắc tự động tìm ra, có thể bỏ sót hoặc báo nhầm. Chúng không phải là điểm số."),
    ];
  }

  // --- Marked essay ---
  function drawMarks() {
    const { text: chars, marks } = result;
    const nodes = [];
    let at = 0;
    const note = h("div", { class: "mark-note", lang: "vi", role: "status" }, marks.length ? "Chạm vào chỗ được tô để xem góp ý." : "Không có chỗ nào cần tô.");
    marks.forEach((m) => {
      nodes.push(chars.slice(at, m.start).join(""));
      const button = textButton({
        class: `mark ${m.criterion}`, "aria-pressed": "false",
        onclick: () => {
          marked.querySelectorAll(".mark").forEach((b) => b.setAttribute("aria-pressed", b === button));
          setContent(note, ...[
            h("strong", {}, CRITERIA[m.criterion].name), h("p", {}, m.message),
            m.suggestion !== null && h("button", { type: "button", class: "button small", onclick: () => apply(m) },
              m.suggestion ? `Sửa thành “${m.suggestion}”` : "Bỏ phần này"),
            course.lessons.has(m.lesson_id) && h("a", { href: `#/lesson/${m.lesson_id}` }, `Bài học: ${course.lessons.get(m.lesson_id).title}`),
          ].filter(Boolean));
        },
      }, chars.slice(m.start, m.end).join(""));
      nodes.push(button);
      at = m.end;
    });
    nodes.push(chars.slice(at).join(""));
    setContent(marked, note, h("div", { class: "marked-text" }, nodes));
  }

  function apply(m) {
    if (area.value !== result.text.join("")) {
      toast("Bài đã thay đổi. Hãy nhận góp ý lại rồi sửa.");
      return;
    }
    const replacement = Array.from(m.suggestion), shift = replacement.length - (m.end - m.start);
    result.text.splice(m.start, m.end - m.start, ...replacement);
    result.marks = result.marks.filter((other) => other !== m)
      .map((other) => (other.start >= m.end ? { ...other, start: other.start + shift, end: other.end + shift } : other));
    area.value = result.text.join("");
    keep();
    count();
    drawMarks();
    marked.querySelector(".mark")?.focus();
  }

  async function submit() {
    if (!question.prompt.trim()) {
      open("question");
      panel.querySelector("textarea")?.focus();
      toast("Dán đề bài vào trước đã.");
      return;
    }
    keep();
    busy = true;
    count();
    // The browser keeps \n in a textarea, so spans index exactly this text.
    const sent = area.value;
    try {
      const reply = await fetch("/api/v1/coach", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: question.prompt, essay: sent, image_description: question.description, task_type: task }),
      });
      if (!reply.ok) throw new Error(String(reply.status));
      const response = await reply.json();
      if (!root.contains(area)) return; // the learner has left this page
      const previous = essay?.drafts.at(-1);
      const failed = response.checklist.filter((item) => !item.ok).map((item) => item.id);
      if (!previous || previous.text !== sent) {
        essay = recordDraft(
          essay ?? { id: newId(), promptId: id, title: known?.title ?? question.prompt.slice(0, 60), task, prompt: question.prompt, description: question.description },
          { at: new Date().toISOString(), text: sent, words: response.stats.words, failed, checks: response.checklist.length },
        );
        state.days[day()] = (state.days[day()] ?? 0) + 5; // a draft counts as five answers
      }
      keep();
      result = { response, previous, marks: response.marks, text: Array.from(sent) };
      tabs.feedback.hidden = modeBar.hidden = false;
      drawMarks();
      setMode(area.value === sent ? "marks" : "write");
      open("feedback");
      panel.querySelector("h1").focus({ preventScroll: true });
      if (window.innerWidth < 900) panel.scrollIntoView();
    } catch {
      toast("Không kết nối được phần góp ý. Bài của bạn vẫn được lưu trong trình duyệt này.");
    } finally {
      busy = false;
      count();
    }
  }

  const layout = h("div", { class: "studio" },
    h("div", { class: "side" }, h("div", { class: "segmented", role: "group", "aria-label": "Nội dung bên cạnh bài viết" }, Object.values(tabs)), panel),
    h("div", { class: "sheet write-sheet" },
      h("div", { class: "write-top" }, words, clock(TASKS[task].minutes, () => root.contains(area)), modeBar),
      meter, stale, area, marked,
      h("div", { class: "actions" }, send,
        h("button", { type: "button", class: "button quiet", onclick: startOver }, "Viết bài mới từ đầu"))));

  function startOver() {
    if (area.value.trim() && !window.confirm("Xóa bài đang viết để bắt đầu lại? Các bản đã nhận góp ý vẫn còn trong Tiến độ.")) return;
    clearTimeout(saving);
    saveDraft(id, null);
    writeView(root, course, id);
  }

  setContent(root, layout);
  open("question");
  count();
  return true;
}

function clock(minutes, alive) {
  let left = minutes * 60, timer = null;
  const text = () => `${String(Math.floor(left / 60)).padStart(2, "0")}:${String(left % 60).padStart(2, "0")}`;
  const button = h("button", { type: "button", class: "clock", onclick: toggle });
  function label() {
    button.textContent = timer ? text() : left === minutes * 60 ? `Bấm giờ ${minutes} phút` : `${text()} (tạm dừng)`;
  }
  function toggle() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    } else {
      if (left <= 0) left = minutes * 60;
      const end = Date.now() + left * 1000;
      timer = setInterval(() => {
        if (!alive()) return clearInterval(timer);
        left = Math.max(0, Math.round((end - Date.now()) / 1000));
        if (left === 0) {
          clearInterval(timer);
          timer = null;
          toast("Hết giờ. Bạn vẫn có thể viết tiếp.");
        }
        label();
      }, 1000);
    }
    label();
  }
  label();
  return button;
}

const WARNINGS = [
  ["The loaded model was trained on too few", "Mô hình này học từ quá ít bài, nên điểm chưa có ý nghĩa."],
  ["The loaded model does not score the four", "Mô hình này chỉ cho điểm tổng, không cho điểm từng tiêu chí."],
  ["The text does not look like ordinary", "Bài không giống văn xuôi tiếng Anh thông thường, nên điểm không đáng tin."],
];

// A number appears up front only if a trained model produced it.
function score(prediction) {
  const estimate = `${number(prediction.overall)}`;
  if (prediction.model_tier === "heuristic_fallback") {
    return h("div", { class: "score none" },
      h("p", {}, "Chưa có điểm band: máy chủ này chưa có mô hình chấm điểm đã huấn luyện. Phần góp ý bên dưới vẫn dùng được."),
      h("details", {}, h("summary", {}, "Xem ước lượng thử nghiệm"),
        h("p", {}, `Công thức viết tay cho ra ${estimate}. Công thức này chưa được kiểm chứng, đừng dùng nó để đánh giá bài.`)));
  }
  const { interval, rubric, warnings } = prediction;
  const notes = WARNINGS.filter(([start]) => warnings.some((w) => w.startsWith(start))).map(([, vietnamese]) => vietnamese);
  return h("div", { class: "score" },
    h("p", {}, h("strong", {}, estimate), " band ước lượng"),
    interval && h("p", {}, `Khoảng ${number(interval.nominal_coverage * 100)}%: từ ${interval.lower.toFixed(1)} đến ${interval.upper.toFixed(1)}`),
    rubric && h("ul", { class: "rubric" }, Object.entries(CRITERIA).map(([key, c]) => h("li", {}, `${c.name}: ${number(rubric[key])}`))),
    prediction.model_tier === "tabular_only" && h("p", {}, "Điểm này đến từ mô hình rút gọn, không có mạng nơ-ron."),
    notes.map((note) => h("p", {}, note)),
    h("p", { class: "small" }, "Đây là ước lượng của mô hình nghiên cứu, không phải kết quả IELTS chính thức."));
}
