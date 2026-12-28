import { h, inline, setContent, shuffled } from "./dom.js";
import { countAnswer, due, review, state } from "./store.js";
import { runSteps } from "./runner.js";

const SESSION = 10, NEW_WORDS = 5;

export function reviewView(root, course) {
  document.title = "Ôn tập | VeriScore";
  const steps = due("steps").filter((key) => course.step(key));
  const words = due("words").filter((id) => course.words.has(id));
  const fresh = [...course.words.keys()].filter((id) => !state.words[id]);
  const topics = [...new Set([...course.words.values()].map((w) => w.topic))];
  setContent(root, h("div", { class: "page" },
    h("h1", {}, "Ôn tập"),
    h("p", { class: "lead" }, "Câu bạn từng trả lời sai và từ bạn đang học sẽ quay lại sau 1, 3, 7, 14 rồi 30 ngày."),
    h("div", { class: "decks" },
      h("section", { class: "sheet deck" }, h("h2", {}, "Câu cần làm lại"),
        h("p", {}, steps.length ? `${steps.length} câu đến hạn hôm nay.` : "Không có câu nào đến hạn. Câu trả lời sai trong bài học sẽ xuất hiện ở đây."),
        h("button", { type: "button", class: "button", disabled: !steps.length, onclick: () => playSteps(root, course, steps) }, "Làm lại câu sai")),
      h("section", { class: "sheet deck" }, h("h2", {}, "Từ vựng"),
        h("p", {}, words.length ? `${words.length} từ đến hạn hôm nay.` : fresh.length ? `Chưa có từ nào đến hạn. Còn ${fresh.length} từ mới.` : "Hôm nay không có từ nào đến hạn."),
        h("div", { class: "actions" },
          words.length > 0 && h("button", { type: "button", class: "button", onclick: () => playWords(root, course, shuffled(words).slice(0, SESSION)) }, "Ôn từ đến hạn"),
          fresh.length > 0 && h("button", { type: "button", class: words.length ? "button quiet" : "button", onclick: () => playWords(root, course, fresh.slice(0, NEW_WORDS)) }, `Học ${Math.min(NEW_WORDS, fresh.length)} từ mới`)))),
    h("h2", {}, "Tất cả từ vựng"),
    topics.map((topic) => h("details", { class: "sheet topic" }, h("summary", {}, topic),
      h("ul", { class: "words" }, [...course.words.values()].filter((w) => w.topic === topic).map((w) =>
        h("li", {}, h("strong", { lang: "en" }, w.term), h("span", {}, w.meaning), h("em", { lang: "en" }, w.example), w.note && h("small", {}, inline(w.note)))))))));
}

function finished(root, text) {
  const heading = h("h1", { tabindex: "-1" }, "Xong lượt ôn này");
  setContent(root, h("section", { class: "finish" }, heading, h("p", { class: "lead" }, text),
    h("div", { class: "actions" }, h("a", { class: "button", href: "#/" }, "Về lộ trình"),
      h("button", { type: "button", class: "button quiet", onclick: () => window.dispatchEvent(new HashChangeEvent("hashchange")) }, "Ôn tiếp"))));
  heading.focus();
}

function playSteps(root, course, keys) {
  runSteps(root, {
    title: "Ôn tập", exit: "#/",
    items: shuffled(keys).slice(0, SESSION).map((key) => ({ key, step: course.step(key) })),
    onAnswer: (key, firstTry) => review("steps", key, firstTry),
    onDone: (results) => finished(root, `Bạn nhớ đúng ${results.filter(Boolean).length} trên ${results.length} câu.`),
  });
}

const plain = (text) => text.toLowerCase().replaceAll("’", "'").replace(/[^a-z0-9' -]/g, "").replace(/\s+/g, " ").trim();

function playWords(root, course, ids) {
  let index = 0, known = 0;
  const grade = (right) => {
    review("words", ids[index], right);
    countAnswer();
    known += right;
    index++;
    if (index < ids.length) show();
    else finished(root, `Bạn nhớ ${known} trên ${ids.length} từ.`);
  };
  const choices = (after) => h("div", { class: "actions" },
    h("button", { type: "button", class: "button quiet", onclick: () => grade(false) }, "Chưa nhớ"),
    h("button", { type: "button", class: "button", onclick: () => grade(true) }, after));

  function show() {
    const word = course.words.get(ids[index]);
    const back = h("div", { class: "card-back", "aria-live": "polite" });
    const full = () => [h("p", { class: "term", lang: "en" }, word.term), h("p", {}, word.meaning),
      h("p", { lang: "en", class: "passage" }, word.example), word.note && h("p", { class: "small" }, inline(word.note))].filter(Boolean);
    let front, first;
    if ((state.words[word.id]?.box ?? 0) < 2) {
      first = h("button", { type: "button", class: "button", onclick: () => { setContent(back, ...full().slice(1), choices("Nhớ rồi")); first.hidden = true; back.querySelector(".button:last-child").focus(); } }, "Xem nghĩa");
      front = [h("p", { class: "term", lang: "en" }, word.term), h("p", { class: "hint" }, "Nhớ lại nghĩa của từ rồi lật thẻ."), first];
    } else {
      // Known for a few days: now recall the English from the meaning.
      const input = h("input", { type: "text", lang: "en", autocomplete: "off", autocapitalize: "off", spellcheck: "false", "aria-label": "Từ tiếng Anh" });
      first = input;
      const form = h("form", { onsubmit: (e) => {
        e.preventDefault();
        const right = plain(input.value) === plain(word.term);
        form.hidden = true;
        setContent(back, h("strong", {}, right ? "Đúng rồi" : `Bạn viết: ${input.value.trim() || "(trống)"}`), ...full(),
          right ? h("div", { class: "actions" }, h("button", { type: "button", class: "button", onclick: () => grade(true) }, "Tiếp tục")) : choices("Tính là đúng"));
        back.querySelector("button").focus();
      } }, input, h("button", { type: "submit", class: "button" }, "Kiểm tra"));
      front = [h("p", { class: "term" }, word.meaning), h("p", { class: "hint" }, `Từ tiếng Anh bắt đầu bằng “${word.term[0]}”, chủ đề ${word.topic.toLowerCase()}.`), form];
    }
    setContent(root, h("section", { class: "cards" },
      h("div", { class: "runner-top" }, h("a", { class: "close", href: "#/", "aria-label": "Thoát" }, "✕"), h("p", {}, `Từ ${index + 1} trên ${ids.length}`)),
      h("div", { class: "sheet card" }, front, back)));
    first.focus();
  }
  show();
}
