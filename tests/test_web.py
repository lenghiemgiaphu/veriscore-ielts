"""The learning web app: how it is served, and the parts of its JavaScript that hold rules."""

import json
import re
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from veriscore.api.app import WEB_DIR, create_app
from veriscore.learn.content import SYLLABUS, Check, Course, load_unit, passes
from veriscore.learn.schemas import CoachResponse

PROMPT = "Some cities are closing streets to cars. To what extent do you agree or disagree?"
ESSAY = (
    "Many cities is growing quickly, and streets are full of cars. I believe that closing some "
    "of them is a good idea because it makes the city safer.\r\n\r\nHowever, shops may lose "
    "customers \U0001f600 when the the road is closed to every car."
)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("no_models"))) as client:
        yield client


def run_js(script: str) -> object:
    """Run a module that sees the app's files as ``file(name)`` and prints JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    folder = json.dumps(f"{(WEB_DIR / 'js').as_uri()}/")
    prelude = f"const folder = {folder};" + """
        const memory = new Map();
        globalThis.window = { addEventListener() {} };
        Object.defineProperty(globalThis, "localStorage", { value: {
          getItem: (key) => memory.get(key) ?? null,
          setItem: (key, value) => memory.set(key, value),
        } });
        const file = (name) => import(new URL(name, folder));
        const print = (value) => console.log(JSON.stringify(value));
    """
    result = subprocess.run(
        [node, "--input-type=module", "-"], input=prelude + script, capture_output=True,
        encoding="utf-8", timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


# --- Serving ---


def test_pages_are_served_with_strict_headers(client):
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    policy = page.headers["content-security-policy"]
    assert "default-src 'self'" in policy
    assert "unsafe" not in policy
    assert page.headers["x-content-type-options"] == "nosniff"
    assert client.get("/missing.html").status_code == 404
    assert client.get("/..%2f..%2fapi/app.py").status_code == 404


def test_every_local_reference_exists(client):
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    paths = re.findall(r'(?:src|href)="(/[^"]*)"', page)
    scripts = sorted((WEB_DIR / "js").glob("*.js"))
    for script in scripts:
        source = script.read_text(encoding="utf-8")
        paths += [f"/js/{name}" for name in re.findall(r'from "\./([^"]+)"', source)]
    assert len(paths) > 10
    for path in set(paths):
        response = client.get(path)
        assert response.status_code == 200, path
        if path.endswith(".js"):  # browsers refuse modules with another type
            assert response.headers["content-type"].startswith("text/javascript")


def test_the_page_needs_no_other_host_and_no_inline_code():
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)|\son\w+=|\sstyle=", page)
    for path in [WEB_DIR / "index.html", WEB_DIR / "app.css", *(WEB_DIR / "js").glob("*.js")]:
        urls = re.findall(r"https?://[^\s\"')]+", path.read_text(encoding="utf-8"))
        assert [u for u in urls if not u.startswith("http://www.w3.org/")] == [], path.name


def test_the_api_still_answers_beside_the_web_app(client):
    for path in ("/health", "/metrics", "/api/v1/health", "/docs", "/openapi.json"):
        assert client.get(path).status_code == 200, path
    assert client.get("/api/v1/unknown").status_code == 404


def test_course_endpoint_serves_the_whole_syllabus(client):
    course = Course.model_validate(client.get("/api/v1/course").json())
    served = {unit.id: tuple(lesson.id for lesson in unit.lessons) for unit in course.units}
    assert served == SYLLABUS
    assert course.prompts and course.words


def test_coach_endpoint_marks_the_essay_as_sent(client):
    request = {"prompt": PROMPT, "essay": ESSAY, "task_type": "task2"}
    reply = client.post("/api/v1/coach", json=request)
    assert reply.status_code == 200
    feedback = CoachResponse.model_validate(reply.json())
    assert feedback.prediction.model_tier.value == "heuristic_fallback"
    assert feedback.prediction.fallback_reason
    marked = {mark.kind: ESSAY[mark.start : mark.end] for mark in feedback.marks}
    assert marked["repeated-word"] == "the the"  # after the emoji and the CRLF


def test_invalid_coach_request_does_not_echo_the_essay(client):
    reply = client.post("/api/v1/coach", json={"prompt": "", "essay": "private words"})
    assert reply.status_code == 422
    assert "private words" not in reply.text


# --- Rules in JavaScript ---


def test_writing_checks_agree_with_python():
    """The app and the content validator must accept the same answers."""
    checks = [
        step_check
        for unit in SYLLABUS
        for lesson in load_unit(unit).lessons
        for step in lesson.steps
        if step.kind == "write"
        for step_check in step.checks
    ]
    checks += [
        Check(label="x", type="includes_any", value=["don't", "e.g.", "as"]),
        Check(label="x", type="excludes_all", value=["85"]),
    ]
    texts = [
        "", "   ", "Because", "becauseof it", "It was, because\nof rain.", "I DON\u2019T know",
        "Sales rose to 185 units.", "Sales rose to 85%.", "e.g. trams", "has\u00a0as much",
        "Overall, car use fell while cycling became far more common, so I agree and also think.",
        "caf\u00e9as", "as_if",
    ]
    data = json.dumps([[c.model_dump() for c in checks], texts])
    found = run_js(
        f"const [checks, texts] = {data}; const {{ checkText }} = await file('steps.js');"
        "print(checks.map((check) => texts.map((text) => checkText(check, text))));"
    )
    assert found == [[passes(check, text) for text in texts] for check in checks]


def test_streak_and_spaced_review():
    result = run_js("""
        const s = await file("store.js");
        const out = { empty: s.streak() };
        s.state.days[s.day(-1)] = 3; s.state.days[s.day(-2)] = 1; s.state.days[s.day(-4)] = 9;
        out.untilYesterday = s.streak();
        s.countAnswer();
        out.withToday = s.streak();
        s.review("steps", "a#1", false);
        out.dueNow = s.due("steps");
        out.gaps = [];
        for (let i = 0; i < 8; i++) {
          s.review("steps", "a#1", true);
          out.gaps.push(s.daysBetween(s.day(), s.state.steps["a#1"].due));
        }
        out.dueLater = s.due("steps");
        s.review("steps", "a#1", false);
        out.again = s.due("steps");
        out.leap = s.day(1, new Date(2028, 1, 28));
        out.newYear = s.day(-1, new Date(2027, 0, 1));
        print(out);
    """)
    assert result == {
        "empty": 0, "untilYesterday": 2, "withToday": 3, "dueNow": ["a#1"],
        "gaps": [1, 3, 7, 14, 30, 60, 60, 60], "dueLater": [], "again": ["a#1"],
        "leap": "2028-02-29", "newYear": "2026-12-31",
    }


def test_imported_progress_is_checked():
    result = run_js("""
        const s = await file("store.js");
        s.finishLesson("f-plan", 6, 8); s.finishLesson("f-plan", 4, 8);
        const draft = { at: "2026-01-01T00:00:00Z", text: "One.", words: 1, failed: [], checks: 3 };
        s.recordDraft({ id: "e1", promptId: "p", title: "T", task: "task2", prompt: "P" }, draft);
        s.recordDraft({ id: "e1" }, { ...draft, text: "Two." });
        const copy = JSON.parse(JSON.stringify(s.state));
        const refused = [null, 5, [], {}, { version: 2 }].map(s.replaceState);
        const same = s.replaceState(copy) && JSON.stringify(s.state) === JSON.stringify(copy);
        s.replaceState({ version: 1, lessons: { a: 1, b: { done: "yesterday" } }, days: { x: 3 },
          steps: { q: { box: 99, due: "2026-01-01" }, r: { box: "1", due: "2026-01-01" } },
          essays: [{ id: "e" }, 4], drafts: { p: { text: 5 } },
          settings: { theme: "pink", goal: -1 } });
        const drafts = copy.essays[0].drafts.length;
        print({ refused, same, best: copy.lessons["f-plan"].best, drafts, state: s.state });
    """)
    assert result["refused"] == [False] * 5
    assert result["same"] is True
    assert (result["best"], result["drafts"]) == (6, 2)
    assert result["state"] == {
        "version": 1, "lessons": {}, "days": {}, "steps": {"q": {"box": 6, "due": "2026-01-01"}},
        "words": {}, "essays": [], "drafts": {}, "settings": {"theme": "auto", "goal": 20},
    }
