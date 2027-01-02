// 입력창 옆에 뜨는 버튼과 확인 화면. 판단은 모두 서버(파이프라인)가 한다.
const SOURCES = {
  request: "지시",
  document: "원본 문서",
  memory: "메모리",
  llm: "추론",
  default: "기본값",
  user_answer: "답변",
};

const TASKS = { 교정: "다듬기", 요약: "요약하기", "어조 변환": "말투 바꾸기" };

const STYLE = `
:host { all: initial; --accent: #1f5fbf; --accent-dark: #194f9f; --accent-soft: #eaf0f8; }
:host([data-mode=revise]) { --accent: #1c6b4f; --accent-dark: #155540; --accent-soft: #e6f2ed; }
:host([data-mode=image]) { --accent: #9a3b6e; --accent-dark: #7f2f5a; --accent-soft: #f7eaf1; }
* { box-sizing: border-box; font-family: "Pretendard", "Malgun Gothic", system-ui, sans-serif; }
[hidden] { display: none !important; }
button { cursor: pointer; font-size: 14px; border-radius: 8px; border: 1px solid #cbd2dc; background: #fff; color: #1d2733; padding: 9px 12px; }
button:hover { background: #f1f4f8; }
button:disabled { cursor: default; opacity: .55; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
button.primary:hover:enabled { background: var(--accent-dark); }
:is(button, textarea, input):focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.launch { position: fixed; right: 20px; bottom: 110px; z-index: 2147483646; display: flex; flex-direction: column; gap: 8px; }
.launch button { border-radius: 999px; padding: 10px 16px; box-shadow: 0 2px 10px #0003; }
.panel { position: fixed; right: 20px; top: 20px; bottom: 20px; width: min(400px, calc(100vw - 40px)); z-index: 2147483647; display: flex; flex-direction: column; background: #fff; color: #1d2733; border: 1px solid #d6dce5; border-radius: 12px; box-shadow: 0 8px 32px #0003; font-size: 14px; line-height: 1.5; }
header { display: flex; align-items: center; gap: 8px; border-top: 4px solid var(--accent); border-radius: 12px 12px 0 0; padding: 12px 16px; border-bottom: 1px solid #e4e8ee; }
h2 { margin: 0; font-size: 16px; flex: 1; }
h3 { margin: 0; font-size: 14px; }
main { flex: 1; min-height: 0; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
p { margin: 0; }
.muted { color: #5a6675; font-size: 13px; }
textarea, input[type=text] { width: 100%; font-size: 14px; line-height: 1.5; color: #1d2733; background: #fff; border: 1px solid #cbd2dc; border-radius: 8px; padding: 10px; }
textarea { flex: 1 0 200px; resize: vertical; }
textarea.half { flex-basis: 130px; }
textarea.short { flex: 0 0 auto; }
nav { display: flex; gap: 4px; padding: 8px 12px; border-bottom: 1px solid #e4e8ee; }
nav button { flex: 1; border-color: transparent; padding: 6px 10px; }
nav button[aria-pressed=true] { background: var(--accent-soft); font-weight: 600; }
nav.modes { padding: 10px 12px; }
nav.modes button { border-color: #cbd2dc; }
nav.modes button[aria-pressed=true] { background: var(--accent); border-color: var(--accent); color: #fff; }
label { display: flex; gap: 8px; align-items: center; }
.row { display: flex; gap: 8px; }
.row > .primary, .row > input { flex: 1; }
.actions { position: sticky; bottom: -16px; margin: 0 -16px -16px; padding: 12px 16px; background: #fff; border-top: 1px solid #e4e8ee; display: flex; flex-direction: column; gap: 8px; }
.options { display: flex; flex-direction: column; gap: 8px; }
.options button { text-align: left; }
.targets { flex-direction: row; }
.targets button { flex: 1; text-align: center; }
.options button[aria-pressed=true] { border-color: var(--accent); background: var(--accent-soft); font-weight: 600; }
.question { font-size: 17px; }
blockquote { margin: 0; padding: 6px 10px; border-left: 3px solid var(--accent); background: var(--accent-soft); font-size: 13px; overflow-wrap: anywhere; }
progress { width: 100%; height: 6px; accent-color: var(--accent); }
.answered li { border: 0; padding: 0; }
.answered button { width: 100%; display: flex; gap: 8px; text-align: left; border-color: transparent; padding: 6px 8px; font-size: 13px; }
.answered b { flex: 0 0 90px; }
.answered span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
ul { list-style: none; margin: 0; padding: 0; }
li { padding: 7px 0; border-bottom: 1px solid #eef1f5; display: grid; grid-template-columns: 1fr auto; gap: 2px 8px; }
li b { font-weight: 600; }
li span:last-child { grid-column: 1 / -1; }
.tag { font-size: 12px; color: #40506a; background: var(--accent-soft); border-radius: 4px; padding: 1px 6px; align-self: center; }
.status:empty { display: none; }
.findings { display: flex; flex-direction: column; gap: 8px; }
.finding { border-left: 3px solid #c77700; background: #fff9ef; padding: 8px 10px; display: flex; flex-direction: column; gap: 4px; overflow-wrap: anywhere; }
.template { text-align: left; display: flex; flex-direction: column; gap: 4px; }
.template b { font-size: 13px; }
.template span { overflow-wrap: anywhere; }
.save { border: 1px solid #d6dce5; border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
.warn { color: #7a4300; background: #fff4e0; border-radius: 8px; padding: 10px; overflow-wrap: anywhere; }
`;

/** 글을 HTML로 해석하지 않도록 화면은 모두 이 함수로 만든다. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child !== null));
  return node;
}

const host = document.createElement("promptfit-panel");
const root = host.attachShadow({ mode: "open" });
const sheet = new CSSStyleSheet();
sheet.replaceSync(STYLE);
root.adoptedStyleSheets = [sheet];
// 패널에서 누른 키를 사이트의 단축키가 가로채지 않게 한다.
for (const type of ["keydown", "keypress", "keyup", "paste", "copy", "cut"]) {
  host.addEventListener(type, (event) => event.stopPropagation());
}

const main = el("main");
const MODES = { revise: "✎ 원문 수정", generate: "✦ 글 생성", image: "▣ 이미지 생성" };
// 원본 문서 없이 한 줄로 시작하는 두 기능의 첫 화면
const START = {
  generate: {
    title: "어떤 글을 쓸까요?",
    guide: "한 줄로 적어도 됩니다. 날짜, 분위기, 분량처럼 빠진 것은 다음 화면에서 하나씩 묻습니다.",
    examples: ["동아리 회의 일정 잡는 메일 써줘", "교수님께 과제 기한 연장 부탁하는 메일 써줘", "친구 결혼식 축사 써줘"],
  },
  image: {
    title: "어떤 이미지를 만들까요?",
    guide: "그림, 사진, 포스터, 로고 등 무엇이든 됩니다. 그림체, 구도, 넣을 글자처럼 빠진 것은 다음 화면에서 묻습니다.",
    examples: ["동아리 홍보 포스터 예쁘게 만들어줘", "카페에서 공부하는 대학생 그림 감성적으로 그려줘", "이 사진 배경을 바다로 바꿔줘"],
  },
};
const SITES_FOR_IMAGE = { gpt: ["ChatGPT", "https://chatgpt.com/"], gemini: ["Gemini", "https://gemini.google.com/app"] };
const modeButtons = Object.entries(MODES).map(([value, textContent]) =>
  el("button", { textContent, value, onclick: () => go(value) }),
);
const reviseTab = el("button", { textContent: "프롬프트 만들기", onclick: () => showRevise() });
const checkTab = el("button", { textContent: "답변 검사", onclick: () => showCheckInput() });
const tabs = el("nav", {}, reviseTab, checkTab);
const launch = el(
  "div",
  { className: "launch" },
  ...Object.entries(MODES).map(([value, textContent]) => el("button", { textContent, onclick: () => open(value) })),
);
const panel = el(
  "section",
  { className: "panel", hidden: true, ariaLabel: "PromptFit" },
  el("header", {}, el("h2", { textContent: "PromptFit" }), el("button", { textContent: "닫기", onclick: close })),
  el("nav", { className: "modes", ariaLabel: "기능" }, ...modeButtons),
  tabs,
  main,
);
panel.addEventListener("keydown", (event) => event.key === "Escape" && close());
root.append(launch, panel);

let mode = "generate";
const topics = { generate: "", image: "" }; // 어떤 글이나 이미지를 만들지
let imageTarget = composer.target === "claude" ? "gpt" : composer.target; // Claude는 이미지를 만들지 못한다.
let source = { document: "", instruction: "" }; // 원문 수정: 고칠 글과 지시문
let chosenTask = null; // 도구가 잘못 이해했을 때 사용자가 고른 작업: { instruction, task }
let answers = {}; // 질문에 답한 값
let asked = ""; // 이 답을 받은 요청. 요청이 바뀌면 앞 글의 날짜나 장소가 섞이지 않게 답을 비운다.
let taken = ""; // 입력창에서 마지막으로 가져온 글
let useLlm = true;
let job = 0; // 처리 중에 화면을 바꾸면 늦게 온 답을 버린다.
let made = null; // 마지막으로 입력창에 넣은 프롬프트의 원본 문서와 조건. 답변을 검사할 때 쓴다.
let saved = null; // 저장했거나 골라 쓴 템플릿 { id, keyword, completed }. 답변을 예시로 더할 때 쓴다.
let check = { document: "", answer: "" };
const newChat = crypto.randomUUID();
const OFFLINE =
  "PromptFit 서버가 꺼져 있습니다. 프로젝트 폴더의 터미널에서 uv run python -m promptfit.server 를 실행해 주세요.";

const looksLikeImage = (text) =>
  /그려\s?(?:줘|주)|(?:그림|이미지|일러스트|포스터|로고|아이콘|캐릭터|썸네일)[을를]?\s*(?:\S+\s){0,2}(?:만들|생성|디자인)/.test(text);

/** 문단이 나뉘거나 긴 글이면 고칠 문서가 들어 있다고 본다. */
const looksLikeDocument = (text) => /\n\s*\S/.test(text) || text.length > 200;

/** 입력창에 새로 쓴 글. 이미 가져왔거나 우리가 넣은 프롬프트면 빈 글을 돌려준다. */
function newText() {
  const typed = composer.read();
  const squeeze = (value) => value.replace(/\s+/g, "");
  if (!typed || typed === taken || squeeze(typed) === squeeze(made?.prompt ?? "")) return "";
  return typed;
}

function open(wanted = null) {
  panel.hidden = false;
  launch.hidden = true;
  // 프롬프트를 넣은 뒤 새 답변이 나왔으면 바로 검사할 수 있게 연다.
  const answer = composer.readAnswer();
  if ((!wanted || wanted === "revise") && made?.document && answer && answer !== made.previousAnswer) {
    setMode("revise");
    return showCheckInput();
  }
  const text = newText();
  const guess = looksLikeDocument(text) ? "revise" : looksLikeImage(text) ? "image" : "generate";
  go(wanted ?? (text ? guess : mode));
}

function close() {
  job += 1;
  panel.hidden = true;
  launch.hidden = false;
}

function setMode(value) {
  mode = value;
  host.dataset.mode = mode;
  for (const button of modeButtons) button.ariaPressed = String(button.value === mode);
  tabs.hidden = mode !== "revise";
}

/** 기능의 첫 화면을 열고, 입력창에 새로 쓴 글이 있으면 알맞은 칸에 담는다. */
function go(value) {
  setMode(value);
  const text = newText();
  if (mode === "revise") return text ? fillRevise(text) : showRevise();
  if (text && !looksLikeDocument(text)) {
    topics[mode] = text;
    taken = text;
  }
  showTopic();
}

async function fillRevise(text) {
  const current = ++job;
  const { result } = await send("/split", { text });
  if (current !== job) return;
  taken = text;
  // 나누지 못했으면 긴 글은 문서로, 짧은 글은 지시문으로 본다.
  if (result?.document) source = { document: result.document, instruction: result.instruction };
  else if (looksLikeDocument(text)) source = { document: text, instruction: "" };
  else source.instruction = text;
  showRevise();
}

function selectTab(tab) {
  for (const button of [reviseTab, checkTab]) button.ariaPressed = String(button === tab);
}

/** 서버에 보내고 { result }, { offline }, { error } 중 하나를 받는다. */
async function send(path, body) {
  try {
    return (await chrome.runtime.sendMessage({ path, body })) ?? { error: "답을 받지 못했습니다. 다시 시도해 주세요." };
  } catch {
    return { error: "확장 프로그램과 연결이 끊겼습니다. 페이지를 새로고침해 주세요." };
  }
}

function show(...children) {
  main.replaceChildren(...children.filter((child) => child !== null));
  main.scrollTop = 0;
}

const alertBox = (text) => text && el("p", { className: "warn", role: "alert", textContent: text });

/** 고른 기능의 첫 화면. */
const showStart = (warning = null) => (mode === "revise" ? showRevise(warning) : showTopic(warning));

function run() {
  const fields =
    mode === "revise"
      ? { instruction: source.instruction.trim(), document: source.document.trim() }
      : { instruction: topics[mode].trim() };
  if (mode === "revise" && chosenTask?.instruction === fields.instruction) fields.task_type = chosenTask.task;
  const wanted = JSON.stringify([mode, fields]);
  if (wanted !== asked) answers = {};
  asked = wanted;
  request("/run", {
    request: {
      user_id: "local",
      conversation_id: conversationId(),
      target_model: mode === "image" ? imageTarget : composer.target,
      mode,
      ...fields,
    },
    use_llm: useLlm,
  });
}

// --- 글 생성, 이미지 생성 ---

function showTopic(warning = null) {
  job += 1;
  const { title, guide, examples } = START[mode];
  const input = el("textarea", {
    className: "short",
    rows: 4,
    value: topics[mode],
    ariaLabel: title,
    placeholder: `예) ${examples[0]}`,
    oninput: () => {
      topics[mode] = input.value;
      start.disabled = !input.value.trim();
    },
  });
  const start = el("button", { className: "primary", textContent: "다음", disabled: !topics[mode].trim(), onclick: run });
  const pick = (example) => {
    topics[mode] = input.value = example;
    start.disabled = false;
    input.focus();
  };
  const llm = el("input", { type: "checkbox", checked: useLlm, onchange: () => (useLlm = llm.checked) });
  show(
    alertBox(warning),
    answerBox(),
    el("h3", { className: "question", textContent: title }),
    el("p", { className: "muted", textContent: guide }),
    input,
    ...(mode === "image" && composer.target === "claude" ? imageTargets() : []),
    mode === "generate" ? el("label", {}, llm, "로컬 LLM으로 판단 (몇 초 더 걸림)") : null,
    start,
    el("p", { className: "muted", textContent: "예시로 시작하기" }),
    el(
      "div",
      { className: "options" },
      ...examples.map((example) => el("button", { textContent: example, onclick: () => pick(example) })),
    ),
  );
  input.focus();
}

/** Claude에서는 이미지를 어디에서 만들지 고른다. */
function imageTargets() {
  const names = { gpt: "ChatGPT", gemini: "Gemini", claude: "Claude (단순한 도안)" };
  const buttons = Object.entries(names).map(([value, textContent]) =>
    el("button", {
      textContent,
      ariaPressed: String(value === imageTarget),
      onclick: () => {
        imageTarget = value;
        for (const button of buttons) button.ariaPressed = String(button.textContent === textContent);
      },
    }),
  );
  return [
    el("p", {
      className: "muted",
      textContent: "Claude는 사진이나 세밀한 그림을 만들지 못합니다. 프롬프트를 어디에 쓸지 골라 주세요.",
    }),
    el("div", { className: "row options targets" }, ...buttons),
  ];
}

// --- 원문 수정 ---

function showRevise(warning = null) {
  job += 1;
  selectTab(reviseTab);
  const ready = () => source.document.trim() && source.instruction.trim();
  const box = (key, props) => {
    const input = el("textarea", {
      ...props,
      value: source[key],
      oninput: () => {
        source[key] = input.value;
        start.disabled = !ready();
      },
    });
    return input;
  };
  const start = el("button", {
    className: "primary",
    textContent: "프롬프트 만들기",
    disabled: !ready(),
    onclick: run,
  });
  const llm = el("input", { type: "checkbox", checked: useLlm, onchange: () => (useLlm = llm.checked) });
  const documentBox = box("document", {
    ariaLabel: "원본 문서",
    placeholder: "고칠 글을 붙여넣어 주세요. 문서가 첨부 파일로 바뀌었다면 여기에 직접 붙여넣으면 됩니다.",
  });
  const instructionBox = box("instruction", {
    className: "short",
    rows: 3,
    ariaLabel: "지시문",
    placeholder: "예) 이 보고서 좀 깔끔하게 다듬어 줘",
  });
  show(
    alertBox(warning),
    el("h3", { textContent: "원본 문서" }),
    documentBox,
    el("h3", { textContent: "어떻게 고칠까요?" }),
    instructionBox,
    el("label", {}, llm, "로컬 LLM으로 판단 (몇 초 더 걸림)"),
    start,
  );
  (source.document ? instructionBox : documentBox).focus();
}

/** 새 대화는 주소에 대화 번호가 없으므로 이 페이지에서만 쓰는 번호를 붙인다. */
function conversationId() {
  const id = location.pathname.match(/[0-9a-f-]{16,}/i);
  return `${composer.target}:${id ? id[0] : newChat}`;
}

async function request(path, body) {
  const current = ++job;
  show(
    el("p", { role: "status", textContent: "프롬프트를 만드는 중입니다…" }),
    el("div", { className: "row" }, el("button", { textContent: "취소", onclick: () => showStart() })),
  );
  const reply = await send(path, body);
  if (current !== job) return;
  const { result } = reply;
  if (result?.status === "needs_template") showTemplates(result);
  else if (result?.status === "needs_answer") showQuestion(result);
  else if (result) showResult(result, body.pending);
  else showStart(reply.offline ? OFFLINE : reply.error);
}

/** 규칙으로 작업을 확신하지 못했을 때, 어떻게 이해했는지 보여 주고 바꿀 수 있게 한다. */
function taskPicker({ request: { task_type: chosen, instruction }, task_type: task, task_confidence: confidence }) {
  if (!TASKS[task] || (confidence === 1 && !chosen)) return null;
  const pick = (value) => {
    if (value === task) return;
    chosenTask = { instruction, task: value };
    run();
  };
  return el(
    "div",
    { className: "tasks", role: "group", ariaLabel: "작업 유형" },
    el("p", { className: "muted", textContent: "확실하지 않아 짐작한 작업입니다. 다르면 바꿔 주세요." }),
    el(
      "div",
      { className: "row options targets" },
      ...Object.entries(TASKS).map(([value, textContent]) =>
        el("button", { textContent, ariaPressed: String(value === task), onclick: () => pick(value) }),
      ),
    ),
  );
}

// --- 템플릿 ---

const summary = (conditions) =>
  Object.entries(conditions).map(([slot, value]) => `${slotName(slot)}: ${value}`).join(" · ");

/** 저장해 둔 템플릿 가운데 하나를 고르거나, 쓰지 않고 새로 만든다. */
function showTemplates(pending) {
  job += 1;
  const choose = (template_id) => request("/choose", { pending, template_id, use_llm: useLlm });
  const cards = pending.templates.map((template) =>
    el(
      "button",
      { className: "template", onclick: () => choose(template.id) },
      el("b", { textContent: summary(template.conditions) || "정한 조건 없음" }),
      el("span", { className: "muted", textContent: shorten(template.instruction) }),
      el("span", {
        className: "muted",
        textContent: [
          `${template.use_count}번 사용`,
          new Date(template.last_used_at).toLocaleDateString("ko-KR"),
          template.answer ? "결과문 예시 있음" : "",
        ].filter(Boolean).join(" · "),
      }),
    ),
  );
  show(
    el("h3", { className: "question", textContent: `"${pending.keyword}" 템플릿을 쓸까요?` }),
    el("p", { className: "muted", textContent: "고르면 저장한 조건을 그대로 쓰고 질문하지 않습니다." }),
    el("div", { className: "options" }, ...cards),
    el(
      "div",
      { className: "row" },
      el("button", { textContent: "이전", onclick: () => showStart() }),
      el("button", { textContent: "쓰지 않고 새로 만들기", onclick: () => choose(null) }),
    ),
  );
  cards[0].focus();
}

const shorten = (text) => (text.length > 60 ? `${text.slice(0, 60)}…` : text);

/** 결과 화면에서 템플릿으로 저장할지 묻는다. 누르지 않으면 저장하지 않는다. */
function saveBox(result) {
  const used = result.template;
  if (used && !result.template_changed) {
    if (!used.answer) saved = { id: used.id, keyword: used.keyword, completed: result };
    return null;
  }
  const box = el("section", { className: "save", ariaLabel: "템플릿 저장" });
  const status = el("p", { className: "muted status", role: "status" });
  const keyword = el("input", {
    type: "text",
    maxLength: 40,
    ariaLabel: "키워드",
    value: used?.keyword ?? [result.document_type, result.task_type].filter(Boolean).join(" "),
    oninput: () => buttons.forEach((button) => (button.disabled = !keyword.value.trim())),
  });
  const save = async (template_id) => {
    buttons.forEach((button) => (button.disabled = true));
    const reply = await send("/template", { completed: result, keyword: keyword.value, template_id });
    if (!reply.result) {
      buttons.forEach((button) => (button.disabled = false));
      status.textContent = reply.offline ? OFFLINE : reply.error;
      return;
    }
    saved = { id: reply.result.id, keyword: reply.result.keyword, completed: result };
    box.replaceChildren(
      el("p", { role: "status", textContent: `"${saved.keyword}"(으)로 저장했습니다. 비슷한 요청을 하면 다시 보여 드립니다.` }),
    );
  };
  const buttons = used
    ? [
        el("button", { className: "primary", textContent: "템플릿 갱신", onclick: () => save(used.id) }),
        el("button", { textContent: "새 템플릿으로 저장", onclick: () => save(null) }),
      ]
    : [el("button", { textContent: "이 키워드로 저장", onclick: () => save(null) })];
  box.append(
    el("h3", { textContent: used ? "템플릿과 달라진 조건이 있습니다" : "이 키워드로 저장할까요?" }),
    el("p", {
      className: "muted",
      textContent: used
        ? "갱신하지 않으면 저장해 둔 템플릿이 그대로 남습니다."
        : "저장하면 다음에 비슷한 요청을 할 때 같은 조건을 다시 쓸 수 있습니다.",
    }),
    keyword,
    el("div", { className: "row" }, ...buttons),
    status,
  );
  return box;
}

/** 저장한 템플릿으로 받은 답변이 마음에 들면 결과문 예시로 더한다. */
function answerBox() {
  const answer = composer.readAnswer();
  const fits = saved && made?.completed === saved.completed && saved.completed.request.mode !== "image";
  if (!fits || !answer || answer === made.previousAnswer) return null;
  const { id, keyword, completed } = saved;
  const status = el("p", { className: "muted status", role: "status" });
  const button = el("button", {
    textContent: "이 답변을 예시로 저장",
    onclick: async () => {
      button.disabled = true;
      const reply = await send("/template", { completed, keyword, answer, template_id: id });
      button.disabled = Boolean(reply.result);
      if (reply.result && saved?.id === id) saved = null;
      status.textContent = reply.result ? "저장했습니다." : reply.offline ? OFFLINE : reply.error;
    },
  });
  return el(
    "section",
    { className: "save", ariaLabel: "답변 저장" },
    el("p", { textContent: `방금 받은 답변이 마음에 드나요? "${keyword}" 템플릿에 예시로 넣어 두면 다음에도 비슷하게 씁니다.` }),
    button,
    status,
  );
}

// --- 질문 ---

/** 한 화면에 하나씩 묻는다. 모두 건너뛸 수 있고, 앞의 답으로 돌아가 고칠 수 있다. */
function showQuestion(pending, step = 0) {
  job += 1;
  const questions = [pending.question, ...pending.more_questions];
  const { slot, text, options, example, multiline, quote, final_options: finals } = questions[step];
  const last = step === questions.length - 1;
  const finish = () => {
    // "맞춤법만"처럼 끝내는 답을 골랐으면 전에 답해 둔 다른 조건은 보내지 않는다.
    const closing = questions.filter((q) => q.final_options.includes(answers[q.slot]));
    const given = (closing.length ? closing : questions)
      .filter((q) => answers[q.slot]).map((q) => ({ slot: q.slot, value: answers[q.slot] }));
    request("/resume", { pending, answers: given, use_llm: useLlm });
  };
  const move = () => (last ? finish() : showQuestion(pending, step + 1));
  const answer = (value) => {
    answers[slot] = value.trim();
    finals.includes(answers[slot]) ? finish() : move();
  };
  const current = answers[slot] ?? "";
  const choices = el(
    "div",
    { className: "options" },
    ...options.map((option) =>
      el("button", { textContent: option, ariaPressed: String(option === current), onclick: () => answer(option) }),
    ),
  );
  const input = el(multiline ? "textarea" : "input", {
    ...(multiline ? { className: "short", rows: 4 } : { type: "text" }),
    value: options.includes(current) ? "" : current,
    ariaLabel: options.length ? "직접 입력" : text,
    placeholder: example ? `예) ${example}` : options.length ? "원하는 답이 없으면 직접 입력" : "직접 입력",
    oninput: () => (next.disabled = !input.value.trim() && !options.includes(current)),
    // 한글 조합 중에 누른 Enter는 보내지 않는다.
    onkeydown: (event) => {
      if (event.key === "Enter" && !event.isComposing && !multiline && !next.disabled) next.click();
    },
  });
  const next = el("button", {
    className: "primary",
    textContent: last ? "프롬프트 만들기" : "다음",
    disabled: !current,
    onclick: () => answer(input.value.trim() || current),
  });
  const answered = questions.map((q, index) => [q, index]).filter(([q, index]) => index < step && answers[q.slot]);
  show(
    step ? null : taskPicker(pending),
    questions.length > 1 ? el("p", { className: "muted", textContent: `질문 ${step + 1} / ${questions.length}` }) : null,
    questions.length > 1 ? el("progress", { max: questions.length, value: step + 1, ariaLabel: "질문 진행" }) : null,
    el("h3", { className: "question", textContent: text }),
    quote ? el("blockquote", { textContent: quote, ariaLabel: "원본 문장" }) : null,
    choices,
    input,
    el(
      "div",
      { className: "row" },
      el("button", { textContent: "이전", onclick: () => (step ? showQuestion(pending, step - 1) : showStart()) }),
      next,
      el("button", { textContent: "건너뛰기", onclick: () => answer("") }),
    ),
    answered.length ? el("p", { className: "muted", textContent: "지금까지 답한 내용 (누르면 고칠 수 있습니다)" }) : null,
    answered.length
      ? el(
          "ul",
          { className: "answered" },
          ...answered.map(([q, index]) =>
            el(
              "li",
              {},
              el(
                "button",
                { onclick: () => showQuestion(pending, index) },
                el("b", { textContent: slotName(q.slot) }),
                el("span", { textContent: answers[q.slot] }),
              ),
            ),
          ),
        )
      : null,
    last || questions.length === 1
      ? null
      : el("button", { textContent: "나머지는 건너뛰고 바로 만들기", onclick: () => {
          if (input.value.trim()) answers[slot] = input.value.trim();
          finish();
        } }),
  );
  (current || !options.length ? input : choices.querySelector("button")).focus();
}

function slotName(slot) {
  if (slot === "타겟") return "읽는 사람";
  return slot.startsWith("표현:") ? `"${slot.slice(3)}"의 뜻` : slot;
}

function showResult(result, pending = null) {
  const prompt = el("textarea", { value: result.prompt, ariaLabel: "최적화 프롬프트" });
  const status = el("p", { className: "muted status", role: "status" });
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(prompt.value);
      return true;
    } catch {
      prompt.select();
      return document.execCommand("copy");
    }
  };
  // 다른 사이트에서 쓸 프롬프트는 이 입력창에 넣지 않고 복사한 뒤 그 사이트를 연다.
  const elsewhere = result.request.target_model !== composer.target && SITES_FOR_IMAGE[result.request.target_model];
  const leave = elsewhere && el("button", {
    className: "primary",
    textContent: `복사하고 ${elsewhere[0]} 열기`,
    onclick: async () => {
      if (!(await copy())) return (status.textContent = "복사하지 못했습니다. 최적화 프롬프트를 직접 복사해 주세요.");
      status.textContent = `복사했습니다. ${elsewhere[0]} 입력창에 붙여넣어 주세요.`;
      window.open(elsewhere[1], "_blank", "noopener");
    },
  });
  const insert = leave || el("button", {
    className: "primary",
    textContent: "입력창에 넣기",
    onclick: async () => {
      insert.disabled = true;
      const previousAnswer = composer.readAnswer();
      made = {
        completed: result,
        document: result.request.document ?? "",
        task_type: result.task_type,
        conditions: Object.fromEntries(result.decisions.map((d) => [d.slot, d.value])),
        previousAnswer,
        prompt: prompt.value,
      };
      check = { document: made.document, answer: "" };
      if (await composer.write(prompt.value)) return close();
      insert.disabled = false;
      status.textContent = (await copy())
        ? "입력창에 넣지 못해 복사해 두었습니다. 입력창을 비우고 붙여넣어 주세요."
        : "입력창에 넣지 못했습니다. 최적화 프롬프트를 직접 복사해 주세요.";
    },
  });
  const copyButton = el("button", {
    textContent: "복사",
    onclick: async () => (status.textContent = (await copy()) ? "복사했습니다." : "복사하지 못했습니다."),
  });
  const back = pending?.status === "needs_template"
    ? el("button", { textContent: "템플릿 다시 고르기", onclick: () => showTemplates(pending) })
    : pending
    ? el("button", { textContent: "답 고치기", onclick: () => showQuestion(pending) })
    : el("button", { textContent: "처음으로", onclick: () => showStart() });
  const item = (name, source, value) =>
    el(
      "li",
      {},
      el("b", { textContent: name }),
      el("span", { className: "tag", textContent: source }),
      el("span", { textContent: value }),
    );
  const documentLength = result.request.document?.length;
  show(
    el("h3", { textContent: "이렇게 이해했습니다" }),
    el("p", {
      className: "muted",
      textContent:
        result.request.mode === "image"
          ? "이미지 생성"
          : result.request.mode === "generate"
          ? `글 생성${result.document_type ? ` · ${result.document_type}` : ""}${documentLength ? ` · 참고 자료 ${documentLength.toLocaleString()}자` : ""}`
          : `${result.task_type}${result.document_type ? ` · ${result.document_type}` : ""} · 원본 문서 ${documentLength ? `${documentLength.toLocaleString()}자` : "없음"}`,
    }),
    taskPicker(result),
    el(
      "ul",
      {},
      ...result.decisions.map((d) =>
        item(slotName(d.slot), SOURCES[d.evidence[0].source], d.value),
      ),
      ...result.llm_directives.map((line) => item("보충한 지침", "로컬 LLM", line)),
      ...result.unresolved_slots.map((slot) => item(slotName(slot), "빈칸", "정하지 않음")),
    ),
    ...result.issues.map((issue) => el("p", { className: "warn", textContent: issue.message })),
    el("h3", { textContent: "최적화 프롬프트" }),
    prompt,
    saveBox(result),
    el("div", { className: "actions" }, status, el("div", { className: "row" }, insert, copyButton, back)),
  );
  insert.focus({ preventScroll: true });
}

// --- 답변 검사 ---

function showCheckInput(warning = null) {
  job += 1;
  selectTab(checkTab);
  check.document ||= source.document;
  if (!warning) check.answer = composer.readAnswer() || check.answer;
  const ready = () => check.document.trim() && check.answer.trim();
  const box = (key, label, placeholder) => {
    const input = el("textarea", {
      className: "half",
      value: check[key],
      ariaLabel: label,
      placeholder,
      oninput: () => {
        check[key] = input.value;
        start.disabled = !ready();
      },
    });
    return input;
  };
  const llm = el("input", { type: "checkbox", checked: useLlm, onchange: () => (useLlm = llm.checked) });
  const start = el("button", { className: "primary", textContent: "검사하기", disabled: !ready(), onclick: runCheck });
  show(
    alertBox(warning),
    answerBox(),
    el("h3", { textContent: "원본 문서" }),
    box("document", "원본 문서", "고치기 전의 글을 붙여넣어 주세요."),
    el("h3", { textContent: "AI의 답변" }),
    box("answer", "AI의 답변", "AI가 고쳐 준 글을 붙여넣어 주세요."),
    el("label", {}, llm, "로컬 LLM으로 뜻도 확인 (문장마다 몇 초)"),
    start,
  );
}

async function runCheck() {
  const current = ++job;
  const document = check.document.trim();
  const answer = check.answer.trim();
  // 원본을 바꿔 넣었으면 앞에서 만든 프롬프트의 조건과 상관없는 글이다.
  const known = made?.document === document ? { task_type: made.task_type, conditions: made.conditions } : {};
  const findings = el("div", { className: "findings" });
  const status = el("p", { role: "status", textContent: "숫자와 분량을 확인하는 중입니다…" });
  const back = el("button", { textContent: "취소", onclick: () => showCheckInput() });
  show(status, findings, el("div", { className: "row" }, back));

  const reply = await send("/check", { document, answer, ...known });
  if (current !== job) return;
  if (!reply.result) return showCheckInput(reply.offline ? OFFLINE : reply.error);
  for (const finding of reply.result.findings) {
    addFinding(findings, finding.message, ...finding.sentences.map((s) => `답변: ${s}`));
  }

  const sentences = useLlm ? reply.result.sentences : [];
  let checked = 0;
  let failure = null;
  for (const sentence of sentences) {
    status.textContent = `뜻이 달라졌는지 확인하는 중입니다… (${checked + 1}/${sentences.length}문장)`;
    const { result, offline, error } = await send("/check/sentence", { document, sentence });
    if (current !== job) return;
    if (!result) {
      failure = offline ? OFFLINE : error;
      break;
    }
    checked += 1;
    if (!result.supported) {
      addFinding(
        findings,
        "원본에 없는 내용이거나 뜻이 달라졌을 수 있습니다.",
        `답변: ${sentence}`,
        result.closest ? `원본: ${result.closest}` : "원본에서 비슷한 문장을 찾지 못했습니다.",
      );
    }
  }
  const count = findings.childElementCount;
  status.textContent = count ? `확인해 볼 곳이 ${count}개 있습니다.` : "문제가 될 만한 곳을 찾지 못했습니다.";
  if (failure) {
    const left = `${sentences.length}문장 중 ${sentences.length - checked}문장은 뜻을 확인하지 못했습니다.`;
    status.after(el("p", { className: "warn", role: "alert", textContent: `${left} ${failure}` }));
  }
  findings.after(el("p", { className: "muted", textContent: scope(reply.result.sentences.length, checked) }));
  back.textContent = "다시 검사";
}

/** 무엇을 확인했고 무엇을 확인하지 않았는지 알린다. */
function scope(total, checked) {
  if (checked) return "뜻은 작은 로컬 모델이 확인해 틀리거나 놓칠 수 있습니다. 중요한 문장은 직접 비교해 주세요.";
  if (total) return "숫자, 분량, 문장 끝만 확인했습니다. 뜻이 달라졌는지는 확인하지 않았습니다.";
  return "숫자, 분량, 문장 끝을 확인했습니다. 뜻을 비교할 문장은 없었습니다.";
}

function addFinding(list, message, ...details) {
  list.append(
    el(
      "div",
      { className: "finding" },
      el("b", { textContent: message }),
      ...details.map((detail) => el("span", { textContent: detail })),
    ),
  );
}

chrome.runtime.onMessage.addListener((message) => {
  if (message.type === "toggle") panel.hidden ? open() : close();
});

// 사이트가 화면을 새로 그리면서 버튼을 지우면 다시 붙인다.
const attach = () => host.isConnected || document.documentElement.append(host);
attach();
setInterval(attach, 1000);
