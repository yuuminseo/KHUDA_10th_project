// 입력창 옆에 뜨는 버튼과 확인 화면. 판단은 모두 서버(파이프라인)가 한다.
const SOURCES = {
  request: "지시",
  document: "원본 문서",
  memory: "메모리",
  default: "기본값",
  user_answer: "답변",
};

const STYLE = `
:host { all: initial; }
* { box-sizing: border-box; font-family: "Pretendard", "Malgun Gothic", system-ui, sans-serif; }
[hidden] { display: none !important; }
button { cursor: pointer; font-size: 14px; border-radius: 8px; border: 1px solid #cbd2dc; background: #fff; color: #1d2733; padding: 9px 12px; }
button:hover { background: #f1f4f8; }
button:disabled { cursor: default; opacity: .55; }
button.primary { background: #1f5fbf; border-color: #1f5fbf; color: #fff; font-weight: 600; }
button.primary:hover:enabled { background: #194f9f; }
:is(button, textarea, input):focus-visible { outline: 2px solid #1f5fbf; outline-offset: 2px; }
.open { position: fixed; right: 20px; bottom: 110px; z-index: 2147483646; border-radius: 999px; padding: 10px 16px; box-shadow: 0 2px 10px #0003; }
.panel { position: fixed; right: 20px; top: 20px; bottom: 20px; width: min(400px, calc(100vw - 40px)); z-index: 2147483647; display: flex; flex-direction: column; background: #fff; color: #1d2733; border: 1px solid #d6dce5; border-radius: 12px; box-shadow: 0 8px 32px #0003; font-size: 14px; line-height: 1.5; }
header { display: flex; align-items: center; justify-content: space-between; padding: 12px 16px; border-bottom: 1px solid #e4e8ee; }
h2 { margin: 0; font-size: 16px; }
h3 { margin: 0; font-size: 14px; }
main { flex: 1; min-height: 0; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
p { margin: 0; }
.muted { color: #5a6675; font-size: 13px; }
textarea, input[type=text] { width: 100%; font-size: 14px; line-height: 1.5; color: #1d2733; background: #fff; border: 1px solid #cbd2dc; border-radius: 8px; padding: 10px; }
textarea { flex: 1 0 200px; resize: vertical; }
label { display: flex; gap: 8px; align-items: center; }
.row { display: flex; gap: 8px; }
.row > .primary, .row > input { flex: 1; }
.actions { position: sticky; bottom: -16px; margin: 0 -16px -16px; padding: 12px 16px; background: #fff; border-top: 1px solid #e4e8ee; display: flex; flex-direction: column; gap: 8px; }
.options { display: flex; flex-direction: column; gap: 8px; }
.options button { text-align: left; }
ul { list-style: none; margin: 0; padding: 0; }
li { padding: 7px 0; border-bottom: 1px solid #eef1f5; display: grid; grid-template-columns: 1fr auto; gap: 2px 8px; }
li b { font-weight: 600; }
li span:last-child { grid-column: 1 / -1; }
.tag { font-size: 12px; color: #40506a; background: #eaf0f8; border-radius: 4px; padding: 1px 6px; align-self: center; }
.status:empty { display: none; }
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
const openButton = el("button", { className: "open", textContent: "✦ PromptFit", onclick: open });
const panel = el(
  "section",
  { className: "panel", hidden: true, ariaLabel: "PromptFit" },
  el(
    "header",
    {},
    el("h2", { textContent: "PromptFit" }),
    el("button", { textContent: "닫기", onclick: close }),
  ),
  main,
);
panel.addEventListener("keydown", (event) => event.key === "Escape" && close());
root.append(openButton, panel);

let text = "";
let useLlm = true;
let job = 0; // 처리 중에 화면을 바꾸면 늦게 온 답을 버린다.
const newChat = crypto.randomUUID();

function open() {
  panel.hidden = false;
  openButton.hidden = true;
  text = composer.read() || text;
  showInput();
}

function close() {
  job += 1;
  panel.hidden = true;
  openButton.hidden = false;
}

function show(...children) {
  main.replaceChildren(...children.filter((child) => child !== null));
  main.scrollTop = 0;
}

function showInput(warning = null) {
  job += 1;
  const input = el("textarea", {
    value: text,
    ariaLabel: "원본 문서와 지시문",
    placeholder: "원본 문서를 붙여넣고, 마지막 줄에 지시문을 써 주세요.\n\n예) 이 보고서 좀 깔끔하게 다듬어 줘",
    oninput: () => {
      text = input.value;
      start.disabled = !text.trim();
    },
  });
  const llm = el("input", { type: "checkbox", checked: useLlm, onchange: () => (useLlm = llm.checked) });
  const start = el("button", {
    className: "primary",
    textContent: "프롬프트 만들기",
    disabled: !text.trim(),
    onclick: () =>
      request("/run", {
        request: {
          user_id: "local",
          conversation_id: conversationId(),
          instruction: text,
          target_model: composer.target,
        },
        use_llm: useLlm,
      }),
  });
  show(
    warning && el("p", { className: "warn", role: "alert", textContent: warning }),
    el("h3", { textContent: "원본 문서와 지시문" }),
    el("p", {
      className: "muted",
      textContent: "입력창의 글을 가져왔습니다. 문서가 첨부 파일로 바뀌었다면 여기에 직접 붙여넣어 주세요.",
    }),
    input,
    el("label", {}, llm, "로컬 LLM으로 보충 (몇 초 더 걸림)"),
    start,
  );
  input.focus();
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
    el("div", { className: "row" }, el("button", { textContent: "취소", onclick: () => showInput() })),
  );
  let reply;
  try {
    reply = await chrome.runtime.sendMessage({ path, body });
  } catch {
    reply = { error: "확장 프로그램과 연결이 끊겼습니다. 페이지를 새로고침해 주세요." };
  }
  if (current !== job) return;
  if (reply?.result?.status === "needs_answer") showQuestion(reply.result);
  else if (reply?.result) showResult(reply.result);
  else if (reply?.offline) {
    showInput("PromptFit 서버가 꺼져 있습니다. 프로젝트 폴더의 터미널에서 uv run python -m promptfit.server 를 실행해 주세요.");
  } else showInput(reply?.error ?? "답을 받지 못했습니다. 다시 시도해 주세요.");
}

function showQuestion(pending) {
  const { slot, text: question, options } = pending.question;
  const answer = (value) =>
    value.trim() && request("/resume", { pending, answer: { slot, value: value.trim() }, use_llm: useLlm });
  const input = el("input", {
    type: "text",
    ariaLabel: "직접 입력",
    placeholder: options.length ? "원하는 뜻이 없으면 직접 입력" : "직접 입력",
    // 한글 조합 중에 누른 Enter는 보내지 않는다.
    onkeydown: (event) => event.key === "Enter" && !event.isComposing && answer(input.value),
  });
  show(
    el("h3", { textContent: question }),
    el(
      "div",
      { className: "options" },
      ...options.map((option) => el("button", { textContent: option, onclick: () => answer(option) })),
    ),
    el("div", { className: "row" }, input, el("button", { textContent: "확인", onclick: () => answer(input.value) })),
    el("div", { className: "row" }, el("button", { textContent: "글 고치기", onclick: () => showInput() })),
  );
  (main.querySelector(".options button") ?? input).focus();
}

function showResult(result) {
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
  const insert = el("button", {
    className: "primary",
    textContent: "입력창에 넣기",
    onclick: async () => {
      insert.disabled = true;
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
  const back = el("button", { textContent: "글 고치기", onclick: () => showInput() });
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
      textContent: `${result.task_type} · 원본 문서 ${documentLength ? `${documentLength.toLocaleString()}자` : "없음"}`,
    }),
    el(
      "ul",
      {},
      ...result.decisions.map((d) =>
        item(d.slot.startsWith("표현:") ? `"${d.slot.slice(3)}"의 뜻` : d.slot, SOURCES[d.evidence[0].source], d.value),
      ),
      ...result.llm_directives.map((line) => item("보충한 지침", "로컬 LLM", line)),
      ...result.unresolved_slots.map((slot) => item(slot, "빈칸", "정하지 않음")),
    ),
    ...result.issues.map((issue) => el("p", { className: "warn", textContent: issue.message })),
    el("h3", { textContent: "최적화 프롬프트" }),
    prompt,
    el("div", { className: "actions" }, status, el("div", { className: "row" }, insert, copyButton, back)),
  );
  insert.focus({ preventScroll: true });
}

chrome.runtime.onMessage.addListener((message) => {
  if (message.type === "toggle") panel.hidden ? open() : close();
});

// 사이트가 화면을 새로 그리면서 버튼을 지우면 다시 붙인다.
const attach = () => host.isConnected || document.documentElement.append(host);
attach();
setInterval(attach, 1000);
