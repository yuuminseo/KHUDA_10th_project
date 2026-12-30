// AI 사이트의 입력창을 찾아 읽고 쓰고, 답변을 읽는다. 사이트 화면이 바뀌면 SITES의 선택자만 고친다.
const SITES = {
  "claude.ai": {
    target: "claude",
    selector: '[data-testid="chat-input"], div.ProseMirror[contenteditable="true"]',
    answer: ".font-claude-response, .font-claude-message",
  },
  "chatgpt.com": {
    target: "gpt",
    selector: "#prompt-textarea, #mobile-composer-prompt",
    answer: '[data-message-author-role="assistant"]',
  },
  "gemini.google.com": {
    target: "gemini",
    selector: 'rich-textarea [contenteditable="true"]',
    answer: "message-content",
  },
};

const composer = {
  target: SITES[location.hostname].target,

  find() {
    const visible = (el) => {
      const { width, height } = el.getBoundingClientRect();
      return width > 0 && height > 0;
    };
    const known = [...document.querySelectorAll(SITES[location.hostname].selector)].find(visible);
    if (known) return known;
    const boxes = [...document.querySelectorAll('textarea, [contenteditable="true"]')];
    return boxes.filter(visible).at(-1) ?? null;
  },

  read() {
    const box = this.find();
    if (!box) return "";
    if ("value" in box) return box.value.trim();
    const blocks = [...box.children];
    if (!blocks.length || blocks.some((el) => el.tagName !== "P")) return box.innerText.trim();
    // innerText는 문단마다 빈 줄을 넣거나 빼므로 문단을 직접 잇는다.
    const lines = blocks.map((p) => p.innerText.replace(/\n$/, ""));
    const hasBlankLine = lines.some((line, i) => !line.trim() && i < lines.length - 1);
    return lines.join(hasBlankLine ? "\n" : "\n\n").trim();
  },

  // 마지막 답변. 찾지 못하면 빈 글을 돌려주고, 사용자가 직접 붙여넣는다.
  readAnswer() {
    const answers = [...document.querySelectorAll(SITES[location.hostname].answer)];
    return answers.at(-1)?.innerText.trim() ?? "";
  },

  // 성공하면 true. 넣은 뒤 다시 읽어, 글이 빠졌으면 다른 방법을 쓴다.
  async write(text) {
    const box = this.find();
    if (!box) return false;
    const squeeze = (value) => value.replace(/\s+/g, "");
    const written = async () => {
      await new Promise((done) => setTimeout(done, 150)); // 편집기가 화면을 다시 그릴 시간
      const now = this.find();
      return now !== null && squeeze("value" in now ? now.value : now.innerText) === squeeze(text);
    };
    const select = () => {
      box.focus();
      if ("value" in box) box.select();
      else getSelection().selectAllChildren(box);
    };

    select();
    document.execCommand("insertText", false, text);
    if (await written()) return true;

    select();
    const clipboardData = new DataTransfer();
    clipboardData.setData("text/plain", text);
    box.dispatchEvent(new ClipboardEvent("paste", { clipboardData, bubbles: true, cancelable: true }));
    return written();
  },
};
