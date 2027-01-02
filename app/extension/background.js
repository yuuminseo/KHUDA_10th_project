// 웹페이지에서는 이 컴퓨터의 서버를 부를 수 없으므로 요청은 모두 여기서 보낸다.
const SERVER = "http://127.0.0.1:8765";
const PATHS = ["/split", "/run", "/choose", "/resume", "/template", "/check", "/check/sentence"];

async function send(path, body) {
  let response;
  try {
    response = await fetch(SERVER + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    return { offline: true };
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) return { error: data.error ?? "서버가 요청을 처리하지 못했습니다." };
  return { result: data };
}

chrome.runtime.onMessage.addListener((message, _sender, reply) => {
  if (!PATHS.includes(message.path)) return;
  send(message.path, message.body).then(reply);
  return true; // 답을 나중에 보낸다.
});

chrome.action.onClicked.addListener((tab) => {
  chrome.tabs.sendMessage(tab.id, { type: "toggle" }).catch(() => {}); // 지원하지 않는 페이지
});
