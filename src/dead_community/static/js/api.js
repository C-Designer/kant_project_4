let noticeTimer;
export async function api(url, method = "GET", data) {
  let res;
  try {
    res = await fetch(url, {
      method,
      headers: data ? { "Content-Type": "application/json" } : {},
      body: data ? JSON.stringify(data) : undefined,
      signal: AbortSignal.timeout(15000),
    });
  } catch {
    throw new Error("연결이 원활하지 않아요. 잠시 후 다시 시도해 주세요.");
  }
  let result;
  try {
    result = await res.json();
  } catch {
    throw new Error("서버 응답을 읽지 못했어요. 잠시 후 다시 시도해 주세요.");
  }
  if (!res.ok) {
    const error = new Error(
      typeof result.detail === "string"
        ? result.detail
        : "요청을 처리하지 못했어요. 입력을 확인하고 다시 시도해 주세요.",
    );
    error.status = res.status;
    throw error;
  }
  return result;
}
export function notice(text, action) {
  const el = document.querySelector("#notice");
  clearTimeout(noticeTimer);
  el.replaceChildren(document.createTextNode(text));
  if (action) {
    const button = document.createElement("button");
    button.textContent = "되돌리기";
    button.onclick = async () => {
      button.disabled = true;
      try {
        await action();
        notice("되돌렸어요.");
      } catch (e) {
        notice(e.message);
      }
    };
    el.append(button);
  }
  noticeTimer = setTimeout(
    () => {
      if (!el.contains(document.activeElement)) el.replaceChildren();
    },
    action ? 12000 : 6000,
  );
}
