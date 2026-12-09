import { main, postId, community } from "./state.js?v=26";
import { patch, sync, author, hashtags, escapeText } from "./html.js?v=26";
import { postUrl, back } from "./urls.js?v=26";
import { api, notice } from "./api.js?v=26";

export let detail;
export let target = null;
export let loading = null;
export function setTarget(id) {
  target = id;
  const el = document.querySelector("#reply-target");
  el.textContent = id
    ? "답글 대상 · " + (detail.comments.find((c) => c.id === id)?.name ?? "")
    : "새 댓글";
  document.querySelector("#reset-target").hidden = !id;
  const preview = document.querySelector("#reply-preview");
  preview.hidden = !id;
  preview.textContent = id
    ? (detail.comments.find((c) => c.id === id)?.body || "").slice(0, 180)
    : "";
  if (detail) renderDetail();
}
function jobStatus(id, mine) {
  const jobs = detail.jobs.filter((j) => j.target === id);
  const status = jobs
    .filter((j) => j.status !== "done")
    .map(
      (j) =>
        (j.status === "failed"
          ? "AI 답변을 가져오지 못했어요 · "
          : "AI 답변을 준비하고 있어요 · ") +
        j.count +
        "건",
    )
    .join(" · ");
  const retry =
    community.ai_configured && mine && jobs.some((j) => j.status === "failed")
      ? '<button data-k="retry-' +
        id +
        '" data-retry="' +
        id +
        '">실패한 답글 재시도</button>'
      : "";
  if (!community.ai_configured) return "";
  return (status ? "<small>" + status + "</small>" : "") + retry;
}
function evidence(c) {
  const generation = c.model
    ? "<small>" +
      escapeText(c.model) +
      " · " +
      (c.latency_ms / 1000).toFixed(1) +
      "초</small>"
    : "";
  const sources = (c.sources || [])
    .map(
      (s, i) =>
        "<details" +
        (s.cited ? ' class="cited"' : "") +
        ' data-k="src-' +
        c.id +
        "-" +
        i +
        '"><summary data-k="sum-' +
        c.id +
        "-" +
        i +
        '"><b>' +
        (s.cited ? "인용 지문" : "입력 지문") +
        "</b> · [" +
        escapeText(s.id) +
        "] " +
        escapeText(s.title) +
        "</summary><p>" +
        escapeText(s.text) +
        "</p></details>",
    )
    .join("");
  return generation || sources
    ? '<div class="evidence"><details data-k="evidence-' +
        c.id +
        '"><summary data-k="evidence-toggle-' +
        c.id +
        '">참고한 근거 ' +
        (c.sources || []).length +
        "개 · 자세히 보기</summary>" +
        sources +
        generation +
        "</details></div>"
    : "";
}
function renderDetail() {
  const p = detail.post;
  patch(
    document.querySelector("#article"),
    hashtags(p) +
      "<h1>" +
      escapeText(p.title) +
      "</h1>" +
      author(p) +
      '<div class="body">' +
      escapeText(p.body) +
      '</div><div class="post-actions">' +
      reactionButtons(p) +
      '<div class="tools"><button class="danger" data-k="del-' +
      p.id +
      '" data-del="' +
      p.id +
      '">게시글 삭제</button>' +
      '</div></div><div class="job-state" role="status">' +
      jobStatus(p.id, p.mine) +
      "</div>",
  );
  const byParent = new Map(),
    names = new Map();
  for (const c of detail.comments) {
    names.set(c.id, c.name);
    if (!byParent.has(c.parent)) byParent.set(c.parent, []);
    byParent.get(c.parent).push(c);
  }
  const queue = (byParent.get(null) || []).map((c) => [c, 0]).reverse(),
    items = [];
  while (queue.length) {
    const [c, d] = queue.pop();
    let inner = '<span class="muted">제거된 댓글입니다.</span>';
    if (!c.deleted)
      inner =
        // 들여쓰기가 멈추는 깊이부터는 누구에게 단 답글인지 적어 준다.
        author(c, d > 4 ? names.get(c.parent) : "") +
        '<div class="body">' +
        escapeText(c.body) +
        "</div>" +
        evidence(c) +
        '<div class="tools"><button data-k="reply-' +
        c.id +
        '" data-reply="' +
        c.id +
        '">답글</button>' +
        (c.ai
          ? ""
          : '<button class="danger" data-k="del-' +
            c.id +
            '" data-del="' +
            c.id +
            '">삭제</button>') +
        jobStatus(c.id, c.mine) +
        "</div>";
    items.push({
      key: "c" + c.id,
      depth: Math.min(d, 4),
      cls:
        "comment" +
        (d ? " nested" : "") +
        (c.deleted ? " deleted" : "") +
        (c.id === target ? " is-target" : ""),
      html: inner,
    });
    for (const child of [...(byParent.get(c.id) || [])].reverse())
      queue.push([child, d + 1]);
  }
  document.querySelector("#count").textContent =
    "댓글 " + detail.comments.filter((c) => !c.deleted).length;
  sync(
    document.querySelector("#comments"),
    items,
    '<p class="empty">첫 댓글을 남겨보세요.</p>',
  );
}
async function load() {
  try {
    detail = await api("/api/posts/" + postId);
    renderDetail();
  } catch (e) {
    if (e.status === 404) {
      main.innerHTML = back + '<p class="empty">게시글을 찾을 수 없습니다.</p>';
      detail = null;
    } else if (!detail) throw e;
    else notice(e.message);
  }
}
// 진행 중인 요청이 있으면 끝난 뒤 한 번 더 받아 최신 상태를 보장한다.
export function refresh() {
  const next = loading ? loading.then(load) : load();
  loading = next;
  return next.finally(() => {
    if (loading === next) loading = null;
  });
}
function reactionButtons(p) {
  return (
    '<div class="feed-actions"><button data-k="like-' +
    p.id +
    '" data-react="like" data-id="' +
    p.id +
    '" aria-pressed="' +
    !!p.liked +
    '" aria-label="공감 ' +
    p.likes +
    '개">♡ ' +
    p.likes +
    '</button><a href="' +
    escapeText(postUrl(p.id, "#comments")) +
    '">댓글 ' +
    p.comment_count +
    "</a></div>"
  );
}
