import { main, postId, community } from "./state.js?v=32";
import { patch, sync, author, hashtags, escapeText, linkedBody } from "./html.js?v=32";
import { postUrl, back } from "./urls.js?v=32";
import { api, notice } from "./api.js?v=32";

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
function replyRetry(id, mine) {
  if (!mine || !community.ai_configured) return "";
  if (!detail.jobs.some((j) => j.target === id && j.status === "failed")) return "";
  return (
    '<small>답글을 불러오지 못했어요.</small><button data-k="retry-' +
    id +
    '" data-retry="' +
    id +
    '">재시도</button>'
  );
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
      linkedBody(p, p.id) +
      '</div><div class="post-actions">' +
      reactionButtons(p) +
      '<div class="tools"><button class="danger" data-k="del-' +
      p.id +
      '" data-del="' +
      p.id +
      '">게시글 삭제</button>' +
      '</div></div><div class="job-state" role="status">' +
      replyRetry(p.id, p.mine) +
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
        linkedBody(c, p.id) +
        "</div>" +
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
        replyRetry(c.id, c.mine) +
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
