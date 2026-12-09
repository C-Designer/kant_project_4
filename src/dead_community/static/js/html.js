import { categories } from "./state.js?v=26";

export const escapeText = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
// 내용이 바뀐 요소만 다시 그리고, 그때도 열린 출처와 포커스를 되돌린다.
export function patch(el, html) {
  if (el._html === html) return;
  const active = document.activeElement;
  const focusKey = el.contains(active) ? active.dataset.k : null;
  const open = [...el.querySelectorAll("details[open]")].map(
    (d) => d.dataset.k,
  );
  el.innerHTML = html;
  el._html = html;
  for (const d of el.querySelectorAll("details"))
    if (open.includes(d.dataset.k)) d.open = true;
  if (focusKey)
    el.querySelector('[data-k="' + focusKey + '"]')?.focus({
      preventScroll: true,
    });
}
// key가 같은 요소는 그대로 두고 순서·추가·삭제만 맞춘다.
export function sync(box, items, emptyHtml) {
  if (!items.length) {
    if (!box._empty) box.innerHTML = emptyHtml;
    box._empty = true;
    return;
  }
  box._empty = false;
  const old = new Map();
  for (const el of [...box.children])
    if (el.dataset.key) old.set(el.dataset.key, el);
    else el.remove();
  let prev = null;
  for (const item of items) {
    let el = old.get(item.key);
    if (el) old.delete(item.key);
    else {
      el = document.createElement("article");
      el.dataset.key = item.key;
    }
    if (el.className !== item.cls) el.className = item.cls;
    el.style.setProperty("--depth", item.depth);
    patch(el, item.html);
    el.id = "comment-" + item.key.slice(1);
    const want = prev ? prev.nextSibling : box.firstChild;
    if (el !== want) box.insertBefore(el, want);
    prev = el;
  }
  for (const el of old.values()) el.remove();
}
const displayTime = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul",
  dateStyle: "medium",
  timeStyle: "short",
});
function timestamp(created) {
  const iso = created.replace(" ", "T") + "Z";
  return (
    '<time datetime="' +
    escapeText(iso) +
    '" title="한국 시간">' +
    displayTime.format(new Date(iso)) +
    "</time>"
  );
}
function avatar(name, ai = false) {
  return (
    '<span class="avatar ' +
    (ai ? "ai" : "") +
    '" aria-hidden="true">' +
    escapeText((name || "익").slice(0, 1)) +
    "</span>"
  );
}
export function author(row, to) {
  return (
    '<div class="meta">' +
    avatar(row.name, row.ai) +
    "<b>" +
    escapeText(row.name) +
    "</b>" +
    (row.ai ? '<span class="badge">AI</span>' : "") +
    (row.ai && row.persona === "claim_checker" && row.name === "철민_gang"
      ? '<span class="badge">근거가 맞지 않을 수 있는 AI</span>' : "") +
    (row.mine
      ? '<span class="badge">' + (row.title ? "내 글" : "내 댓글") + "</span>"
      : "") +
    (row.op ? '<span class="badge">글쓴이</span>' : "") +
    (to ? "<span>↳ " + escapeText(to) + "</span>" : "") +
    timestamp(row.created) +
    "</div>"
  );
}
export function hashtags(post) {
  return (
    '<span class="post-tags">' +
    (post.tags || [post.category || "free"])
      .filter((k) => categories[k])
      .map(
        (k) =>
          '<span class="category-label">#' +
          escapeText(categories[k].replace(/\s/g, "")) +
          "</span>",
      )
      .join("") +
    "</span>"
  );
}
export function empty(title, text, action = "") {
  return (
    '<div class="empty"><span class="empty-icon" aria-hidden="true">☷</span><h2>' +
    title +
    "</h2><p>" +
    text +
    "</p>" +
    action +
    "</div>"
  );
}
export function compactDate(created) {
  const date = new Date(created.replace(" ", "T") + "Z");
  const day = new Intl.DateTimeFormat("en-CA", { timeZone: "Asia/Seoul" });
  const today = day.format(date) === day.format(new Date());
  const label = new Intl.DateTimeFormat("ko-KR", {
    timeZone: "Asia/Seoul",
    ...(today
      ? { hour: "2-digit", minute: "2-digit", hour12: false }
      : { year: "2-digit", month: "2-digit", day: "2-digit" }),
  }).format(date);
  return (
    '<time datetime="' +
    date.toISOString() +
    '" title="' +
    escapeText(displayTime.format(date)) +
    '">' +
    escapeText(label) +
    "</time>"
  );
}
