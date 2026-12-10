import { categories } from "./state.js?v=32";

export const escapeText = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );

const bodyLinks = /\[([^\]\n]+)\]\((ref:[sS]\d+|(?:https?:\/\/|\/wiki\/)(?:[^\s()<>"']|\([^()\s<>"']*\))+)\)|\[([sS]\d+)\]|https?:\/\/(?:[^\s()<>"']|\([^()\s<>"']*\))+|\/wiki\/(?:\d+\/\d+\/S\d+|cite\/\d+\/[a-z_]+\/S\d+|doc\/[0-9a-f]{64})(?:#passage-\d+)?(?![\w/])/g;
const wikiPath = /^\/wiki\/(?:\d+\/\d+\/S\d+|cite\/\d+\/[a-z_]+\/S\d+|doc\/[0-9a-f]{64})$/;
const loopbackHosts = new Set(["localhost", "127.0.0.1", "[::1]"]);

function sharedLink(address) {
  let url;
  try {
    url = new URL(address, location.origin);
  } catch {
    return null;
  }
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) return null;
  if (wikiPath.test(url.pathname) && (url.origin === location.origin || loopbackHosts.has(url.hostname))) {
    return { href: url.pathname + url.search + url.hash, label: "데드 위키 자료" };
  }
  if (!address.startsWith("http")) return null;
  return { href: url.href, label: url.hostname };
}

export function linkedBody(row, postId) {
  const body = row.body || "";
  let html = "";
  let cursor = 0;
  for (const match of body.matchAll(bodyLinks)) {
    const [text, label, destination, oldId] = match;
    const id = (destination?.startsWith("ref:") ? destination.slice(4) : oldId || "").toUpperCase();
    const directCitation = destination?.startsWith("/wiki/cite/");
    const citation = row.ai && (id || directCitation);
    const source = citation && row.sources?.find((item) =>
      item.cited && (id ? item.id === id : item.link === destination)
    );
    const address = destination || text.replace(/[.,!?;:\]…」』]+$/, "");
    const shared = !id && !row.ai && sharedLink(address);
    const end = match.index + text.length;
    const wrapped = (source || shared) && body[match.index - 1] === "(" && body[end] === ")";
    html += escapeText(body.slice(cursor, wrapped ? match.index - 1 : match.index));
    cursor = wrapped ? end + 1 : end;
    if (citation) {
      if (source) {
        const href = directCitation ? destination : "/wiki/" + postId + "/" + row.id + "/" + id;
        html += '<a class="source-link" href="' + escapeText(href) + '" title="' +
          escapeText(source.title) + '">' + escapeText(label || "근거") + "</a>";
      } else {
        html += escapeText(label || text);
      }
    } else if (shared) {
      html += '<a class="source-link" href="' + escapeText(shared.href) + '" rel="ugc nofollow">' +
        escapeText(label || shared.label) + "</a>" +
        (destination ? "" : escapeText(text.slice(address.length)));
    } else {
      html += escapeText(text);
    }
  }
  return html + escapeText(body.slice(cursor));
}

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
function avatar(name) {
  return (
    '<span class="avatar" aria-hidden="true">' +
    escapeText((name || "익").slice(0, 1)) +
    "</span>"
  );
}
export function author(row, to) {
  return (
    '<div class="meta">' +
    avatar(row.name) +
    "<b>" +
    escapeText(row.name) +
    "</b>" +
    (row.persona === "claim_checker" && row.sources?.some((source) => source.cited)
      ? '<span class="badge">인용 근거 확인 필요</span>' : "") +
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
