const main = document.querySelector("#main");
const dialog = document.querySelector("#del");
const path = location.pathname;
const postId = Number(path.split("/")[2]);
let detail,
  target = null,
  deleting,
  loading = null,
  noticeTimer;
const escapeText = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const hint =
  "쿠키로 이 브라우저에서 쓴 글과 댓글을 알아봐요. 쿠키를 지우거나 다른 브라우저를 써도, 작성할 때 정한 비밀번호로 삭제할 수 있어요.";
const back = '<a class="back" href="/">← 게시판</a>';
async function api(url, method = "GET", data) {
  const res = await fetch(url, {
    method,
    headers: data ? { "Content-Type": "application/json" } : {},
    body: data ? JSON.stringify(data) : undefined,
  });
  const result = await res.json();
  if (!res.ok) {
    const error = new Error(result.detail || "요청을 처리할 수 없습니다.");
    error.status = res.status;
    throw error;
  }
  return result;
}
function notice(text) {
  const el = document.querySelector("#notice");
  el.textContent = text;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => (el.textContent = ""), 4000);
}
// 내용이 바뀐 요소만 다시 그리고, 그때도 열린 출처와 포커스를 되돌린다.
function patch(el, html) {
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
function sync(box, items, emptyHtml) {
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
    const want = prev ? prev.nextSibling : box.firstChild;
    if (el !== want) box.insertBefore(el, want);
    prev = el;
  }
  for (const el of old.values()) el.remove();
}
const displayTime = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul", dateStyle: "medium", timeStyle: "short",
});
function timestamp(created) {
  const iso = created.replace(" ", "T") + "Z";
  return '<time datetime="' + escapeText(iso) + '" title="한국 시간">' +
    displayTime.format(new Date(iso)) + "</time>";
}
function author(row, to) {
  const badges = [
    row.ai && "AI",
    row.mine && (row.title ? "내 글" : "내 댓글"),
    row.op && "글쓴이",
  ].filter(Boolean);
  return (
    '<div class="meta"><b>' +
    escapeText(row.name) +
    (row.prefix ? "(" + escapeText(row.prefix) + ")" : "") +
    "</b>" +
    badges.map((b) => '<span class="badge">' + b + "</span>").join("") +
    (to ? "<span>↳ " + escapeText(to) + "</span>" : "") +
    timestamp(row.created) + "</div>"
  );
}
function fields(isPost) {
  return (
    (isPost
      ? '<label>제목<input name="title" maxlength="120" required></label>'
      : "") +
    '<label>내용<textarea rows="' +
    (isPost ? 10 : 4) +
    '" maxlength="4000" name="body" required></textarea></label><div class="fields"><label>닉네임<input name="name" maxlength="40" required></label><label>삭제 비밀번호<input type="password" name="password" maxlength="128" autocomplete="new-password" required></label></div><p class="hint">' +
    hint +
    '</p><div class="actions"><button class="primary">' +
    (isPost ? "게시글 등록" : "댓글 등록") +
    "</button></div>"
  );
}
function bindForm(isPost) {
  const form = main.querySelector("form");
  form.onsubmit = async (e) => {
    e.preventDefault();
    const btn = form.querySelector(".primary");
    btn.disabled = true;
    try {
      const data = Object.fromEntries(new FormData(form));
      if (!isPost) data.parent = target;
      const r = await api(
        isPost ? "/api/posts" : "/api/posts/" + postId + "/comments",
        "POST",
        data,
      );
      if (isPost) {
        location.href = "/posts/" + r.id;
        return;
      }
      form.reset();
      setTarget(null);
      await refresh();
      notice("댓글을 등록했습니다.");
    } catch (err) {
      notice(err.message);
    } finally {
      btn.disabled = false;
    }
  };
}
function setTarget(id) {
  target = id;
  const el = document.querySelector("#reply-target");
  el.textContent = id
    ? "답글 대상 · " + (detail.comments.find((c) => c.id === id)?.name ?? "")
    : "새 댓글";
  document.querySelector("#reset-target").hidden = !id;
  if (detail) renderDetail();
}
function jobStatus(id, mine) {
  const jobs = detail.jobs.filter((j) => j.target === id);
  const status = jobs
    .filter((j) => j.status !== "done")
    .map(
      (j) =>
        (j.status === "failed" ? "생성 실패 " : "생성 대기 ") + j.count + "건",
    )
    .join(" · ");
  const retry =
    mine && jobs.some((j) => j.status === "failed")
      ? '<button data-k="retry-' +
        id +
        '" data-retry="' +
        id +
        '">실패한 답글 재시도</button>'
      : "";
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
    ? '<div class="evidence">' + generation + sources + "</div>"
    : "";
}
function renderDetail() {
  const p = detail.post;
  patch(
    document.querySelector("#article"),
    "<h1>" +
      escapeText(p.title) +
      "</h1>" +
      author(p) +
      '<div class="body">' +
      escapeText(p.body) +
      '</div><div class="tools"><button class="danger" data-k="del-' +
      p.id +
      '" data-del="' +
      p.id +
      '">게시글 삭제</button>' +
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
    "댓글 " + detail.comments.length;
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
      main.innerHTML =
        back + '<p class="empty">게시글을 찾을 수 없습니다.</p>';
      detail = null;
    } else notice(e.message);
  }
}
// 진행 중인 요청이 있으면 끝난 뒤 한 번 더 받아 최신 상태를 보장한다.
function refresh() {
  const next = loading ? loading.then(load) : load();
  loading = next;
  return next.finally(() => {
    if (loading === next) loading = null;
  });
}
async function init() {
  for (const a of document.querySelectorAll("nav a"))
    if (a.getAttribute("href") === path) a.setAttribute("aria-current", "page");
  if (path === "/") {
    const posts = await api("/api/posts");
    main.innerHTML =
      '<h1>데드 커뮤니티</h1><p class="muted">국회 · 입법 · 선거 · 정당</p><div class="section-head"><h2>전체 게시글</h2><span>' +
      posts.length +
      "개</span></div>" +
      (posts.length
        ? '<ul class="list">' +
          posts
            .map(
              (p) =>
                '<li><a class="row" href="/posts/' +
                p.id +
                '"><strong>' +
                escapeText(p.title) +
                "</strong>" +
                author(p) +
                "</a></li>",
            )
            .join("") +
          "</ul>"
        : '<div class="empty"><p>아직 게시글이 없습니다. 첫 글을 작성해 보세요.</p><a class="primary" href="/write">글쓰기</a></div>');
  } else if (path === "/write") {
    main.innerHTML =
      back + "<h1>게시글 작성</h1><form>" + fields(true) + "</form>";
    bindForm(true);
  } else {
    main.innerHTML =
      back +
      '<article id="article" class="post"></article><div class="section-head"><h2 id="count">댓글</h2></div><section id="comments"></section><section class="composer" aria-labelledby="reply-target"><div class="composer-head"><h2 id="reply-target">새 댓글</h2><button type="button" id="reset-target" hidden>답글 취소</button></div><form>' +
      fields(false) +
      "</form></section>";
    document.querySelector("#reset-target").onclick = () => {
      setTarget(null);
      main.querySelector("textarea").focus();
    };
    bindForm(false);
    await refresh();
    setInterval(() => {
      if (detail && !document.hidden && !loading) refresh();
    }, 4000);
  }
}
main.onclick = async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.reply) {
    setTarget(Number(b.dataset.reply));
    main.querySelector(".composer").scrollIntoView({ block: "nearest" });
    main.querySelector("textarea").focus();
  }
  if (b.dataset.del) {
    deleting = Number(b.dataset.del);
    document.querySelector("#delete-form").reset();
    document.querySelector("#delete-error").textContent = "";
    document.querySelector("#scope").textContent =
      deleting === postId
        ? "게시글과 모든 댓글을 삭제합니다."
        : "이 댓글을 삭제합니다. 아래 답글은 유지됩니다.";
    dialog.showModal();
  }
  if (b.dataset.retry) {
    try {
      await api("/api/entries/" + b.dataset.retry + "/retry", "POST", {});
      await refresh();
    } catch (err) {
      notice(err.message);
    }
  }
};
document.querySelector("#cancel").onclick = () => dialog.close();
document.querySelector("#delete-form").onsubmit = async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector(".danger");
  btn.disabled = true;
  try {
    await api(
      "/api/entries/" + deleting,
      "DELETE",
      Object.fromEntries(new FormData(e.target)),
    );
    dialog.close();
    if (deleting === postId) location.href = "/";
    else {
      if (deleting === target) setTarget(null);
      await refresh();
    }
  } catch (err) {
    document.querySelector("#delete-error").textContent = err.message;
    e.target.elements.password.select();
  } finally {
    btn.disabled = false;
  }
};
init().catch((e) => {
  if (main.innerHTML) notice(e.message);
  else main.innerHTML = '<p class="empty">' + escapeText(e.message) + "</p>";
});
