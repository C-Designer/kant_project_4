const main = document.querySelector("#main");
const dialog = document.querySelector("#del");
const path = location.pathname;
const postId = Number(path.split("/")[2]);
let detail,
  target = null,
  deleting,
  refreshing = false;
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
  document.querySelector("#notice").textContent = text;
}
function author(row) {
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
    "<time>" +
    escapeText(row.created) +
    " UTC</time></div>"
  );
}
function fields(isPost) {
  return (
    (isPost
      ? '<label>제목<input name="title" maxlength="120" required></label>'
      : "") +
    '<label>내용<textarea rows="' +
    (isPost ? 8 : 3) +
    '" maxlength="4000" name="body" required></textarea></label><div class="fields"><label>닉네임<input name="name" maxlength="40" required></label><label>삭제 비밀번호<input type="password" name="password" maxlength="128" autocomplete="new-password" required></label></div><p class="hint">' +
    hint +
    '</p><button class="primary">' +
    (isPost ? "게시글 등록" : "댓글 등록") +
    "</button>"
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
      ? '<button data-retry="' + id + '">실패한 답글 재시도</button>'
      : "";
  return "<small>" + status + "</small>" + retry;
}
function renderDetail() {
  const p = detail.post;
  document.querySelector("#article").innerHTML =
    "<h1>" +
    escapeText(p.title) +
    "</h1>" +
    author(p) +
    '<div class="body">' +
    escapeText(p.body) +
    '</div><div class="tools"><button data-del="' +
    p.id +
    '">게시글 삭제</button>' +
    jobStatus(p.id, p.mine) +
    "</div>";
  const byParent = new Map();
  for (const c of detail.comments) {
    if (!byParent.has(c.parent)) byParent.set(c.parent, []);
    byParent.get(c.parent).push(c);
  }
  const queue = (byParent.get(null) || []).map((c) => [c, 0]).reverse(),
    html = [];
  while (queue.length) {
    const [c, d] = queue.pop(),
      indent = Math.min(d, 4) * 16;
    let inner = '<span class="muted">제거된 댓글입니다.</span>';
    if (!c.deleted) {
      const generation = c.model
        ? "<small>" +
          escapeText(c.model) +
          " · " +
          (c.latency_ms / 1000).toFixed(1) +
          "초</small>"
        : "";
      const sources = c.sources
        .map(
          (s) =>
            "<details><summary>" +
            escapeText(s.cited ? "인용 지문" : "입력 지문") +
            " · [" +
            escapeText(s.id) +
            "] " +
            escapeText(s.title) +
            "</summary><p>" +
            escapeText(s.text) +
            "</p></details>",
        )
        .join("");
      inner =
        author(c) +
        '<div class="body">' +
        escapeText(c.body) +
        "</div>" +
        generation +
        sources +
        '<div class="tools"><button data-reply="' +
        c.id +
        '">답글</button>' +
        (c.ai ? "" : '<button data-del="' + c.id + '">삭제</button>') +
        jobStatus(c.id, c.mine) +
        "</div>";
    }
    html.push(
      '<article class="comment ' +
        (d ? "nested" : "") +
        '" style="--indent:' +
        indent +
        "px;margin-left:" +
        indent +
        'px">' +
        inner +
        "</article>",
    );
    for (const child of [...(byParent.get(c.id) || [])].reverse())
      queue.push([child, d + 1]);
  }
  document.querySelector("#count").textContent =
    "댓글 " + detail.comments.length;
  document.querySelector("#comments").innerHTML =
    html.join("") || '<p class="empty">첫 댓글을 남겨보세요.</p>';
}
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    detail = await api("/api/posts/" + postId);
    renderDetail();
  } catch (e) {
    if (e.status === 404) {
      main.innerHTML = back + "<p>게시글을 찾을 수 없습니다.</p>";
      detail = null;
    } else notice(e.message);
  } finally {
    refreshing = false;
  }
}
async function init() {
  if (path === "/") {
    const posts = await api("/api/posts");
    main.innerHTML =
      '<h1>데드 커뮤니티</h1><p class="muted">국회 · 입법 · 선거 · 정당</p><div class="section-head"><h2>전체 게시글</h2><span>' +
      posts.length +
      "개</span></div>" +
      (posts
        .map(
          (p) =>
            '<a class="row" href="/posts/' +
            p.id +
            '"><strong>' +
            escapeText(p.title) +
            "</strong>" +
            author(p) +
            "</a>",
        )
        .join("") ||
        '<p class="empty">아직 게시글이 없습니다. 첫 글을 작성해 보세요.</p>');
  } else if (path === "/write") {
    main.innerHTML =
      back + "<h1>게시글 작성</h1><form>" + fields(true) + "</form>";
    bindForm(true);
  } else {
    main.innerHTML =
      back +
      '<article id="article" class="post"></article><div class="section-head"><h2 id="count">댓글</h2></div><section id="comments"></section><section class="composer"><h2 id="reply-target">새 댓글</h2><button id="reset-target" hidden>답글 취소</button><form>' +
      fields(false) +
      "</form></section>";
    document.querySelector("#reset-target").onclick = () => setTarget(null);
    bindForm(false);
    await refresh();
    setInterval(() => {
      if (detail && !document.hidden) refresh();
    }, 4000);
  }
}
main.onclick = async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.reply) {
    setTarget(Number(b.dataset.reply));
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
  }
};
init().catch((e) => notice(e.message));
