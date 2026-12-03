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
const params = new URLSearchParams(location.search);
const categories = {
  assembly: "국회",
  law: "입법",
  election: "선거",
  party: "정당",
  free: "자유 이야기",
};
const view = ["all", "popular"].includes(params.get("view"))
  ? params.get("view")
  : "all";
if ((params.get("q") || "").length > 100)
  params.set("q", params.get("q").slice(0, 100));
params.delete("tab");
if (params.has("view")) params.set("view", view);
const selectedTags = [
  ...new Set(
    [...params.getAll("tag"), params.get("category")].filter(
      (k) => categories[k],
    ),
  ),
];
params.delete("category");
params.delete("tag");
selectedTags.forEach((k) => params.append("tag", k));
const category = selectedTags[0] || "";
const requestedSort = params.get("sort");
const sort = ["latest", "comments", "popular", "active"].includes(requestedSort)
  ? requestedSort
  : view === "popular"
    ? "popular"
    : "latest";
const pageNumber = Math.min(
  100000,
  Math.max(1, Number.parseInt(params.get("page"), 10) || 1),
);
let overview = { total: 0, mine: 0, categories: {}, hot: [] };
let detailTimer;
function feedUrl(changes = {}, base = params) {
  const q = new URLSearchParams(base);
  for (const key of [...q.keys()])
    if (!["q", "view", "category", "tag", "sort", "page"].includes(key))
      q.delete(key);
  for (const [k, v] of Object.entries(changes)) {
    if (Array.isArray(v)) {
      q.delete(k);
      v.forEach((value) => q.append(k, value));
    } else if (v === null || v === "") q.delete(k);
    else q.set(k, v);
  }
  if (!("page" in changes)) q.delete("page");
  return "/" + (q.size ? "?" + q.toString() : "");
}
const nicknameKey = "dc-nickname-v1";
function rememberedName() {
  try {
    return localStorage.getItem(nicknameKey) || "";
  } catch {
    return "";
  }
}
function rememberName(name) {
  try {
    localStorage.setItem(nicknameKey, name);
  } catch {}
}

function randomNickname(previous = "") {
  const adjectives = [
    "느긋한",
    "호기심많은",
    "차분한",
    "씩씩한",
    "다정한",
    "산뜻한",
    "부지런한",
    "생각하는",
    "웃는",
    "반가운",
    "용감한",
    "포근한",
  ];
  const nouns = [
    "수달",
    "고래",
    "참새",
    "여우",
    "고양이",
    "펭귄",
    "다람쥐",
    "토끼",
    "문어",
    "판다",
    "부엉이",
    "강아지",
  ];
  const values = crypto.getRandomValues(new Uint32Array(3));
  const base =
    adjectives[values[0] % adjectives.length] + nouns[values[1] % nouns.length];
  let number = values[2] % 1000;
  if (base + String(number).padStart(3, "0") === previous)
    number = (number + 1) % 1000;
  return base + String(number).padStart(3, "0");
}

let community = { personas: [], ai_configured: false },
  allPosts = [],
  dirty = false;
const draftKey = "dc-post-draft-v1";
const draftStorage = {
  get() {
    try {
      const value = JSON.parse(localStorage.getItem(draftKey) || "null");
      if (!value || typeof value !== "object") return null;
      const draft = {};
      for (const key of ["title", "body", "name", "category"])
        draft[key] = typeof value[key] === "string" ? value[key] : "";
      draft.tags = Array.isArray(value.tags)
        ? value.tags.filter((k) => categories[k])
        : [categories[value.category] ? value.category : "free"];
      return draft.title.trim() || draft.body.trim() ? draft : null;
    } catch {
      return null;
    }
  },
  set(value) {
    try {
      localStorage.setItem(draftKey, JSON.stringify(value));
      return true;
    } catch {
      return false;
    }
  },
  clear() {
    try {
      localStorage.removeItem(draftKey);
    } catch {}
  },
};
const hint =
  "로그인 없이 작성할 수 있어요. 삭제 비밀번호로 글을 지울 수 있어요. 게시 후에는 수정할 수 없습니다.";
function listLocation() {
  try {
    const url = new URL(
      path === "/" ? location.href : params.get("from") || "/",
      location.origin,
    );
    if (url.origin !== location.origin || url.pathname !== "/") return "/";
    for (const key of [...url.searchParams.keys()])
      if (!["q", "view", "category", "tag", "sort", "page"].includes(key))
        url.searchParams.delete(key);
    return "/" + url.search;
  } catch {
    return "/";
  }
}
function postUrl(id, hash = "") {
  return "/posts/" + id + "?from=" + encodeURIComponent(listLocation()) + hash;
}
function writeUrl() {
  const q = new URLSearchParams({ from: listLocation() });
  const source = new URL(listLocation(), location.origin).searchParams;
  const topics = selectedTags.length
    ? selectedTags
    : [...source.getAll("tag"), source.get("category")].filter(
        (k) => categories[k],
      );
  [...new Set(topics)].forEach((k) => q.append("tag", k));
  return "/write?" + q;
}
const back =
  '<a class="back" href="' + escapeText(listLocation()) + '">← 목록으로</a>';
async function api(url, method = "GET", data) {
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
function notice(text, action) {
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
function showLoadError(error) {
  main.innerHTML = empty(
    "화면을 불러오지 못했어요",
    escapeText(error.message),
    '<button class="primary" id="retry-page">다시 시도</button>',
  );
  document.querySelector("#retry-page").onclick = () => boot();
}
async function boot() {
  main.setAttribute("aria-busy", "true");
  main.innerHTML =
    '<div class="empty" role="status">커뮤니티를 불러오는 중입니다…</div>';
  try {
    await init();
  } catch (e) {
    showLoadError(e);
  } finally {
    main.removeAttribute("aria-busy");
  }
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
function author(row, to) {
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
function fields(isPost) {
  return (
    (isPost
      ? '<fieldset class="topic-picker"><legend>해시태그 <span class="field-note">여러 개 선택 가능</span></legend><div class="topic-options">' +
        Object.entries(categories)
          .map(
            ([k, v]) =>
              '<label class="topic-option"><input type="checkbox" name="tags" value="' +
              k +
              '"><span>#' +
              v.replace(/\s/g, "") +
              "</span></label>",
          )
          .join("") +
        '</div></fieldset><label>제목<input name="title" maxlength="120" placeholder="제목을 입력해 주세요" required></label>'
      : "") +
    '<label>내용<textarea rows="' +
    (isPost ? 9 : 4) +
    '" maxlength="4000" name="body" placeholder="궁금한 점과 생각을 자유롭게 남겨 주세요." required></textarea></label><div class="form-head"><span>' +
    (isPost
      ? "질문에 배경을 더하면 대화를 이어가기 좋아요."
      : "서로 다른 생각을 존중해 주세요.") +
    '</span><span id="char-count">0 / 4,000</span></div><div class="fields"><div class="nickname-field"><label for="author-name">닉네임 <span class="field-required">필수</span></label><div class="nickname-control"><input id="author-name" name="name" maxlength="40" pattern=".*\\S.*" placeholder="닉네임을 입력해 주세요" autocomplete="nickname" required><button type="button" class="reroll-name" aria-label="랜덤 닉네임 생성" title="새 닉네임 뽑기"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8" cy="8" r="1" fill="currentColor"/><circle cx="16" cy="8" r="1" fill="currentColor"/><circle cx="12" cy="12" r="1" fill="currentColor"/><circle cx="8" cy="16" r="1" fill="currentColor"/><circle cx="16" cy="16" r="1" fill="currentColor"/></svg></button></div><span class="sr-only" id="nickname-status" role="status" aria-live="polite"></span></div><label>삭제 비밀번호 <span class="field-required">필수</span><input type="password" name="password" maxlength="128" pattern=".*\\S.*" placeholder="글을 삭제할 때 필요해요" autocomplete="new-password" required></label></div><p class="hint">' +
    hint +
    '</p><p class="form-error" role="alert"></p><div class="form-footer"><small id="draft-status">' +
    (isPost
      ? "제목·내용·닉네임은 이 기기에 임시저장됩니다."
      : "닉네임과 삭제 비밀번호를 입력해 주세요.") +
    '</small><div class="submit-actions">' +
    (isPost
      ? '<a class="secondary" href="' +
        escapeText(listLocation()) +
        '">취소</a>'
      : "") +
    '<button class="primary">' +
    (isPost ? "등록" : "댓글 등록") +
    "</button></div></div>"
  );
}
function bindForm(isPost) {
  const form = main.querySelector("form");
  const status = document.querySelector("#draft-status");
  const discard = document.querySelector("#discard-draft");
  const counter = () => {
    document.querySelector("#char-count").textContent =
      form.elements.body.value.length.toLocaleString() + " / 4,000";
  };
  form.elements.name.value = rememberedName() || randomNickname();
  let conflict = false;
  function saveDraft() {
    if (!isPost) {
      dirty = !!form.elements.body.value.trim();
      return;
    }
    if (conflict) return;
    const data = Object.fromEntries(new FormData(form));
    data.tags = new FormData(form).getAll("tags");
    delete data.password;
    const meaningful = !!(data.title.trim() || data.body.trim());
    if (!meaningful) {
      draftStorage.clear();
      dirty = false;
      status.textContent = "제목이나 내용을 쓰면 이 기기에 저장됩니다.";
    } else {
      const saved = draftStorage.set(data);
      dirty = !saved;
      status.textContent = saved
        ? "임시저장됨 · 취소해도 초안 유지 · 비밀번호는 저장하지 않아요"
        : "임시저장 불가 · 화면을 닫으면 내용이 사라질 수 있어요.";
    }
    discard.hidden = !meaningful;
  }
  function applyTags(tags) {
    form.querySelectorAll('[name="tags"]').forEach((input) => {
      input.checked = tags.includes(input.value);
    });
  }
  function applyDraft(data) {
    for (const key of ["title", "body", "name"])
      if (typeof data[key] === "string") form.elements[key].value = data[key];
    applyTags(data.tags || [data.category || "free"]);
    if (!form.elements.name.value.trim())
      form.elements.name.value = randomNickname();
    counter();
  }
  if (isPost) {
    const draft = draftStorage.get();
    const incoming = {
      title: params.get("title") || "",
      body: "",
      name: form.elements.name.value,
      tags: [...selectedTags],
    };
    const hasIncoming = params.has("title") || selectedTags.length > 0;
    conflict = !!(
      draft &&
      hasIncoming &&
      ((params.has("title") && draft.title !== incoming.title) ||
        selectedTags.some((k) => !draft.tags.includes(k)))
    );
    if (conflict) {
      applyDraft(draft);
      form.hidden = true;
      discard.hidden = true;
      const chooser = document.createElement("section");
      chooser.className = "guide-card draft-choice";
      chooser.innerHTML =
        "<h2>작성하던 글이 있어요</h2><p>“" +
        escapeText(draft.title || "제목 없는 글") +
        '”을 이어 쓰거나, 선택한 주제로 새 글을 시작할 수 있어요.</p><p class="hint">새로 시작하면 기존 임시저장 글은 대체됩니다.</p><div class="actions"><button id="resume-draft" class="primary">기존 초안 이어쓰기</button><button id="new-draft">새 글로 시작</button></div>';
      form.before(chooser);
      const choose = (data) => {
        conflict = false;
        applyDraft(data);
        form.hidden = false;
        chooser.remove();
        saveDraft();
        form.elements.title.focus();
      };
      chooser.querySelector("#resume-draft").onclick = () => choose(draft);
      chooser.querySelector("#new-draft").onclick = () => choose(incoming);
    } else if (draft) {
      applyDraft(draft);
      status.textContent =
        "임시저장 글을 복원했어요. 비밀번호는 다시 입력해 주세요.";
      discard.hidden = false;
    } else {
      applyDraft(incoming);
      saveDraft();
    }
    discard.onclick = () => {
      if (!confirm("작성 중인 임시저장 글을 비울까요?")) return;
      draftStorage.clear();
      form.reset();
      applyTags(selectedTags);
      form.elements.name.value = rememberedName() || randomNickname();
      dirty = false;
      counter();
      discard.hidden = true;
      status.textContent = "임시저장 글을 비웠어요.";
    };
  }
  counter();
  form.addEventListener("input", (e) => {
    counter();
    if (e.target.name === "name") rememberName(e.target.value);
    saveDraft();
  });
  form.querySelector(".reroll-name").onclick = () => {
    const input = form.elements.name;
    input.value = randomNickname(input.value);
    rememberName(input.value);
    document.querySelector("#nickname-status").textContent =
      "새 닉네임: " + input.value;
    saveDraft();
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    const btn = form.querySelector(".primary");
    btn.disabled = true;
    form.querySelector(".form-error").textContent = "";
    try {
      const data = Object.fromEntries(new FormData(form));
      if (isPost) data.tags = new FormData(form).getAll("tags");
      else data.parent = target;
      const r = await api(
        isPost ? "/api/posts" : "/api/posts/" + postId + "/comments",
        "POST",
        data,
      );
      rememberName(data.name);
      dirty = false;
      if (isPost) {
        draftStorage.clear();
        location.href = postUrl(r.id);
        return;
      }
      form.reset();
      form.elements.name.value = rememberedName() || randomNickname();
      counter();
      setTarget(null);
      await refresh();
      notice("댓글을 등록했습니다.");
    } catch (err) {
      form.querySelector(".form-error").textContent = err.message;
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
function hashtags(post) {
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
function refresh() {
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
function shell() {
  document.querySelector(".search input").value = params.get("q") || "";
  if (params.get("q"))
    document.querySelector(".search").classList.add("expanded");
  document.body.classList.toggle("is-feed", path === "/");
  document.body.classList.toggle("is-write", path === "/write");
  document
    .querySelectorAll('header a[href="/write"], .mobile-nav a[href="/write"]')
    .forEach((a) => {
      a.href = writeUrl();
    });
  for (const a of document.querySelectorAll(".mobile-nav a")) {
    const href = new URL(a.href).pathname;
    const current = href === "/" ? path === "/" : href === path;
    if (current) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  const search = document.querySelector(".search");
  search.querySelectorAll("input[type=hidden]").forEach((el) => el.remove());
  const scope = path === "/" ? view : "all";
  for (const [name, value] of Object.entries({
    view: scope,
    sort: path === "/" ? sort : "",
  }))
    if (value) {
      const el = document.createElement("input");
      el.type = "hidden";
      el.name = name;
      el.value = value;
      search.append(el);
    }
  if (path === "/")
    selectedTags.forEach((tag) => {
      const input = document.createElement("input");
      input.type = "hidden";
      input.name = "tag";
      input.value = tag;
      search.append(input);
    });
  const scopeName = {
    all: "전체 글",
    popular: "인기 글",
  }[scope];
  search.querySelector("input[name=q]").placeholder =
    (path === "/" && selectedTags.length
      ? selectedTags
          .map((k) => "#" + categories[k].replace(/\s/g, ""))
          .join(" ") + " · "
      : "") +
    scopeName +
    "에서 제목·본문 검색";
  document.querySelector("#search-scope").textContent = scopeName + " 검색";
}
function empty(title, text, action = "") {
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
function compactDate(created) {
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
function cards(posts) {
  return (
    '<div class="board-columns" aria-hidden="true"><span>제목</span><span>글쓴이</span><span>작성일</span><span>공감</span></div><ul class="board-list">' +
    posts
      .map(
        (p) =>
          '<li class="board-row" data-post="' +
          p.id +
          '"><div class="board-subject"><div class="board-titleline">' +
          '<a class="board-title" title="' +
          escapeText(p.title) +
          '" href="' +
          escapeText(postUrl(p.id)) +
          '">' +
          escapeText(p.title) +
          "</a>" +
          '<a class="board-comments" href="' +
          escapeText(postUrl(p.id, "#comments")) +
          '" aria-label="댓글 ' +
          p.comment_count +
          '개">[' +
          p.comment_count +
          "]</a></div>" +
          '<div class="board-tags">' +
          hashtags(p) +
          (p.ai_count ? '<span class="badge">AI 참여</span>' : "") +
          "</div></div>" +
          '<span class="board-author" title="' +
          escapeText(p.name) +
          '">' +
          escapeText(p.name) +
          (p.mine ? '<span class="badge">내 글</span>' : "") +
          "</span>" +
          '<span class="board-date">' +
          compactDate(p.created) +
          '</span><span class="board-likes"><span class="mobile-label">공감 </span>' +
          p.likes +
          "</span></li>",
      )
      .join("") +
    "</ul>"
  );
}
function feedTabs() {
  return (
    '<nav class="feed-tabs" aria-label="글 목록 종류">' +
    [
      ["all", "전체 글"],
      ["popular", "인기 글"],
    ]
      .map(
        ([key, label]) =>
          '<a href="' +
          escapeText(
            feedUrl({
              view: key,
              sort: key === "popular" ? "popular" : "latest",
            }),
          ) +
          '"' +
          (view === key ? ' aria-current="page"' : "") +
          ">" +
          label +
          "</a>",
      )
      .join("") +
    "</nav>"
  );
}
function pagination(pages) {
  if (pages <= 1) return "";
  const start = Math.max(1, Math.min(pageNumber - 2, pages - 4));
  const link = (n, label) =>
    '<a href="' +
    escapeText(feedUrl({ page: n })) +
    '"' +
    (n === pageNumber ? ' aria-current="page"' : "") +
    ' aria-label="' +
    (label === "이전" || label === "다음" ? label + " " : "") +
    n +
    '페이지">' +
    label +
    "</a>";
  let html =
    '<nav class="pagination board-pagination" aria-label="목록 페이지">';
  if (pageNumber > 1) html += link(pageNumber - 1, "이전");
  if (start > 1) html += link(1, "1") + (start > 2 ? "<span>…</span>" : "");
  for (let n = start; n <= Math.min(pages, start + 4); n++) html += link(n, n);
  if (start + 4 < pages)
    html += (start + 5 < pages ? "<span>…</span>" : "") + link(pages, pages);
  if (pageNumber < pages) html += link(pageNumber + 1, "다음");
  return html + "</nav>";
}
function topicTabs() {
  return (
    '<fieldset class="hashtag-filter"><legend class="sr-only">해시태그 필터 · 여러 개 선택</legend><div class="filter-tag-options">' +
    Object.entries(categories)
      .map(
        ([key, label]) =>
          '<label class="filter-tag"><input type="checkbox" name="filter-tag" value="' +
          key +
          '"' +
          (selectedTags.includes(key) ? " checked" : "") +
          '><span><b aria-hidden="true">#</b>' +
          escapeText(label.replace(/\s/g, "")) +
          "</span></label>",
      )
      .join("") +
    "</div></fieldset>"
  );
}
function filterChips() {
  const entries = [["q", params.get("q"), "검색어"]].filter(([, v]) => v);
  return entries.length
    ? '<nav class="filter-chips" aria-label="적용된 필터">' +
        entries
          .map(
            ([k, v, label]) =>
              '<a href="' +
              escapeText(feedUrl({ [k]: null })) +
              '" aria-label="' +
              label +
              " " +
              escapeText(v) +
              ' 해제">' +
              label +
              " · " +
              escapeText(v) +
              ' <span aria-hidden="true">×</span></a>',
          )
          .join("") +
        "</nav>"
    : "";
}
async function feed() {
  const query = (params.get("q") || "").trim();
  const title = {
    all: selectedTags.length
      ? selectedTags.map((k) => categories[k]).join(" · ")
      : "전체 글",
    popular: "인기 글",
  }[view];
  const navigation = document.querySelector("#board-navigation");
  navigation.hidden = false;
  navigation.innerHTML = feedTabs() + topicTabs();
  navigation.querySelectorAll('[name="filter-tag"]').forEach((input) => {
    input.onchange = () => {
      const tags = [
        ...navigation.querySelectorAll('[name="filter-tag"]:checked'),
      ].map((el) => el.value);
      location.href = feedUrl({ tag: tags, category: null });
    };
  });
  let html =
    '<h1 class="sr-only">' +
    escapeText(title) +
    (query ? " 검색" : "") +
    "</h1>" +
    (view === "popular"
      ? '<p class="popular-rule">공감 2개 또는 이용자 댓글 2개 이상 · AI 댓글 제외</p>'
      : "") +
    filterChips();
  const q = new URLSearchParams({
    view,
    sort,
    page: String(pageNumber),
    page_size: "20",
  });
  selectedTags.forEach((tag) => q.append("tag", tag));
  if (query) q.set("q", query);
  const result = await api("/api/feed?" + q);
  allPosts = result.items;
  if (!allPosts.length && result.total && pageNumber > 1) {
    location.replace(
      feedUrl({ page: Math.ceil(result.total / result.page_size) }),
    );
    return;
  }
  html +=
    '<div class="toolbar"><span>' +
    result.total +
    '개의 게시글</span><label class="sort-label">정렬 <select id="sort"><option value="latest">최근 작성순</option><option value="active">최근 활동순</option><option value="comments">댓글 많은 순</option><option value="popular">인기순 · 이용자 반응</option></select></label></div>';
  if (allPosts.length) html += cards(allPosts);
  else if (query || category)
    html += empty(
      "조건에 맞는 이야기가 없어요",
      "검색어와 주제 필터를 하나씩 바꿔 보세요.",
      (category
        ? '<a class="secondary" href="' +
          escapeText(feedUrl({ tag: [], category: null })) +
          '">주제 필터 해제</a> '
        : "") +
        (query
          ? '<a class="secondary" href="' +
            escapeText(feedUrl({ q: null })) +
            '">검색어 지우기</a> '
          : "") +
        '<a class="primary" href="' +
        escapeText(writeUrl()) +
        '">이 주제로 글쓰기</a>',
    );
  else if (view === "popular")
    html += empty(
      "인기 이야기를 기다리고 있어요",
      "이용자의 공감과 댓글이 모이면 이곳에 소개됩니다.",
      '<a class="primary" href="' +
        (overview.total ? "/" : "/write") +
        '">' +
        (overview.total ? "전체 이야기 둘러보기" : "첫 이야기 시작하기") +
        "</a>",
    );
  else
    html +=
      '<section class="empty"><h2>아직 게시글이 없습니다</h2><a class="primary" href="/write">첫 글 쓰기</a></section>';
  const pages = Math.ceil(result.total / result.page_size);
  html +=
    '<div class="list-bottom"><a class="secondary" href="' +
    escapeText(feedUrl({ page: 1 })) +
    '">목록</a><a class="primary" href="' +
    escapeText(writeUrl()) +
    '">글쓰기</a></div>' +
    pagination(pages);
  main.innerHTML = html;
  main.querySelectorAll('a[href^="/write"]').forEach((a) => {
    const url = new URL(a.href);
    const write = new URL(writeUrl(), location.origin);
    if (url.searchParams.has("tag")) {
      write.searchParams.delete("tag");
      url.searchParams
        .getAll("tag")
        .forEach((tag) => write.searchParams.append("tag", tag));
    }
    url.searchParams.forEach((value, key) => {
      if (key !== "from" && key !== "tag") write.searchParams.set(key, value);
    });
    a.href = write.pathname + write.search;
  });
  const select = document.querySelector("#sort");
  if (select) {
    select.value = sort;
    select.onchange = (e) =>
      (location.href = feedUrl({ sort: e.target.value }));
  }
}
async function init() {
  if (path === "/notifications") {
    location.replace("/");
    return;
  }
  // Establish the browser cookie before parallel requests that depend on identity.
  community = await api("/api/community");
  overview = await api("/api/overview");
  shell();
  if (path === "/") await feed();
  else if (path === "/members")
    main.innerHTML =
      '<div class="page-heading"><div><h1>AI 답글 안내</h1><p>질문을 이해하고 근거를 살피는 여러 답변 방식</p></div></div>' +
      '<p class="ai-intro">AI 답글은 핵심 답변, 근거 확인, 쉬운 설명, 쟁점 정리 등을 돕습니다. 실제 이용자가 아니며, 답변의 사실 정보는 첨부된 근거와 함께 확인해 주세요.</p>' +
      '<div class="response-methods">' +
      community.personas
        .map(
          (p) =>
            '<section class="response-method"><h2>' +
            escapeText(p.nickname) +
            "</h2><p>" +
            escapeText(p.description) +
            "</p></section>",
        )
        .join("") +
      "</div>";
  else if (path === "/guide")
    main.innerHTML =
      '<div class="page-heading"><div><h1>이용 안내</h1><p>편하게 이야기하고, 서로의 관점을 존중해 주세요.</p></div></div>' +
      [
        [
          "어떤 이야기를 나누나요?",
          "국회·입법·선거·정당을 주제로 질문과 의견을 나누는 익명 커뮤니티입니다. 자유 이야기도 환영합니다.",
        ],
        [
          "로그인 없이 이용할 수 있나요?",
          "회원가입 없이 닉네임과 삭제 비밀번호로 글과 댓글을 작성합니다. 작성 중인 글은 이 기기에 자동 저장되며 글쓰기 화면에서 이어 쓸 수 있습니다. 비밀번호는 임시저장하지 않습니다.",
        ],
        [
          "글을 수정하거나 삭제하고 싶어요.",
          "게시 후 수정은 지원하지 않습니다. 작성할 때 정한 비밀번호로 삭제할 수 있습니다. 게시글을 삭제하면 댓글도 함께 삭제되며, 댓글을 삭제하면 하위 답글은 남습니다.",
        ],
        [
          "AI 답글은 어떻게 달리나요?",
          "AI가 질문에 맞춰 핵심 답변, 근거 확인, 쉬운 설명 등을 제공합니다. AI 표시는 실제 이용자와 구분하기 위한 표시이며, 참고한 근거를 펼쳐 확인할 수 있습니다. AI 답글이 중지되어도 게시판은 이용할 수 있습니다.",
        ],
        [
          "함께 지켜 주세요.",
          "개인정보를 올리거나 다른 사람을 모욕하지 마세요. 사실과 의견을 구분하고, 사실을 주장할 때는 근거를 함께 알려 주세요.",
        ],
      ]
        .map(
          ([t, b]) =>
            '<section class="guide-card"><h2>' +
            t +
            "</h2><p>" +
            b +
            "</p></section>",
        )
        .join("");
  else if (path === "/write") {
    main.innerHTML =
      back +
      '<div class="page-heading"><div><h1>글쓰기</h1></div><button id="discard-draft">초안 비우기</button></div>' +
      (!community.ai_configured
        ? '<div class="info-banner">지금은 AI 답글이 중지되어 있어요. 글과 댓글은 정상적으로 등록됩니다.</div>'
        : "") +
      '<form class="form-card">' +
      fields(true) +
      "</form>";
    bindForm(true);
  } else {
    main.innerHTML =
      back +
      '<article id="article" class="post"></article><div class="section-head"><h2 id="count">댓글</h2><small>서로 다른 생각을 존중해 주세요</small></div><section id="comments" aria-label="댓글 목록"></section><section class="composer" aria-labelledby="reply-target"><div class="composer-head"><h2 id="reply-target">새 댓글</h2><button type="button" id="reset-target" hidden>답글 취소</button></div><div id="reply-preview" class="reply-preview" hidden></div><form>' +
      fields(false) +
      '</form></section><div class="list-bottom"><a class="secondary" href="' +
      escapeText(listLocation()) +
      '">목록으로</a><a class="primary" href="' +
      escapeText(writeUrl()) +
      '">글쓰기</a></div>';
    document.querySelector("#reset-target").onclick = () => {
      setTarget(null);
      main.querySelector("textarea").focus();
    };
    bindForm(false);
    await refresh();
    if (location.hash)
      document.getElementById(location.hash.slice(1))?.scrollIntoView();
    if (!detailTimer)
      detailTimer = setInterval(() => {
        if (detail && !document.hidden && !loading) refresh();
      }, 4000);
  }
}
window.addEventListener("beforeunload", (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = "";
  }
});
document.querySelector("#mobile-search").onclick = () => {
  document.querySelector(".search").classList.add("expanded");
  document.querySelector(".search input").focus();
};
async function applyReaction(id, kind, active) {
  const updated = await api("/api/posts/" + id + "/reactions/" + kind, "PUT", {
    active,
  });
  allPosts = allPosts.map((p) => (p.id === updated.id ? updated : p));
  if (detail) detail.post = updated;
  document
    .querySelectorAll('[data-id="' + id + '"][data-react="like"]')
    .forEach((button) => {
      button.setAttribute("aria-pressed", !!updated.liked);
      button.textContent = "♡ " + updated.likes;
      button.setAttribute("aria-label", "공감 " + updated.likes + "개");
    });
  return updated;
}
main.onclick = async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.react) {
    b.disabled = true;
    const active = b.getAttribute("aria-pressed") !== "true";
    try {
      await applyReaction(Number(b.dataset.id), b.dataset.react, active);
    } catch (err) {
      notice(err.message);
    } finally {
      b.disabled = false;
      if (b.isConnected) b.focus({ preventScroll: true });
    }
    return;
  }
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
    if (deleting === postId) location.href = listLocation();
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
boot();
