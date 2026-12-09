import { main, params, view, sort, selectedTags, category, pageNumber, categories, overview } from "./state.js?v=26";
import { escapeText, empty, hashtags, compactDate } from "./html.js?v=26";
import { feedUrl, postUrl, writeUrl } from "./urls.js?v=26";
import { api } from "./api.js?v=26";
import { detail } from "./detail.js?v=26";

let allPosts = [];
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
export async function feed() {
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
// 공감은 목록 카드와 열린 상세를 함께 고치므로 allPosts를 가진 이 모듈에 둔다.
export async function applyReaction(id, kind, active) {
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
