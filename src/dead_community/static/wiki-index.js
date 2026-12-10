import { api } from "./js/api.js?v=32";
import { documentUrl, wikiTopics } from "./wiki-library.js?v=2";

const params = new URLSearchParams(location.search);
const scope = params.get("scope") === "cited" ? "cited" : "corpus";
const candidate = params.get("category") || "";
const category = Object.hasOwn(wikiTopics, candidate) ? candidate : "";
const query = (params.get("q") || "").trim().slice(0, 100);
const defaultSort = scope === "cited" ? "latest" : "relevance";
const sort = params.get("sort") === "title" ? "title" : defaultSort;
const page = Math.min(100000, Math.max(1, Number.parseInt(params.get("page"), 10) || 1));
const results = document.querySelector("#wiki-results");
const status = document.querySelector("#wiki-results-status");
const form = document.querySelector(".wiki-search");

function browseParams(values = {}) {
  const filters = { q: query, scope, category, sort, page: 1, ...values };
  const search = new URLSearchParams();
  if (filters.q) search.set("q", filters.q);
  if (filters.scope === "cited") {
    search.set("scope", "cited");
  }
  if (filters.category) search.set("category", filters.category);
  if (filters.sort === "title") search.set("sort", "title");
  if (filters.page > 1) search.set("page", String(filters.page));
  return search;
}

function browseLink(label, values, current = false) {
  const search = browseParams(values).toString();
  const link = document.createElement("a");
  link.href = "/wiki" + (search ? "?" + search : "");
  link.textContent = label;
  if (current) link.setAttribute("aria-current", "page");
  return link;
}

form.elements.q.value = query;
for (const [name, value] of browseParams()) {
  if (name === "q") continue;
  const field = document.createElement("input");
  field.type = "hidden";
  field.name = name;
  field.value = value;
  form.append(field);
}

const topics = document.querySelector("#wiki-topics");
if (scope === "cited") {
  document.querySelector("#wiki-catalog-description").textContent =
    "댓글에 실제로 인용된 발췌 자료를 찾아보세요.";
}
for (const [value, label] of [["", "모든 주제"], ...Object.entries(wikiTopics)]) {
  if (scope === "corpus" && value === "free") continue;
  const item = document.createElement("li");
  item.append(browseLink(label, { category: value }, value === category));
  topics.append(item);
}

const order = document.querySelector("#wiki-order");
order.append(browseLink(scope === "cited" ? "최근 인용순" : "관련도순", { sort: defaultSort }, sort === defaultSort),
             browseLink("제목순", { sort: "title" }, sort === "title"));

const template = document.querySelector("#wiki-result-template");
const localDate = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul", year: "numeric", month: "short", day: "numeric",
});

try {
  const search = browseParams({ page });
  search.set("scope", scope);
  const data = await api("/api/wiki?" + search);
  const maxPage = Math.max(1, Math.ceil(data.total / data.page_size));
  if (page > maxPage) {
    location.replace(browseLink("", { page: maxPage }).href);
  } else {
    status.textContent = data.total ? "자료 " + data.total.toLocaleString("ko-KR") + "개" :
      (query ? "검색 결과가 없어요." : "이 주제에 등록된 자료가 없어요.");
    for (const item of data.items) {
      const row = template.content.cloneNode(true);
      const title = row.querySelector(".wiki-result-title");
      title.href = documentUrl(item);
      title.textContent = item.title;
      row.querySelector(".wiki-result-preview").textContent = item.preview;
      row.querySelector(".wiki-result-topic").textContent = item.doc_id
        ? [...item.topics.map((key) => wikiTopics[key]), "수록 지문 " + item.passage_count + "개"].join(" · ")
        : wikiTopics[item.category] || "기타";
      const time = row.querySelector("time");
      if (item.created) {
        const date = new Date(item.created.replace(" ", "T") + "Z");
        if (!Number.isNaN(date.valueOf())) {
          time.dateTime = date.toISOString();
          time.textContent = localDate.format(date);
        }
      }
      results.append(row);
    }
    if (maxPage > 1) {
      const nav = document.querySelector("#wiki-page-nav");
      const label = document.createElement("span");
      label.textContent = page + " / " + maxPage;
      if (page > 1) nav.append(browseLink("이전", { page: page - 1 }));
      nav.append(label);
      if (page < maxPage) nav.append(browseLink("다음", { page: page + 1 }));
      nav.hidden = false;
    }
  }
} catch (error) {
  status.textContent = error.message;
}
