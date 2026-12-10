import { api } from "./js/api.js?v=32";
import { documentUrl, wikiTopics } from "./wiki-library.js?v=2";

const state = document.querySelector("#wiki-state");
const contents = document.querySelector("#wiki-content");
const toc = document.querySelector("#wiki-toc");
const compact = matchMedia("(max-width: 760px)");
const tocLinks = [...toc.querySelectorAll("a")];
const shareStatus = document.querySelector("#wiki-share-status");
const shareUrl = document.querySelector("#wiki-share-url");

function selectSection() {
  const section = /^#passage-\d+$/.test(location.hash) ? "#excerpt" : location.hash || "#overview";
  for (const link of tocLinks) {
    if (link.hash === section) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}

function setTocLayout() {
  toc.open = !compact.matches;
}

function renderCorpus(source) {
  document.querySelector("#wiki-kind").textContent = "learned 수록 원문";
  document.querySelector("#wiki-text-label").textContent = "수록 원문";
  document.querySelector("#wiki-text-toc").textContent = "수록 원문";
  document.querySelector("#wiki-material").textContent = "검색 말뭉치 원문";
  document.querySelector("#wiki-passage-count").textContent = source.passages.length + "개";
  for (const id of ["wiki-excerpt", "wiki-thread-row"]) {
    document.getElementById(id).hidden = true;
  }
  const topic = document.querySelector("#wiki-category").parentElement;
  topic.replaceChildren();
  for (const [index, key] of source.topics.entries()) {
    if (index) topic.append(" · ");
    const link = document.createElement("a");
    link.href = "/wiki?category=" + encodeURIComponent(key);
    link.textContent = wikiTopics[key];
    topic.append(link);
  }
  if (!source.topics.length) document.querySelector("#wiki-category-row").hidden = true;
  for (const id of ["wiki-corpus-note", "wiki-passages", "wiki-passage-count-row", "wiki-dataset", "wiki-license"]) {
    document.getElementById(id).hidden = false;
  }
  const snippets = document.querySelector("#wiki-passages");
  const passageNav = document.querySelector("#wiki-passage-nav");
  const select = document.querySelector("#wiki-passage-select");
  source.passages.forEach((text, index) => {
    const id = "passage-" + (index + 1);
    const label = "지문 " + (index + 1);
    const section = document.createElement("section");
    section.id = id;
    const heading = document.createElement("h3");
    heading.textContent = label;
    const body = document.createElement("p");
    body.textContent = text;
    section.append(heading, body);
    snippets.append(section);
    select.add(new Option(label, id));
  });
  if (source.passages.length > 1) {
    passageNav.hidden = false;
    if (/^#passage-\d+$/.test(location.hash) && document.getElementById(location.hash.slice(1))) {
      select.value = location.hash.slice(1);
    }
    passageNav.addEventListener("submit", (event) => {
      event.preventDefault();
      location.hash = select.value;
    });
  }
}

function renderCitation(source) {
  document.querySelector("#wiki-excerpt").textContent = source.text;
  document.querySelector("#wiki-thread").textContent = source.thread_title;
  const topic = document.querySelector("#wiki-category");
  topic.textContent = wikiTopics[source.category] || "전체 자료";
  if (Object.hasOwn(wikiTopics, source.category)) topic.href = "/wiki?scope=cited&category=" + encodeURIComponent(source.category);
  if (source.doc_id) {
    const original = document.querySelector("#wiki-original-link");
    original.querySelector("a").href = documentUrl(source);
    original.hidden = false;
  }
  showRelated(source).catch(() => {});
}

async function showRelated(source) {
  const category = Object.hasOwn(wikiTopics, source.category) ? source.category : "";
  const search = new URLSearchParams({ page_size: "6" });
  if (category) search.set("category", category);
  const catalog = await api("/api/wiki?" + search);
  const different = (item) => item.title !== source.title;
  let items = catalog.items.filter(different);
  if (!items.length && category) {
    search.delete("category");
    items = (await api("/api/wiki?" + search)).items.filter(different);
    document.querySelector("#wiki-related-title").textContent = "다른 자료 둘러보기";
    document.querySelector("#wiki-related-toc a").textContent = "다른 자료";
  }
  if (!items.length) return;
  const links = document.querySelector("#wiki-related-links");
  for (const item of items.slice(0, 3)) {
    const row = document.createElement("li");
    const link = document.createElement("a");
    link.href = documentUrl(item);
    link.textContent = item.title;
    row.append(link);
    links.append(row);
  }
  document.querySelector("#wiki-related-toc").hidden = false;
  document.querySelector("#wiki-related").hidden = false;
}

document.querySelector("#wiki-copy").addEventListener("click", async () => {
  const title = document.querySelector("#wiki-title").textContent
    .replaceAll("[", "［").replaceAll("]", "］").replace(/\s+/g, " ").trim();
  const citation = "[" + title + "](" + location.pathname + ")";
  try {
    await navigator.clipboard.writeText(citation);
    shareUrl.hidden = true;
    shareStatus.textContent = "댓글에 붙여넣을 인용 링크를 복사했어요.";
  } catch {
    shareUrl.value = citation;
    shareUrl.hidden = false;
    shareUrl.focus();
    shareUrl.select();
    shareStatus.textContent = "선택된 인용 링크를 복사해 주세요.";
  }
});

for (const link of tocLinks) {
  link.addEventListener("click", () => {
    if (compact.matches) toc.open = false;
  });
}
compact.addEventListener("change", setTocLayout);
window.addEventListener("hashchange", selectSection);

try {
  const source = await api("/api" + location.pathname);
  document.title = source.title + " · 데드 위키";
  document.querySelector("#wiki-title").textContent = source.title;
  if (Array.isArray(source.passages)) renderCorpus(source);
  else renderCitation(source);
  setTocLayout();
  selectSection();
  state.hidden = true;
  contents.hidden = false;
  if (/^#passage-\d+$/.test(location.hash) || tocLinks.some((link) => link.hash === location.hash)) {
    document.getElementById(location.hash.slice(1))?.scrollIntoView();
  }
} catch (error) {
  state.textContent = error.message;
}
