import { params, path, view, sort, selectedTags, categories } from "./state.js?v=26";
import { writeUrl } from "./urls.js?v=26";

export function shell() {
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
