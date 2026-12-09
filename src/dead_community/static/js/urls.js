import { params, path, selectedTags, categories } from "./state.js?v=26";
import { escapeText } from "./html.js?v=26";

export function feedUrl(changes = {}, base = params) {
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
export function listLocation() {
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
export function postUrl(id, hash = "") {
  return "/posts/" + id + "?from=" + encodeURIComponent(listLocation()) + hash;
}
export function writeUrl() {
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
export const back =
  '<a class="back" href="' + escapeText(listLocation()) + '">← 목록으로</a>';
