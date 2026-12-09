export const main = document.querySelector("#main");
export const dialog = document.querySelector("#del");
export const path = location.pathname;
export const postId = Number(path.split("/")[2]);
export const params = new URLSearchParams(location.search);
export const categories = {
  assembly: "국회",
  law: "입법",
  election: "선거",
  party: "정당",
  free: "자유 이야기",
};
export const view = ["all", "popular"].includes(params.get("view"))
  ? params.get("view")
  : "all";
if ((params.get("q") || "").length > 100)
  params.set("q", params.get("q").slice(0, 100));
params.delete("tab");
if (params.has("view")) params.set("view", view);
export const selectedTags = [
  ...new Set(
    [...params.getAll("tag"), params.get("category")].filter(
      (k) => categories[k],
    ),
  ),
];
params.delete("category");
params.delete("tag");
selectedTags.forEach((k) => params.append("tag", k));
export const category = selectedTags[0] || "";
const requestedSort = params.get("sort");
export const sort = ["latest", "comments", "popular", "active"].includes(requestedSort)
  ? requestedSort
  : view === "popular"
    ? "popular"
    : "latest";
export const pageNumber = Math.min(
  100000,
  Math.max(1, Number.parseInt(params.get("page"), 10) || 1),
);

// 여러 모듈이 읽는 공유 상태. 다른 모듈에서는 가져온 변수에 직접 대입할 수 없어서 setter로 바꾼다.
export let community = { personas: [], ai_configured: false };
export let overview = { total: 0, mine: 0, categories: {}, hot: [] };
export function setCommunity(value) {
  community = value;
}
export function setOverview(value) {
  overview = value;
}
