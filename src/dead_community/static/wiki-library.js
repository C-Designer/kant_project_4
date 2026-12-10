export const wikiTopics = {
  assembly: "국회",
  law: "입법",
  election: "선거",
  party: "정당",
  free: "자유 이야기",
};

export function documentUrl(item) {
  if (item.doc_id) {
    return "/wiki/doc/" + encodeURIComponent(item.doc_id) +
      (item.passage ? "#passage-" + item.passage : "");
  }
  return "/wiki/" + [item.post, item.reply, item.source_id].map(encodeURIComponent).join("/");
}
