import { main, dialog, postId } from "./state.js?v=26";
import { listLocation } from "./urls.js?v=26";
import { api, notice } from "./api.js?v=26";
import { target, setTarget, refresh } from "./detail.js?v=26";
import { dirty } from "./write.js?v=26";
import { applyReaction } from "./feed.js?v=26";

let deleting;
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
