import { main } from "./js/state.js?v=32";
import { escapeText, empty } from "./js/html.js?v=32";
import { init } from "./js/router.js?v=32";
import "./js/events.js?v=32";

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
boot();
