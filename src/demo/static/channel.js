// 書寫板（C 面）與結果頁（主螢幕）的同步協定：同一個瀏覽器內的 BroadcastChannel，不經過伺服器。
//
// board → display
//   {type: 'ink', strokes, width, height, version}   筆跡有變（每個 animation frame 最多一次）
//   {type: 'pending', version}                        開始辨識
//   {type: 'cancel'}                                  筆跡改變，取消進行中的辨識
//   {type: 'result', version, result}                 /api/recognize 的回應
//   {type: 'error', version, message}
//   {type: 'clear'}
// display → board
//   {type: 'hello'}                                   結果頁剛開：board 回一次完整狀態（ink + 最後結果）
// 雙向
//   {type: 'ping', role: 'board' | 'display'}         每 2 秒一次，用來顯示對方是否連線

export const CHANNEL_NAME = 'hw2latex-board';
export const PING_MS = 2000;

export function openChannel(role, onMessage) {
  const channel = new BroadcastChannel(CHANNEL_NAME);
  let lastPeerPing = 0;
  channel.onmessage = (event) => {
    const msg = event.data;
    if (msg && msg.type === 'ping') {
      if (msg.role !== role) lastPeerPing = performance.now();
      return;
    }
    onMessage(msg);
  };
  const ping = () => channel.postMessage({ type: 'ping', role });
  ping();
  setInterval(ping, PING_MS);
  return {
    post: (msg) => channel.postMessage(msg),
    peerConnected: () => performance.now() - lastPeerPing < PING_MS * 2.5,
  };
}

// KaTeX 渲染；失敗時（不合法的 LaTeX）顯示原始字串。
export function renderMath(el, latex, displayMode = true) {
  if (window.katex) {
    try {
      window.katex.render(latex, el, { displayMode, throwOnError: true, strict: 'ignore' });
      return true;
    } catch (_) {
      /* 落到下面顯示原始字串 */
    }
  }
  el.textContent = latex;
  el.classList.add('math-fallback');
  return false;
}
