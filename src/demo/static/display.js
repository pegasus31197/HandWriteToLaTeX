// 主螢幕結果頁：即時鏡像書寫板的筆跡；收到結果時以「由左往右掃開」的動畫揭曉。
import { openChannel, renderMath } from './channel.js';

const INK = '#f3efe6';
const STROKE_WIDTH = 3.5;

const stage = document.getElementById('stage');
const formula = document.getElementById('formula');
const errorEl = document.getElementById('error');
const details = document.getElementById('details');
const latexEl = document.getElementById('latex');
const sympyEl = document.getElementById('sympy');
const sympyTitle = document.getElementById('sympy-title');
const imageEl = document.getElementById('model-image');
const timingEl = document.getElementById('timing');
const mirrorEl = document.getElementById('mirror');
const mirrorCanvas = document.getElementById('mirror-canvas');
const mirrorCtx = mirrorCanvas.getContext('2d');
const mirrorEmpty = document.getElementById('mirror-empty');
const boardChip = document.getElementById('board-state');
const modelChip = document.getElementById('model-name');
const demoFlag = document.getElementById('demo-flag');

let ink = { strokes: [], width: 1, height: 1, version: 0 };
let shown = null; // {version, result}
let view = null; // 鏡像目前的取景框（書寫板座標）
let target = null; // 取景框的目標：只會擴大，清除時重設，書寫中才不會一直縮放晃動
let framePending = false;

const channel = openChannel('display', (msg) => {
  switch (msg.type) {
    case 'ink':
      ink = msg;
      updateTarget();
      scheduleMirror();
      updateStale();
      break;
    case 'pending':
      setState('pending');
      break;
    case 'cancel':
      setState(shown ? 'shown' : 'idle');
      break;
    case 'result':
      showResult(msg.version, msg.result, msg.replay !== false);
      break;
    case 'error':
      errorEl.textContent = msg.message;
      setState('error');
      break;
    case 'clear':
      shown = null;
      resetDetails();
      setState('idle');
      break;
  }
});
channel.post({ type: 'hello' });

// ---------------------------------------------------------------- 揭曉區

function setState(name) {
  stage.classList.remove('is-idle', 'is-pending', 'is-shown', 'is-error');
  stage.classList.add(`is-${name}`);
  if (name !== 'shown') stage.classList.remove('animate');
  updateStale();
}

function updateStale() {
  stage.classList.toggle('stale', !!shown && ink.version !== shown.version);
}

function fitFormula() {
  if (!shown) return;
  const box = stage.getBoundingClientRect();
  const base = Math.min(box.height * 0.3, 150);
  formula.style.fontSize = `${base}px`;
  const k = Math.min(1, (box.width * 0.94) / formula.scrollWidth, (box.height * 0.8) / formula.scrollHeight);
  formula.style.fontSize = `${base * k}px`;
}

function replay(el, cls) {
  el.classList.remove(cls);
  void el.offsetWidth; // 強制 reflow，讓動畫重新開始
  el.classList.add(cls);
}

function showResult(version, result, animate) {
  shown = { version, result };
  formula.classList.remove('math-fallback');
  formula.replaceChildren();
  renderMath(formula, result.latex_compact || result.latex, true);
  setState('shown');
  fitFormula();
  document.fonts.ready.then(fitFormula); // KaTeX 字型載入後尺寸會變

  latexEl.textContent = result.latex_compact || result.latex;
  latexEl.classList.remove('empty');

  sympyEl.replaceChildren();
  if (result.sympy) {
    sympyTitle.textContent = result.sympy.kind === 'solve' ? 'SYMPY · 求解' : 'SYMPY · 計算';
    renderMath(sympyEl, result.sympy.latex, true);
  } else {
    sympyTitle.textContent = 'SYMPY';
    sympyEl.innerHTML = '<span class="empty">無法解析或沒有可計算的結果</span>';
  }

  imageEl.src = result.image;
  const [w, h] = result.image_size || [];
  const ms = result.ms || {};
  timingEl.textContent =
    `${w}×${h} px　前處理 ${ms.preprocess} ms　模型 ${ms.model} ms（beam ${result.beam_size}）　SymPy ${ms.sympy} ms`;
  setModel(result.model, result.demo);

  if (animate) {
    replay(stage, 'animate');
    replay(details, 'reveal');
  } else {
    stage.classList.remove('animate');
    details.classList.remove('reveal');
  }
}

function resetDetails() {
  formula.replaceChildren();
  latexEl.textContent = '—';
  latexEl.classList.add('empty');
  sympyTitle.textContent = 'SYMPY';
  sympyEl.innerHTML = '<span class="empty">—</span>';
  imageEl.removeAttribute('src');
  timingEl.textContent = '';
  details.classList.remove('reveal');
}

function setModel(name, demo) {
  if (name) modelChip.textContent = name;
  modelChip.hidden = !!demo; // 示範模式只顯示「示範模式：結果是假的」
  demoFlag.hidden = !demo;
}

// ---------------------------------------------------------------- 筆跡鏡像

function contentBox(strokes) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of strokes) {
    for (const [x, y] of s) {
      if (x < x0) x0 = x;
      if (y < y0) y0 = y;
      if (x > x1) x1 = x;
      if (y > y1) y1 = y;
    }
  }
  return { x0, y0, x1, y1 };
}

function updateTarget() {
  if (!ink.strokes.length) {
    target = view = null;
    return;
  }
  const b = contentBox(ink.strokes);
  const margin = 30;
  const box = { x0: b.x0 - margin, y0: b.y0 - margin, x1: b.x1 + margin, y1: b.y1 + margin };
  // 最小取景：書寫板寬 30%、高 45%，避免只寫一筆時被放得很大
  const minW = ink.width * 0.3;
  const minH = ink.height * 0.45;
  const cx = (box.x0 + box.x1) / 2;
  const cy = (box.y0 + box.y1) / 2;
  if (box.x1 - box.x0 < minW) [box.x0, box.x1] = [cx - minW / 2, cx + minW / 2];
  if (box.y1 - box.y0 < minH) [box.y0, box.y1] = [cy - minH / 2, cy + minH / 2];
  target = target
    ? {
        x0: Math.min(target.x0, box.x0),
        y0: Math.min(target.y0, box.y0),
        x1: Math.max(target.x1, box.x1),
        y1: Math.max(target.y1, box.y1),
      }
    : box;
  if (!view) view = { ...target };
}

function scheduleMirror() {
  if (framePending) return;
  framePending = true;
  requestAnimationFrame(() => {
    framePending = false;
    drawMirror();
  });
}

function drawMirror() {
  const r = mirrorEl.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (mirrorCanvas.width !== Math.round(r.width * dpr) || mirrorCanvas.height !== Math.round(r.height * dpr)) {
    mirrorCanvas.width = Math.round(r.width * dpr);
    mirrorCanvas.height = Math.round(r.height * dpr);
  }
  const ctx = mirrorCtx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, r.width, r.height);
  mirrorEmpty.classList.toggle('hidden', ink.strokes.length > 0);
  if (!view) return;

  // 取景框平滑地追上目標
  let moving = false;
  for (const k of ['x0', 'y0', 'x1', 'y1']) {
    const d = target[k] - view[k];
    if (Math.abs(d) > 0.5) {
      view[k] += d * 0.25;
      moving = true;
    } else {
      view[k] = target[k];
    }
  }

  const pad = 28;
  const vw = view.x1 - view.x0;
  const vh = view.y1 - view.y0;
  const s = Math.min((r.width - 2 * pad) / vw, (r.height - 2 * pad) / vh);
  const ox = (r.width - vw * s) / 2 - view.x0 * s;
  const oy = (r.height - vh * s) / 2 - view.y0 * s;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = INK;
  ctx.fillStyle = INK;
  ctx.lineWidth = Math.max(1.5, Math.min(8, STROKE_WIDTH * s));
  for (const st of ink.strokes) {
    const pts = st.map(([x, y]) => [x * s + ox, y * s + oy]);
    ctx.beginPath();
    if (pts.length === 1) {
      ctx.arc(pts[0][0], pts[0][1], ctx.lineWidth / 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length - 1; i++) {
      ctx.quadraticCurveTo(pts[i][0], pts[i][1], (pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2);
    }
    ctx.lineTo(pts[pts.length - 1][0], pts[pts.length - 1][1]);
    ctx.stroke();
  }
  if (moving) scheduleMirror();
}

// ---------------------------------------------------------------- 其他

document.getElementById('copy').addEventListener('click', async (e) => {
  if (!shown) return;
  try {
    await navigator.clipboard.writeText(shown.result.latex_compact || shown.result.latex);
    e.target.textContent = '已複製';
  } catch (_) {
    e.target.textContent = '複製失敗';
  }
  setTimeout(() => (e.target.textContent = '複製'), 1200);
});

document.getElementById('fullscreen').addEventListener('click', () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen().catch(() => {});
});

window.addEventListener('resize', () => {
  fitFormula();
  scheduleMirror();
});

setInterval(() => {
  const on = channel.peerConnected();
  boardChip.classList.toggle('on', on);
  boardChip.lastChild.textContent = on ? '書寫板已連線' : '書寫板未連線';
}, 1000);

fetch('/api/info')
  .then((r) => r.json())
  .then((info) => setModel(info.model, info.demo))
  .catch(() => {});
