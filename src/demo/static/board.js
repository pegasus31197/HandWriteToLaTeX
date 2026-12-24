// C 面書寫板：收集筆跡（CSS px，y 向下）、同步到結果頁、按「揭曉」送到 /api/recognize。
import { openChannel, renderMath } from './channel.js';

const STROKE_WIDTH = 3.5; // 畫面上的筆寬；模型輸入由伺服器用訓練的 render 重畫，與這個無關
const MIN_DIST = 0.75; // 與前一點距離小於這個的點不記錄
const ERASER_RADIUS = 14;
const AUTO_DELAY_MS = 1500;
const INK = '#f3efe6';

const pad = document.getElementById('pad');
const canvas = document.getElementById('ink');
const ctx = canvas.getContext('2d');
const hint = document.getElementById('hint');
const toastEl = document.getElementById('toast');
const penChip = document.getElementById('pen-state');
const displayChip = document.getElementById('display-state');
const mini = document.getElementById('result-mini');
const revealBtn = document.getElementById('reveal');
const autoBtn = document.getElementById('auto');

let strokes = []; // 已完成的筆畫：[[[x, y], ...], ...]
let current = null; // 正在畫的筆畫
let activePointer = null;
let erasing = false;
let penSeen = false; // 偵測到觸控筆後，手指觸控一律忽略（防手掌誤觸）
let version = 0; // 筆跡每變一次 +1；結果帶著當時的 version，對不上就是過期
let lastResult = null; // {version, data}
let pending = null; // 只保留當前筆跡的 AbortController
let autoReveal = localStorage.getItem('hw2latex-auto') === '1';
let autoTimer = null;
let rect = pad.getBoundingClientRect();
let framePending = false;

const channel = openChannel('board', (msg) => {
  if (msg.type === 'hello') {
    sendInk();
    if (lastResult) channel.post({ type: 'result', version: lastResult.version, result: lastResult.data, replay: false });
  }
});

// ---------------------------------------------------------------- 繪製

function resize() {
  rect = pad.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  schedule();
}
new ResizeObserver(resize).observe(pad);

function drawStroke(s) {
  if (s.length === 1) {
    ctx.beginPath();
    ctx.arc(s[0][0], s[0][1], STROKE_WIDTH / 2, 0, Math.PI * 2);
    ctx.fill();
    return;
  }
  ctx.beginPath();
  ctx.moveTo(s[0][0], s[0][1]);
  for (let i = 1; i < s.length - 1; i++) {
    // 以相鄰兩點的中點為端點畫二次曲線，線條比直接連點平滑
    ctx.quadraticCurveTo(s[i][0], s[i][1], (s[i][0] + s[i + 1][0]) / 2, (s[i][1] + s[i + 1][1]) / 2);
  }
  const last = s[s.length - 1];
  ctx.lineTo(last[0], last[1]);
  ctx.stroke();
}

function redraw() {
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = STROKE_WIDTH;
  ctx.strokeStyle = INK;
  ctx.fillStyle = INK;
  strokes.forEach(drawStroke);
  if (current) drawStroke(current);
}

function schedule() {
  if (framePending) return;
  framePending = true;
  requestAnimationFrame(() => {
    framePending = false;
    redraw();
    sendInk();
    updateChrome();
  });
}

function sendInk() {
  channel.post({
    type: 'ink',
    strokes: current ? [...strokes, current] : strokes,
    width: rect.width,
    height: rect.height,
    version,
  });
}

function updateChrome() {
  hint.classList.toggle('hidden', strokes.length > 0 || current !== null);
  mini.classList.toggle('stale', !!lastResult && lastResult.version !== version);
}

// ---------------------------------------------------------------- 輸入

const pos = (e) => [e.clientX - rect.left, e.clientY - rect.top];
// 橡皮擦端（buttons 32 / button 5）或筆的側鍵（buttons 2 / button 2）
const isEraser = (e) => e.pointerType === 'pen' && ((e.buttons & 34) !== 0 || e.button === 5 || e.button === 2);

function segmentDistance(p, a, b) {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len2 = dx * dx + dy * dy;
  const t = len2 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2)) : 0;
  return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}

function inkChanged() {
  version++;
  if (pending) {
    pending.abort();
    pending = null;
    revealBtn.classList.remove('busy');
    channel.post({ type: 'cancel' });
  }
}

function eraseAt(p) {
  const hit = (s) =>
    s.length === 1
      ? Math.hypot(p[0] - s[0][0], p[1] - s[0][1]) < ERASER_RADIUS
      : s.some((q, i) => i > 0 && segmentDistance(p, s[i - 1], q) < ERASER_RADIUS);
  const kept = strokes.filter((s) => !hit(s));
  if (kept.length !== strokes.length) {
    strokes = kept;
    inkChanged();
    schedule();
  }
}

canvas.addEventListener('pointerdown', (e) => {
  if (e.pointerType === 'pen' && !penSeen) {
    penSeen = true;
    penChip.classList.add('on');
    penChip.lastChild.textContent = '觸控筆（忽略手指）';
  }
  if (penSeen && e.pointerType === 'touch') return;
  if (activePointer !== null) return; // 一次只畫一條，第二根手指忽略
  e.preventDefault();
  activePointer = e.pointerId;
  canvas.setPointerCapture(e.pointerId);
  clearTimeout(autoTimer);
  erasing = isEraser(e);
  pad.classList.toggle('erasing', erasing);
  if (erasing) {
    eraseAt(pos(e));
    return;
  }
  current = [pos(e)];
  inkChanged();
  schedule();
});

canvas.addEventListener('pointermove', (e) => {
  if (e.pointerId !== activePointer) return;
  const events = (e.getCoalescedEvents && e.getCoalescedEvents()) || [];
  for (const ev of events.length ? events : [e]) {
    const p = pos(ev);
    if (erasing) {
      eraseAt(p);
    } else {
      const last = current[current.length - 1];
      if (Math.hypot(p[0] - last[0], p[1] - last[1]) >= MIN_DIST) current.push(p);
    }
  }
  schedule();
});

function endPointer(e, keep) {
  if (e.pointerId !== activePointer) return;
  activePointer = null;
  if (current && keep) strokes.push(current);
  current = null;
  erasing = false;
  pad.classList.remove('erasing');
  schedule();
  if (autoReveal && keep && strokes.length) autoTimer = setTimeout(reveal, AUTO_DELAY_MS);
}
canvas.addEventListener('pointerup', (e) => endPointer(e, true));
canvas.addEventListener('pointercancel', (e) => endPointer(e, false));
document.addEventListener('contextmenu', (e) => e.preventDefault()); // 筆長按、側鍵不跳選單

// ---------------------------------------------------------------- 動作

let toastTimer = null;
function toast(message, isError = false) {
  toastEl.textContent = message;
  toastEl.classList.toggle('error', isError);
  toastEl.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('show'), isError ? 3500 : 1600);
}

const round1 = (v) => Math.round(v * 10) / 10;

async function reveal() {
  clearTimeout(autoTimer);
  if (pending || current) return;
  if (!strokes.length) {
    toast('先寫一個數學式');
    return;
  }
  if (lastResult && lastResult.version === version) {
    channel.post({ type: 'result', version, result: lastResult.data, replay: true }); // 同一份筆跡：只重播動畫
    return;
  }
  const v = version;
  const controller = new AbortController();
  pending = controller;
  revealBtn.classList.add('busy');
  channel.post({ type: 'pending', version: v });
  try {
    const res = await fetch('/api/recognize', {
      signal: controller.signal,
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strokes: strokes.map((s) => s.map(([x, y]) => [round1(x), round1(y)])) }),
    });
    const data = await res.json().catch(() => ({}));
    if (v !== version) return;
    if (!res.ok) {
      const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join('；') : data.detail;
      throw new Error(detail || `伺服器錯誤 ${res.status}`);
    }
    lastResult = { version: v, data };
    channel.post({ type: 'result', version: v, result: data, replay: true });
    mini.replaceChildren();
    renderMath(mini, data.latex_compact || data.latex, false);
  } catch (err) {
    if (v !== version) return;
    const message = err instanceof TypeError ? '連不上伺服器' : err.message;
    channel.post({ type: 'error', version: v, message });
    toast(message, true);
  } finally {
    // 已取消的請求可能晚於下一次辨識結束。
    if (pending === controller) {
      pending = null;
      revealBtn.classList.remove('busy');
      updateChrome();
    }
  }
}

function undo() {
  if (!strokes.length) return;
  strokes.pop();
  inkChanged();
  clearTimeout(autoTimer);
  schedule();
}

function clearAll() {
  strokes = [];
  current = null;
  activePointer = null;
  pad.classList.remove('erasing');
  inkChanged();
  lastResult = null;
  clearTimeout(autoTimer);
  mini.replaceChildren();
  channel.post({ type: 'clear' });
  schedule();
}

// 結果頁開到另一個螢幕：Window Management API（Edge / Chrome，第一次會詢問權限）；不支援就開新視窗
async function openDisplay() {
  const url = '/display';
  if ('getScreenDetails' in window) {
    try {
      const details = await window.getScreenDetails();
      const others = details.screens.filter((s) => s !== details.currentScreen);
      const target = others.sort((a, b) => b.availHeight - a.availHeight)[0];
      if (target) {
        const features = `left=${target.availLeft},top=${target.availTop},width=${target.availWidth},height=${target.availHeight}`;
        if (window.open(url, 'hw2latex-display', features)) return;
      }
    } catch (_) {
      /* 使用者拒絕權限：退回一般視窗 */
    }
  }
  if (!window.open(url, 'hw2latex-display')) toast('瀏覽器擋下了彈出視窗，請允許後再按一次', true);
  else toast('結果頁已開啟：拖到主螢幕後按 F11 全螢幕');
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen().catch(() => toast('無法進入全螢幕', true));
}

function setAuto(on) {
  autoReveal = on;
  autoBtn.setAttribute('aria-pressed', String(on));
  localStorage.setItem('hw2latex-auto', on ? '1' : '0');
  if (!on) clearTimeout(autoTimer);
}

revealBtn.addEventListener('click', reveal);
document.getElementById('undo').addEventListener('click', undo);
document.getElementById('clear').addEventListener('click', clearAll);
document.getElementById('open-display').addEventListener('click', openDisplay);
document.getElementById('fullscreen').addEventListener('click', toggleFullscreen);
autoBtn.addEventListener('click', () => setAuto(!autoReveal));
setAuto(autoReveal);

document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    reveal();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    undo();
  } else if (e.key === 'Escape' || e.key === 'Delete') {
    clearAll();
  }
});

setInterval(() => {
  const on = channel.peerConnected();
  displayChip.classList.toggle('on', on);
  displayChip.lastChild.textContent = on ? '主螢幕已連線' : '主螢幕未連線';
}, 1000);

resize();
