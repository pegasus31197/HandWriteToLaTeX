// 符號方塊編輯器（gr.HTML 的 js_on_load；負責：joe20051119）
//
// props.value：JSON 字串 {"tokens": [...], "origin": "model" | "edit" | "text", "seq": n}
// props.palette：JSON 字串 [{"group", "items": [{"label", "tokens", "title"}]}]
// props.labels：JSON 字串 {token: 顯示文字}
//
// 操作（滑鼠拖曳，或「先點選、再點目標」給觸控螢幕用）：
//   元件庫 → 方塊：替換        元件庫 → 方塊之間的縫：插入
//   方塊 → 方塊：互換位置      方塊 → 縫：移動
//   方塊 → 垃圾桶：刪除        選取方塊後按 Delete / Backspace：刪除
// 每次修改後更新 props.value 並 trigger('change')，由 Python 產生 LaTeX、渲染與 SymPy 結果。

const parse = (s, fallback) => {
  try { return JSON.parse(s); } catch (e) { return fallback; }
};
const palette = parse(props.palette, []);
const labels = parse(props.labels, {});
const label = (t) => labels[t] ?? t;

let state = { tokens: [], original: [], history: [], future: [], armed: null, selected: null };
let lastSeq = null;
const upperGroups = {};  // 字母分類目前顯示大寫？
const openGroups = {};  // 使用者展開 / 收合過的分類（重畫時保留）

const root = () => element.querySelector('.hme-editor');

function commit(newTokens) {
  state.history.push(state.tokens.slice());
  if (state.history.length > 100) state.history.shift();
  state.future = [];
  state.tokens = newTokens;
  state.selected = null;
  push();
}

function push() {
  const seq = Date.now();
  lastSeq = seq;
  props.value = JSON.stringify({ tokens: state.tokens, origin: 'edit', seq });
  draw();
  trigger('change');
}

function loadFromValue() {
  const v = parse(props.value, { tokens: [] });
  if (v.seq !== undefined && v.seq === lastSeq) return false;  // 自己剛送出的
  lastSeq = v.seq ?? null;
  state.tokens = (v.tokens || []).slice();
  if (v.origin !== 'edit') {  // 模型或文字框來的新結果：重設復原紀錄
    state.original = state.tokens.slice();
    state.history = [];
    state.future = [];
  }
  state.selected = null;
  return true;
}

// ---- 拖曳資料 ----
// dataTransfer 只能放字串：palette:<group>:<index> 或 token:<index>
let dragging = null;

function dropOn(kind, index) {
  const src = dragging || state.armed;
  dragging = null;
  if (!src) return;
  const toks = state.tokens.slice();
  if (src.type === 'palette') {
    if (kind === 'token') toks.splice(index, 1, ...src.tokens);
    else if (kind === 'gap') toks.splice(index, 0, ...src.tokens);
    else return;
    state.armed = null;
    commit(toks);
  } else if (src.type === 'token') {
    const from = src.index;
    if (kind === 'trash') {
      toks.splice(from, 1);
    } else if (kind === 'token') {
      if (from === index) return;
      [toks[from], toks[index]] = [toks[index], toks[from]];
    } else if (kind === 'gap') {
      if (index === from || index === from + 1) return;
      const [t] = toks.splice(from, 1);
      toks.splice(index > from ? index - 1 : index, 0, t);
    }
    commit(toks);
  }
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function makeDropTarget(node, kind, index) {
  node.addEventListener('dragover', (ev) => { ev.preventDefault(); node.classList.add('over'); });
  node.addEventListener('dragleave', () => node.classList.remove('over'));
  node.addEventListener('drop', (ev) => {
    ev.preventDefault();
    node.classList.remove('over');
    dropOn(kind, index);
  });
}

function draw() {
  const r = root();
  if (!r) return;
  r.innerHTML = '';

  // 工具列
  const bar = el('div', 'bar');
  const btn = (text, title, fn, disabled) => {
    const b = el('button', 'tool', text);
    b.title = title;
    b.disabled = !!disabled;
    b.addEventListener('click', fn);
    bar.appendChild(b);
  };
  btn('↶ 復原', '復原上一步', () => {
    if (!state.history.length) return;
    state.future.push(state.tokens.slice());
    state.tokens = state.history.pop();
    push();
  }, !state.history.length);
  btn('↷ 重做', '重做', () => {
    if (!state.future.length) return;
    state.history.push(state.tokens.slice());
    state.tokens = state.future.pop();
    push();
  }, !state.future.length);
  btn('⟲ 回到辨識結果', '還原成模型的輸出', () => commit(state.original.slice()),
      !state.original.length);
  btn('✕ 清空', '刪除全部方塊', () => commit([]), !state.tokens.length);
  const trash = el('div', 'trash', '🗑 拖到這裡刪除');
  makeDropTarget(trash, 'trash', -1);
  trash.addEventListener('click', () => {
    if (state.selected !== null) {
      const toks = state.tokens.slice();
      toks.splice(state.selected, 1);
      commit(toks);
    }
  });
  bar.appendChild(trash);
  r.appendChild(bar);

  // 方塊列
  const row = el('div', 'row');
  row.tabIndex = 0;
  const gap = (i) => {
    const g = el('div', 'gap');
    makeDropTarget(g, 'gap', i);
    g.addEventListener('click', () => { if (state.armed) dropOn('gap', i); });
    return g;
  };
  if (!state.tokens.length) {
    const empty = el('div', 'empty', '（沒有符號：從下方元件庫拖進來，或先辨識一張圖）');
    makeDropTarget(empty, 'gap', 0);
    empty.addEventListener('click', () => { if (state.armed) dropOn('gap', 0); });
    row.appendChild(empty);
  }
  state.tokens.forEach((t, i) => {
    if (i === 0) row.appendChild(gap(0));
    const b = el('div', 'tok', label(t));
    if (t === '{' || t === '}') b.classList.add('brace');
    if (state.selected === i) b.classList.add('selected');
    b.title = `${t}（第 ${i + 1} 個）`;
    b.draggable = true;
    b.addEventListener('dragstart', (ev) => {
      dragging = { type: 'token', index: i };
      ev.dataTransfer.setData('text/plain', `token:${i}`);
      ev.dataTransfer.effectAllowed = 'move';
    });
    b.addEventListener('dragend', () => { dragging = null; });
    makeDropTarget(b, 'token', i);
    b.addEventListener('click', () => {
      if (state.armed) { dropOn('token', i); return; }
      state.selected = state.selected === i ? null : i;
      draw();
      root().querySelector('.row').focus();
    });
    row.appendChild(b);
    row.appendChild(gap(i + 1));
  });
  row.addEventListener('keydown', (ev) => {
    if ((ev.key === 'Delete' || ev.key === 'Backspace') && state.selected !== null) {
      ev.preventDefault();
      const toks = state.tokens.slice();
      toks.splice(state.selected, 1);
      commit(toks);
    } else if (ev.key === 'Escape') {
      state.selected = null;
      state.armed = null;
      draw();
    }
  });
  r.appendChild(row);

  const hint = el('div', 'hint');
  hint.textContent = state.armed
    ? `已選「${state.armed.label}」：點一個方塊替換，或點方塊之間的縫插入（Esc 取消）`
    : '拖曳：元件 → 方塊＝替換、元件 → 縫＝插入、方塊 → 方塊＝互換、方塊 → 🗑＝刪除'
      + '（觸控：先點元件、再點方塊）';
  r.appendChild(hint);

  // 元件庫
  const lib = el('div', 'lib');
  palette.forEach((g, gi) => {
    const box = el('details', 'grp');
    box.open = g.group in openGroups ? openGroups[g.group] : gi < 4;
    box.addEventListener('toggle', () => { openGroups[g.group] = box.open; });
    const summary = el('summary', '', g.group);
    const upper = !!upperGroups[g.group];
    if (g.toggle) {
      const sw = el('button', 'case', upper ? '大寫 ⇄ 小寫' : '小寫 ⇄ 大寫');
      sw.title = '切換大小寫';
      sw.addEventListener('click', (ev) => {
        ev.preventDefault();  // 不要讓 <summary> 收合
        ev.stopPropagation();
        upperGroups[g.group] = !upper;
        box.open = true;
        openGroups[g.group] = true;
        draw();
      });
      summary.appendChild(sw);
    }
    box.appendChild(summary);
    const items = el('div', 'items');
    const shown = g.toggle ? g.items.filter((it) => (it.case === 'upper') === upper) : g.items;
    shown.forEach((it) => {
      const c = el('div', 'chip', it.label);
      if (it.oov) c.classList.add('oov');
      c.title = it.title;
      c.draggable = true;
      const src = { type: 'palette', tokens: it.tokens, label: it.label };
      if (state.armed && state.armed.label === it.label
          && state.armed.tokens.join(' ') === it.tokens.join(' ')) c.classList.add('armed');
      c.addEventListener('dragstart', (ev) => {
        dragging = src;
        ev.dataTransfer.setData('text/plain', `palette:${it.tokens.join(' ')}`);
        ev.dataTransfer.effectAllowed = 'copy';
      });
      c.addEventListener('dragend', () => { dragging = null; });
      c.addEventListener('click', () => {
        if (state.selected !== null) {  // 已選方塊：直接替換
          const toks = state.tokens.slice();
          toks.splice(state.selected, 1, ...it.tokens);
          commit(toks);
          return;
        }
        state.armed = state.armed && state.armed.label === it.label ? null : src;
        draw();
      });
      items.appendChild(c);
    });
    box.appendChild(items);
    lib.appendChild(box);
  });
  r.appendChild(lib);
  r.appendChild(el('div', 'legend', '虛線框的符號不在模型詞彙裡（模型不會輸出），只能手動放入。'));
}

loadFromValue();
draw();
watch('value', () => { if (loadFromValue()) draw(); });
