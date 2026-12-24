// node --test tests/heatmap.test.mjs（Node 22+，用最小的假 DOM 執行實際的 heatmap.js）
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const source = readFileSync(new URL('../src/demo/heatmap.js', import.meta.url), 'utf8');

function mount() {
  const make = () => {
    const on = {};
    const classes = new Set();
    return {
      children: [],
      appendChild(c) { this.children.push(c); },
      set innerHTML(_) { this.children = []; },
      addEventListener: (event, fn) => { on[event] = fn; },
      fire: (event, ev = {}) => on[event]({ preventDefault() {}, ...ev }),
      classList: { toggle: (c, yes) => (yes ? classes.add(c) : classes.delete(c)) },
      on: () => classes.has('on'),
      focus() {},
    };
  };
  globalThis.document = { createElement: make };
  const root = make();
  const props = { value: '{"note": "辨識後顯示。", "items": [], "seq": 0}' };
  let changed;
  new Function('element', 'props', 'watch', source)(
    { querySelector: () => root }, props, (_, fn) => { changed = fn; });
  return {
    send(seq, labels, note = '') {
      const items = labels.map((label) => ({ label, title: label, src: `${seq}-${label}` }));
      props.value = JSON.stringify({ note, items, seq });
      changed();
    },
    note: () => root.children.at(-1).textContent,
    row: () => root.children[0],
    src: () => root.children[1]?.src,
  };
}

test('晚到的舊熱力圖不會蓋掉新答案的', () => {
  const h = mount();
  h.send(1, [], '計算中');
  h.send(2, [], '計算中'); // 第二次辨識先完成（同一顆按鈕，或手寫改照片）
  h.send(1, ['舊']);
  assert.equal(h.src(), undefined);
  assert.equal(h.note(), '計算中');
  h.send(2, ['新']);
  assert.equal(h.src(), '2-新');
  h.send(1, ['舊']);
  assert.equal(h.src(), '2-新');
});

test('點選會固定，滑過只是預覽，方向鍵從目前顯示的符號移動', () => {
  const h = mount();
  h.send(1, ['a', 'b', 'c', 'd']);
  const symbols = h.row().children;
  symbols[1].fire('click');
  symbols[3].fire('mouseenter');
  assert.equal(h.src(), '1-d');
  h.row().fire('mouseleave');
  assert.equal(h.src(), '1-b');
  symbols[2].fire('mouseenter');
  h.row().fire('keydown', { key: 'ArrowRight' });
  assert.equal(h.src(), '1-d');
  h.row().fire('keydown', { key: 'ArrowRight' }); // 已經是最後一個
  h.row().fire('mouseleave');
  assert.equal(h.src(), '1-d');
  assert.deepEqual(symbols.map((s) => s.on()), [false, false, false, true]);
});
