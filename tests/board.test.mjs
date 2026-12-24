// node --test tests/board.test.mjs（Node 22+，使用實際 board.js 和可控制回應順序的 fetch）
import assert from 'node:assert/strict';
import test from 'node:test';

test('清空後忽略過期結果，新筆跡的自動辨識不受之前的回應影響', async (t) => {
  const messages = [];
  const requests = [];
  const handlers = {};
  const element = (id) => ({
    addEventListener: (event, fn) => { handlers[id + ':' + event] = fn; },
    classList: { add() {}, remove() {}, toggle() {} },
    getBoundingClientRect: () => ({ width: 100, height: 80 }),
    getContext: () => ({ setTransform() {} }),
    setAttribute() {}, setPointerCapture() {}, replaceChildren() {},
  });
  Object.assign(globalThis, {
    document: { getElementById: element, addEventListener() {} },
    window: {},
    localStorage: { getItem: () => '1', setItem() {} },
    BroadcastChannel: class { postMessage(msg) { messages.push(msg); } },
    ResizeObserver: class { observe() {} },
    requestAnimationFrame() {},
    fetch: (_, { signal }) => new Promise((resolve, reject) => {
      requests.push({ resolve, reject, signal });
    }),
  });
  t.mock.method(globalThis, 'setInterval', () => {});
  let auto;
  t.mock.method(globalThis, 'setTimeout', (fn) => { auto = fn; });
  await import('../src/demo/static/board.js');
  const draw = () => {
    const event = { pointerId: 1, clientX: 10, clientY: 10, preventDefault() {} };
    handlers['ink:pointerdown'](event);
    handlers['ink:pointerup'](event);
    return auto();
  };
  const reply = (latex) => ({ ok: true, json: async () => ({ latex }) });

  const first = draw();
  handlers['clear:click']();
  assert.equal(requests[0].signal.aborted, true);
  requests[0].resolve(reply('old'));
  await first;
  assert.equal(messages.at(-1).type, 'clear');

  const second = draw();
  const third = draw();
  assert.equal(requests.length, 3);
  assert.equal(requests[1].signal.aborted, true);
  requests[1].reject(new Error('stale'));
  await second;
  await handlers['reveal:click'](); // 仍在辨識，不應再發送一次
  assert.equal(requests.length, 3);
  requests[2].resolve(reply('new'));
  await third;
  assert.deepEqual(messages.filter(m => m.type === 'result' || m.type === 'error')
    .map(m => m.result?.latex), ['new']);
});
