// attention 熱力圖（gr.HTML 的 js_on_load）
//
// props.value：JSON 字串 {"note": 說明, "items": [{"label", "title", "src"}], "seq": 第幾次辨識}
// （src/demo/heatmap.py）；seq 比畫面上小的是晚到的舊結果，略過。
// 點選會固定在該符號；滑過只是暫時預覽，離開符號列就回到固定的符號；← → 從目前顯示的符號移動。
// 圖都已經在 value 裡，切換時不用再問伺服器。

const root = () => element.querySelector('.hme-heat');

let latest = 0;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function draw() {
  const r = root();
  if (!r) return;
  let v;
  try { v = JSON.parse(props.value); } catch (e) { v = {}; }
  if ((v.seq || 0) < latest) return;
  latest = v.seq || 0;
  const items = v.items || [];
  r.innerHTML = '';
  if (items.length) {
    const row = el('div', 'syms');
    const img = el('img');
    const buttons = [];
    let pinned = 0;
    let shown = 0;
    const show = (i) => {
      shown = i;
      buttons.forEach((b, k) => b.classList.toggle('on', k === i));
      img.src = items[i].src;
      img.alt = `寫出第 ${i + 1} 個符號 ${items[i].title} 時的注意力`;
    };
    const pin = (i) => {
      pinned = i;
      buttons.forEach((b, k) => { b.tabIndex = k === i ? 0 : -1; });
      show(i);
    };
    items.forEach((it, i) => {
      const b = el('button', 'sym', it.label);
      b.title = it.title;
      b.addEventListener('mouseenter', () => show(i));
      b.addEventListener('click', () => pin(i));
      buttons.push(b);
      row.appendChild(b);
    });
    row.addEventListener('mouseleave', () => show(pinned));
    row.addEventListener('keydown', (ev) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[ev.key];
      if (!step || !buttons[shown + step]) return;
      ev.preventDefault();
      pin(shown + step);
      buttons[pinned].focus();
    });
    r.appendChild(row);
    r.appendChild(img);
    pin(0);
  }
  r.appendChild(el('div', 'note', v.note || ''));
}

draw();
watch('value', draw);
