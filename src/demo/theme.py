"""Gradio Demo 的外觀：與書寫板（``static/display.html``）同一套深色配色，不從網路載入字型。"""

from __future__ import annotations

from pathlib import Path

import gradio as gr

__all__ = ["CSS_PATH", "FORCE_DARK", "PICK_BRUSH", "build_theme"]

CSS_PATH = Path(__file__).resolve().parent / "app.css"
# 手寫區外圍的顏色由 Gradio 依深淺色模式決定，不受 CSS 控制，所以固定用深色模式開啟
FORCE_DARK = """<script>
const url = new URL(window.location);
if (url.searchParams.get('__theme') !== 'dark') {
  url.searchParams.set('__theme', 'dark');
  window.location.replace(url);
}
</script>"""
# 開頁就選好畫筆，不用先點工具列；手寫區比頁面晚出現，所以等到按鈕出現為止
PICK_BRUSH = """() => {
  const timer = setInterval(() => {
    const brush = document.querySelector('#hw-sketch button[aria-label="Brush"]');
    if (!brush) return;
    clearInterval(timer);
    brush.click();
  }, 200);
  setTimeout(() => clearInterval(timer), 20000);
}"""
BG, PANEL, RAISED, LINE = "#0b0e12", "#10151b", "#161d25", "#1f2731"
INK, MUTED, ACCENT, ON_ACCENT = "#f3efe6", "#93a0ae", "#f2b544", "#1d1504"


def build_theme() -> gr.themes.Base:
    values = {
        "body_background_fill": BG,
        "body_text_color": INK,
        "body_text_color_subdued": MUTED,
        "background_fill_primary": RAISED,
        "background_fill_secondary": PANEL,
        "block_background_fill": PANEL,
        "block_border_color": LINE,
        "block_label_background_fill": PANEL,
        "block_label_text_color": MUTED,
        "block_label_border_color": LINE,
        "block_title_text_color": MUTED,
        "block_info_text_color": MUTED,
        "border_color_primary": LINE,
        "border_color_accent": ACCENT,
        "color_accent_soft": RAISED,
        "input_background_fill": BG,
        "input_border_color": LINE,
        "input_border_color_focus": ACCENT,
        "button_primary_background_fill": ACCENT,
        "button_primary_background_fill_hover": "#ffc65c",
        "button_primary_text_color": ON_ACCENT,
        "button_primary_border_color": ACCENT,
        "button_secondary_background_fill": RAISED,
        "button_secondary_background_fill_hover": LINE,
        "button_secondary_text_color": INK,
        "button_secondary_border_color": LINE,
        "checkbox_label_background_fill": BG,
        "checkbox_label_background_fill_hover": RAISED,
        "checkbox_label_background_fill_selected": RAISED,
        "checkbox_label_text_color": INK,
        "checkbox_label_border_color": LINE,
        "checkbox_background_color": BG,
        "checkbox_background_color_selected": ACCENT,
        "checkbox_border_color": "#3a4654",
        "checkbox_border_color_selected": ACCENT,
        "slider_color": ACCENT,
        "loader_color": ACCENT,
        "code_background_fill": BG,
    }
    fonts = ["Segoe UI", "Microsoft JhengHei", "Noto Sans TC", "system-ui", "sans-serif"]
    theme = gr.themes.Base(
        primary_hue="amber",
        neutral_hue="slate",
        font=fonts,
        font_mono=["Cascadia Mono", "Consolas", "ui-monospace", "monospace"],
    )
    # 淺色與深色模式用同一組顏色：不管系統設定是哪一種，畫面都和書寫板一致
    both = values | {f"{k}_dark": v for k, v in values.items()}
    return theme.set(**{k: v for k, v in both.items() if hasattr(theme, k)}, color_accent=ACCENT)
