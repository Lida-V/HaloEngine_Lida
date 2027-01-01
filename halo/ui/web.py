# Copyright (c) 2026 Lida
"""HALO OBSIDIAN — Web / HTML UI 共通アセット（インラインSVG光輪・CSSトークン）。

外部リソースを一切読み込まないため、厳格な CSP（default-src 'none'; style-src 'unsafe-inline'）
の下でもゼロ遅延・オフラインで完全に描画される。
"""

HALO_SVG = (
    '<svg class="halo-mark" width="24" height="24" viewBox="0 0 24 24" '
    'fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9.5" stroke="#E2B86B" stroke-width="1.35"/>'
    '<circle cx="12" cy="12" r="6.2" stroke="#8F7035" stroke-width="0.9" stroke-dasharray="2.2 1.8"/>'
    '<path d="M12 7.2L13.1 10.9L16.8 12L13.1 13.1L12 16.8L10.9 13.1L7.2 12L10.9 10.9Z" fill="#B8D0F5"/>'
    '<circle cx="12" cy="12" r="1.25" fill="#EDF0F5"/>'
    '</svg>'
)

HALO_CSS_TOKENS = """
:root {
  --halo-void: #090A0D;
  --halo-bg: #0F1115;
  --halo-surface: #161920;
  --halo-raised: #1E222C;
  --halo-hover: #282D3A;
  --halo-border: #2A2F3B;
  --halo-border-hi: #3D4454;
  --halo-gold: #E2B86B;
  --halo-gold-bright: #F2CE88;
  --halo-gold-deep: #8F7035;
  --halo-gold-tint: #252016;
  --halo-rim: #B8D0F5;
  --halo-ink: #EDF0F5;
  --halo-ink-dim: #969EAD;
  --halo-ink-muted: #626A7A;
  --halo-ink-on-gold: #0D0E12;
  --halo-ok: #72C49A;
  --halo-warn: #E59A54;
  --halo-err: #E06464;
  --halo-font: "Yu Gothic UI", "Hiragino Sans", system-ui, sans-serif;
  --halo-mono: "Cascadia Mono", Consolas, ui-monospace, monospace;
}
"""

WEB_BASE_CSS = HALO_CSS_TOKENS + """
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--halo-bg);
  color: var(--halo-ink);
  font: 14px/1.65 var(--halo-font);
}
.halo-brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  letter-spacing: 0.14em;
  color: var(--halo-gold);
}
.halo-brand .sep { color: var(--halo-border-hi); font-weight: 400; }
.halo-brand .mod { color: var(--halo-ink); }
.halo-mark { flex: 0 0 auto; display: block; }
button.halo-primary {
  background: var(--halo-gold);
  border-color: var(--halo-gold);
  color: var(--halo-ink-on-gold);
  font-weight: 700;
}
button.halo-primary:hover {
  background: var(--halo-gold-bright);
  border-color: var(--halo-gold-bright);
}
"""

# HALO CELESTIAL OBSIDIAN — ローカルレビュー・フォーム画面用の共通スタイル
HALO_REVIEW_CSS = HALO_CSS_TOKENS + """
:root {
  --halo-crystal: #8FB8F8;
  --halo-crystal-bright: #C6DCFF;
  --halo-crystal-deep: #3E5D8E;
  --halo-crystal-tint: #161F30;
  --halo-warn-bg: #231914;
  --halo-warn-ink: #F5C591;
}
* { box-sizing: border-box; }
body {
  margin: 0 auto;
  background-color: var(--halo-bg);
  background-image:
    radial-gradient(circle at 1px 1px, rgba(143, 184, 248, 0.08) 1px, transparent 0),
    linear-gradient(180deg, #13161F 0%, var(--halo-bg) 220px);
  background-size: 22px 22px, 100% 100%;
  color: var(--halo-ink);
  font: 15px/1.7 var(--halo-font);
}
.halo-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding: 10px 14px;
  margin-bottom: 18px;
  background: linear-gradient(180deg, #1B1F29 0%, var(--halo-surface) 100%);
  border: 1px solid var(--halo-border);
  border-top-color: var(--halo-border-hi);
  box-shadow: inset 0 1px 0 rgba(198, 220, 255, 0.14);
  font-size: 13px;
  color: var(--halo-ink-dim);
  position: relative;
}
.halo-bar::after {
  content: "";
  position: absolute;
  left: 0;
  bottom: -1px;
  width: 112px;
  height: 1px;
  background: linear-gradient(90deg, var(--halo-gold), var(--halo-crystal), transparent);
}
.halo-bar .halo-brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  letter-spacing: 0.12em;
  color: var(--halo-gold);
  white-space: nowrap;
}
.halo-bar .sep { color: var(--halo-border-hi); font-weight: 400; }
.halo-bar .mod { color: var(--halo-ink); letter-spacing: 0.06em; font-weight: 600; white-space: nowrap; }
.halo-bar .meta {
  font-family: var(--halo-mono);
  font-size: 12px;
  color: var(--halo-crystal-bright);
  white-space: nowrap;
}
svg.halo-mark {
  flex: 0 0 24px;
  display: block;
  width: 24px !important;
  height: 24px !important;
  max-height: 24px !important;
  background: none !important;
  border: none !important;
}
h1 {
  font-size: clamp(22px, 3vw, 32px);
  line-height: 1.35;
  margin: 10px 0 16px;
  color: var(--halo-ink);
  letter-spacing: 0.01em;
}
h2 {
  margin: 30px 0 12px;
  padding-top: 14px;
  border-top: 1px solid var(--halo-border);
  font-size: 18px;
  color: var(--halo-ink);
  display: flex;
  align-items: center;
  gap: 8px;
}
h2::before {
  content: "◆";
  color: var(--halo-crystal);
  font-size: 11px;
}
h3 { font-size: 15px; color: var(--halo-gold-bright); margin: 18px 0 8px; }
p { color: var(--halo-ink-dim); margin: 8px 0 14px; }
p strong, p b { color: var(--halo-ink); }
a {
  color: var(--halo-crystal-bright);
  text-decoration: none;
  border-bottom: 1px solid rgba(143, 184, 248, 0.28);
}
a:hover {
  color: var(--halo-gold-bright);
  border-bottom-color: var(--halo-gold);
}
button, select, input[type=number], input[type=text], textarea {
  font: inherit;
  color: var(--halo-ink);
  background: var(--halo-raised);
  border: 1px solid var(--halo-border-hi);
  border-radius: 3px;
  padding: 6px 12px;
}
button {
  cursor: pointer;
  background: linear-gradient(180deg, #242937 0%, #191D26 100%);
  box-shadow: inset 0 1px 0 rgba(198, 220, 255, 0.14);
  clip-path: polygon(4px 0, calc(100% - 4px) 0, 100% 4px, 100% calc(100% - 4px), calc(100% - 4px) 100%, 4px 100%, 0 calc(100% - 4px), 0 4px);
  transition: border-color .12s, background .12s, color .12s;
}
button:hover {
  background: linear-gradient(180deg, #2C3344 0%, #202633 100%);
  border-color: var(--halo-crystal);
  color: #fff;
}
button:disabled { opacity: .45; cursor: default; }
button[aria-pressed=true],
button.halo-primary,
button[type=submit] {
  background: linear-gradient(180deg, #EBC67D 0%, #C89B4D 100%);
  border-color: var(--halo-gold-bright);
  color: var(--halo-ink-on-gold);
  font-weight: 700;
  box-shadow: inset 0 1px 0 rgba(255, 245, 220, 0.5);
}
button[aria-pressed=true]:hover,
button.halo-primary:hover,
button[type=submit]:hover {
  background: linear-gradient(180deg, #F6D89B 0%, #D9AC5B 100%);
  color: #090A0D;
}
input[type=range] { accent-color: var(--halo-gold); cursor: pointer; }
select, input[type=number], input[type=text], textarea {
  background: var(--halo-void);
  border-color: var(--halo-border);
}
select:focus, input:focus, textarea:focus {
  outline: 1px solid var(--halo-crystal);
  border-color: var(--halo-crystal);
}
video, img {
  display: block;
  width: 100%;
  background: var(--halo-void);
  border: 1px solid var(--halo-border);
}
video { max-height: 62vh; }
table {
  border-collapse: collapse;
  width: 100%;
  margin: 10px 0 16px;
  font-variant-numeric: tabular-nums;
  background: var(--halo-surface);
  border: 1px solid var(--halo-border);
}
th, td {
  padding: 8px 10px;
  border-bottom: 1px solid var(--halo-border);
  text-align: right;
}
th {
  color: var(--halo-ink-dim);
  font-weight: 600;
  background: rgba(9, 10, 13, 0.35);
}
th:first-child, td:first-child { text-align: left; }
tbody tr:hover { background: rgba(143, 184, 248, 0.05); }
ul, ol {
  color: var(--halo-ink-dim);
  padding-left: 22px;
}
li { margin: 4px 0; }
li b, li strong { color: var(--halo-gold-bright); }
aside, .warn, ul.warn-list {
  background: var(--halo-warn-bg);
  color: var(--halo-warn-ink);
  border: 1px solid rgba(229, 154, 84, 0.35);
  border-left: 3px solid var(--halo-warn);
  padding: 12px 16px;
  margin: 14px 0;
}
small { color: var(--halo-ink-muted); }
output {
  font-family: var(--halo-mono);
  color: var(--halo-crystal-bright);
  font-variant-numeric: tabular-nums;
}
footer {
  margin: 30px 0 12px;
  padding: 14px 0;
  border-top: 1px solid var(--halo-border);
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  font-size: 13px;
}
svg:not(.halo-mark) {
  background: var(--halo-void);
  border: 1px solid var(--halo-border);
}
"""


def halo_brand_bar(module, meta=""):
    """ローカルレビューHTML上部に配置する統一ブランドバー。"""
    from html import escape
    meta_html = f'<span class="meta">{escape(meta)}</span>' if meta else ""
    return (
        f'<header class="halo-bar">'
        f'<span class="halo-brand">{HALO_SVG}'
        f'<span>LIDA HALO</span><span class="sep">/</span>'
        f'<span class="mod">{escape(module)}</span></span>'
        f'{meta_html}</header>'
    )
