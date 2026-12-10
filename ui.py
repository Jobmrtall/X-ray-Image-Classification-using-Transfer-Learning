"""Visual layer for the Streamlit app: dark clinical theme, cards, badges and icons."""

from __future__ import annotations

import html
from urllib.parse import quote

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------- design tokens
BG = "#0A0F1A"
CARD = "#131A26"
CARD_2 = "#1A2333"
BORDER = "rgba(255,255,255,0.08)"
TEXT = "#E7EAF0"
MUTED = "#9AA3B5"
ACCENT = "#4F46E5"
ACCENT_SOFT = "#6D7CFF"
RED, AMBER, GREEN = "#F05252", "#F5A524", "#22C55E"
CLASS_COLORS = {"COVID-19": RED, "Normal": GREEN, "Pneumonia": AMBER}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, h1, h2, h3, h4, h5, h6,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {{
  font-family: 'Outfit', system-ui, sans-serif !important;
}}
.stApp {{
  background:
    radial-gradient(1100px 420px at 55% -120px, rgba(37, 99, 235, .55), rgba(30, 64, 175, .18) 45%, transparent 70%),
    {BG};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: #0D1320; border-right: 1px solid {BORDER}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
h1, h2, h3 {{ color: {TEXT}; letter-spacing: -.01em; }}

/* images: rounded, dark frame like the template */
[data-testid="stImage"] img {{ border-radius: 22px; background: #000; }}
[data-testid="stImageCaption"], [data-testid="caption"] {{ color: {MUTED}; }}

/* metrics as cards */
[data-testid="stMetric"] {{
  background: {CARD}; border: 1px solid {BORDER}; border-radius: 20px; padding: 18px 20px;
}}
[data-testid="stMetricValue"] {{ color: {TEXT}; font-weight: 600; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; }}

/* uploader, expanders, dataframes */
[data-testid="stFileUploaderDropzone"] {{
  background: {CARD}; border: 1.5px dashed rgba(109,124,255,.45); border-radius: 22px; padding: 26px;
}}
[data-testid="stExpander"] details {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 18px; }}
[data-testid="stPlotlyChart"] {{ border-radius: 22px; overflow: hidden; border: 1px solid {BORDER}; }}
[data-testid="stDataFrame"] {{ border-radius: 16px; overflow: hidden; border: 1px solid {BORDER}; }}
.stDownloadButton button, .stButton button {{
  background: {ACCENT}; color: #fff; border: 0; border-radius: 999px; padding: .55rem 1.3rem; font-weight: 500;
}}
.stDownloadButton button:hover, .stButton button:hover {{ background: #4338CA; color: #fff; }}

/* ---------- custom components ---------- */
.hero-eyebrow {{
  display: inline-flex; gap: 8px; align-items: center; padding: 6px 14px; border-radius: 999px;
  background: rgba(79,70,229,.18); color: #C7CBFF; font-size: .82rem; letter-spacing: .02em;
  border: 1px solid rgba(109,124,255,.35);
}}
.hero-title {{ font-size: 2.6rem; font-weight: 600; color: {TEXT}; margin: 14px 0 6px; line-height: 1.15; }}
.hero-sub {{ color: {MUTED}; font-size: 1.05rem; max-width: 760px; line-height: 1.6; }}
.notice {{
  display: flex; gap: 12px; align-items: flex-start; margin-top: 18px; padding: 14px 18px; border-radius: 16px;
  background: rgba(245,165,36,.08); border: 1px solid rgba(245,165,36,.28); color: #F8D58C; font-size: .93rem;
}}

.card {{
  background: {CARD}; border: 1px solid {BORDER}; border-radius: 28px; overflow: hidden; margin-bottom: 22px;
  box-shadow: 0 20px 50px rgba(0,0,0,.25);
}}
.card-head {{
  padding: 22px 28px; border-bottom: 1px solid {BORDER}; font-size: 1.45rem; font-weight: 600; color: {TEXT};
  display: flex; justify-content: space-between; align-items: center; gap: 12px;
}}
.card-body {{ padding: 22px 28px 26px; color: {TEXT}; font-size: 1.04rem; line-height: 1.75; }}
.card-body ul {{ margin: 0; padding-left: 1.1rem; }}
.card-body li {{ margin-bottom: 12px; }}
.u {{ text-decoration: underline; text-underline-offset: 4px; text-decoration-color: rgba(231,234,240,.55); }}
.hl {{ padding: 1px 6px; border-radius: 5px; text-decoration: underline; text-underline-offset: 4px; }}
.hl-red   {{ background: rgba(240,82,82,.22);  color: #FCA5A5; }}
.hl-amber {{ background: rgba(245,165,36,.20); color: #FCD34D; }}
.hl-green {{ background: rgba(34,197,94,.18);  color: #86EFAC; }}
.chip {{
  font-size: .8rem; font-weight: 500; padding: 5px 12px; border-radius: 999px; color: #C7CBFF;
  background: rgba(79,70,229,.18); border: 1px solid rgba(109,124,255,.3); white-space: nowrap;
}}

.prob {{ margin-top: 8px; }}
.prob-row {{ display: grid; grid-template-columns: 110px 1fr 56px; gap: 12px; align-items: center; margin: 10px 0; }}
.prob-name {{ color: {MUTED}; font-size: .95rem; }}
.prob-track {{ height: 10px; border-radius: 999px; background: rgba(255,255,255,.07); overflow: hidden; }}
.prob-fill {{ height: 100%; border-radius: 999px; }}
.prob-val {{ text-align: right; font-variant-numeric: tabular-nums; color: {TEXT}; font-size: .95rem; }}

.step {{ display: flex; gap: 22px; align-items: flex-start; padding: 6px 0 22px; }}
.step + .step {{ border-top: 1px solid {BORDER}; padding-top: 22px; }}
.tile {{
  position: relative; flex: 0 0 auto; width: 74px; height: 74px; border-radius: 14px; background: #1C2A44;
  display: flex; align-items: center; justify-content: center; color: #5AA2FF;
}}
.badge {{ position: absolute; top: -11px; right: -11px; width: 26px; height: 26px; }}
.step-title {{ font-size: 1.25rem; font-weight: 500; color: {TEXT}; margin-bottom: 4px; }}
.step-status {{ font-size: 1rem; margin-bottom: 4px; letter-spacing: .01em; }}
.step-reason {{ font-size: .95rem; color: {MUTED}; }}
.st-red {{ color: #F7A3A3; }} .st-amber {{ color: #F5C451; }} .st-green {{ color: #7EE2A8; }}
.foot {{ color: {MUTED}; font-size: .85rem; padding: 0 28px 22px; }}
.file-head {{ display: flex; align-items: center; gap: 12px; margin: 26px 0 14px; color: {TEXT}; font-size: 1.15rem; }}
</style>
"""

ICONS = {
    "lungs": '<path d="M12 3v8m0 0-2.6 1.6M12 11l2.6 1.6"/><path d="M9.4 8.2C6 8.4 3 13 3 17.4c0 2.1 1.3 3.1 3.1 3.1 2.6 0 4.4-1.7 4.4-4.6V10"/><path d="M14.6 8.2c3.4.2 6.4 4.8 6.4 9.2 0 2.1-1.3 3.1-3.1 3.1-2.6 0-4.4-1.7-4.4-4.6V10"/>',
    "flask": '<path d="M9 3h6M10 3v6l-5.2 9.1A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.9L14 9V3"/><path d="M7.6 15h8.8"/>',
    "scan": '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M12 8v8M9 10.5h6M9.5 14h5"/>',
    "pulse": '<polyline points="3 12 7 12 10 5 14 19 17 12 21 12"/>',
    "help": '<circle cx="12" cy="12" r="9"/><path d="M9.6 9.3a2.5 2.5 0 0 1 4.8.9c0 1.7-2.4 2.2-2.4 3.6M12 17h.01"/>',
}
BADGES = {
    "red": f'<svg viewBox="0 0 26 26"><rect x="5" y="5" width="16" height="16" rx="3" transform="rotate(45 13 13)" fill="{RED}"/><path d="M13 8.5v5.5" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><circle cx="13" cy="17.3" r="1.4" fill="#fff"/></svg>',
    "amber": f'<svg viewBox="0 0 26 26"><path d="M13 2.5 24.5 22.5H1.5Z" fill="{AMBER}" stroke="{AMBER}" stroke-width="2" stroke-linejoin="round"/><path d="M13 9.5v6" stroke="#1A1306" stroke-width="2.4" stroke-linecap="round"/><circle cx="13" cy="19" r="1.4" fill="#1A1306"/></svg>',
    "green": f'<svg viewBox="0 0 26 26"><circle cx="13" cy="13" r="11" fill="{GREEN}"/><path d="m8 13.4 3.2 3.2L18 9.8" fill="none" stroke="#06210F" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
}


def inject_css() -> None:
    st.html(CSS + _icon_css())


def esc(text: str) -> str:
    return html.escape(str(text))


def _uri(svg: str) -> str:
    return "url(\"data:image/svg+xml;utf8," + quote(svg) + "\")"


def _icon_svg(name: str, color: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def _icon_css() -> str:
    # Streamlit strips inline <svg> from HTML, so icons are CSS background images instead.
    xmlns = '<svg xmlns="http://www.w3.org/2000/svg" '
    rules = [f".ic-{n} {{ background-image: {_uri(_icon_svg(n, '#5AA2FF'))}; }}" for n in ICONS]
    rules.append(f".ic-help.amber {{ background-image: {_uri(_icon_svg('help', AMBER))}; }}")
    rules += [f".b-{lvl} {{ background-image: {_uri(svg.replace('<svg ', xmlns, 1))}; }}"
              for lvl, svg in BADGES.items()]
    base = ".ic, .badge { display: inline-block; flex: 0 0 auto; background-repeat: no-repeat; background-size: contain; }"
    return "<style>" + base + "".join(rules) + "</style>"


def icon(name: str, size: int = 38, extra: str = "") -> str:
    return f'<span class="ic ic-{name} {extra}" style="width:{size}px;height:{size}px"></span>'


def hero(eyebrow: str, title: str, subtitle: str, notice: str | None = None) -> None:
    note = (f'<div class="notice">{icon("help", 20, "amber")}<div>{notice}</div></div>' if notice else "")
    st.html(f'<div><span class="hero-eyebrow">{eyebrow}</span><div class="hero-title">{title}</div>'
            f'<div class="hero-sub">{subtitle}</div>{note}</div>')


def card(title: str, body_html: str, chip: str | None = None, foot: str | None = None) -> str:
    chip_html = f'<span class="chip">{chip}</span>' if chip else ""
    foot_html = f'<div class="foot">{foot}</div>' if foot else ""
    return (f'<div class="card"><div class="card-head"><span>{title}</span>{chip_html}</div>'
            f'<div class="card-body">{body_html}</div>{foot_html}</div>')


def prob_bars(names: list[str], probs) -> str:
    rows = "".join(
        f'<div class="prob-row"><span class="prob-name">{esc(n)}</span>'
        f'<div class="prob-track"><div class="prob-fill" style="width:{p * 100:.1f}%;background:{CLASS_COLORS[n]}"></div></div>'
        f'<span class="prob-val">{p:.0%}</span></div>'
        for n, p in zip(names, probs))
    return f'<div class="prob">{rows}</div>'


def step(icon_name: str, level: str, title: str, status: str, reason: str) -> str:
    return (f'<div class="step"><div class="tile">{icon(icon_name)}<span class="badge b-{level}"></span></div><div>'
            f'<div class="step-title">{title}</div><div class="step-status st-{level}">{status}</div>'
            f'<div class="step-reason">{reason}</div></div></div>')


def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Dark, transparent Plotly styling that matches the cards."""
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=CARD, plot_bgcolor=CARD,
        font=dict(family="Outfit, sans-serif", color=TEXT, size=13),
        title_font=dict(size=17), margin=dict(l=20, r=20, t=56, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        **({"height": height} if height else {}),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zerolinecolor="rgba(255,255,255,.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zerolinecolor="rgba(255,255,255,.1)")
    return fig
