"""Dashboard Streamlit: Seleksi Fitur dengan GA dan SA pada SVM-RBF (Sonar & HCC Survival).

Jalankan lokal:  streamlit run app.py
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ga_sa_svm as core

ROOT = Path(__file__).parent
HASIL, DATA = ROOT / "hasil", ROOT / "data"

# ---------------------------------------------------------------- palet: emerald bright, warm gold, coral red
EM, GOLD, CORAL = "#34d399", "#fbbf24", "#fb7185"
INK = "#0b1220"          # teks gelap di atas warna terang
MUTED = "#94a3b8"
METODE = ["M1 Random search", "M2 GA-SVM", "M3 SA-SVM"]
NAMA = {"M1 Random search": "SVM", "M2 GA-SVM": "GA-SVM", "M3 SA-SVM": "SA-SVM"}
WARNA = {"M1 Random search": EM, "M2 GA-SVM": GOLD, "M3 SA-SVM": CORAL}
IKON = {"M1 Random search": "📐", "M2 GA-SVM": "🧬", "M3 SA-SVM": "🔥"}
FONT = "Inter, 'Segoe UI', Roboto, sans-serif"
INFO_DS = {"Sonar": dict(judul="Sonar", lengkap="Connectionist Bench · Mines vs Rocks", ikon="🔊"),
           "HCC": dict(judul="HCC Survival", lengkap="Hepatocellular Carcinoma · Survival 1 tahun", ikon="🏥")}
TIP = {"cv": "Akurasi rata-rata 5-fold cross-validation pada data latih; inilah nilai fitness yang dimaksimalkan.",
       "eval": "Satu evaluasi = satu kandidat (fitur, C, γ) dinilai dengan 5-fold CV. Setiap run diberi jatah 200.",
       "run": "Setiap metode dijalankan 5 kali dengan bilangan acak berbeda (seed 0–4); angka yang ditampilkan "
              "adalah rata-ratanya."}

st.set_page_config(page_title="GA & SA Feature Selection · SVM-RBF", page_icon="🧬", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, label {font-family: 'Inter', 'Segoe UI', Roboto, sans-serif !important;}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(70% 45% at 12% 110%, rgba(52,211,153,.20) 0%, rgba(52,211,153,0) 70%),
    radial-gradient(60% 40% at 88% 112%, rgba(251,191,36,.14) 0%, rgba(251,191,36,0) 70%),
    radial-gradient(50% 35% at 50% 120%, rgba(251,113,133,.12) 0%, rgba(251,113,133,0) 70%),
    linear-gradient(180deg, #0a0f1c 0%, #0d1322 60%, #101626 100%);
  background-attachment: fixed;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: rgba(9,13,24,.92); border-right: 1px solid rgba(255,255,255,.06);}
.block-container {padding-top: 1.1rem; max-width: 1340px;}

/* header */
.hero {display:flex; justify-content:space-between; align-items:center; padding: 16px 22px; border-radius: 18px;
       background: linear-gradient(100deg, rgba(52,211,153,.16), rgba(251,191,36,.07) 55%, rgba(251,113,133,.10));
       border: 1px solid rgba(255,255,255,.08); margin-bottom: 12px;}
.hero h1 {font-size: 1.5rem; font-weight: 800; margin: 0; color: #fff; letter-spacing: -.01em;}
.hero p {margin: 3px 0 0 0; color: #b6c0d4; font-size: .9rem;}
.hero .dots span {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px;}
.badge {padding: 6px 13px; border-radius: 999px; background: rgba(52,211,153,.14); color: #6ee7b7;
        border: 1px solid rgba(52,211,153,.4); font-weight: 700; font-size: .85rem; white-space: nowrap;}

/* menu utama sebagai pill */
[data-testid="stMain"] [data-testid="stRadioGroup"], [data-testid="stSidebar"] [data-testid="stRadioGroup"] {gap: 8px; flex-wrap: wrap;}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div, [data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {
  background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.10); padding: 7px 15px;
  border-radius: 999px; transition: all .15s ease; cursor: pointer; margin: 0;}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div:hover, [data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:hover {
  background: rgba(52,211,153,.12); border-color: rgba(52,211,153,.5); transform: translateY(-1px);}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div[data-selected="true"], [data-testid="stSidebar"] [data-testid="stRadioGroup"] > div[data-selected="true"] {
  background: linear-gradient(90deg, #34d399, #10b981); border-color: #34d399; box-shadow: 0 6px 22px rgba(52,211,153,.30);}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div[data-selected="true"] p, [data-testid="stSidebar"] [data-testid="stRadioGroup"] > div[data-selected="true"] p {color: #052e22 !important; font-weight: 800;}
[data-testid="stMain"] [data-testid="stRadioOption"] > div > div:first-child, [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display: none;}
[data-testid="stMain"] [data-testid="stRadioGroup"] p, [data-testid="stSidebar"] [data-testid="stRadioGroup"] p {font-weight: 600; font-size: .9rem; white-space: nowrap;}

/* kartu */
.glass {background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.08); border-radius: 18px;
        padding: 16px 18px; height: 100%;}
[data-testid="stVerticalBlockBorderWrapper"] {background: rgba(255,255,255,.028); border-radius: 18px !important;
        border-color: rgba(255,255,255,.08) !important;}
.panel-title {font-weight: 700; color: #fff; font-size: 1rem; margin: 2px 0 8px 0; display:flex; gap:8px; align-items:center; flex-wrap: wrap;}
.panel-title:before {content: ""; width: 4px; height: 17px; border-radius: 2px; background: linear-gradient(180deg,#34d399,#10b981); display:inline-block;}
.muted {color: #94a3b8; font-size: .82rem;}
.chip {display:inline-flex; align-items:center; gap:5px; padding: 3px 10px; border-radius: 999px;
       background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.10); color: #dbe3f0; font-size: .78rem;
       margin: 2px 3px 2px 0; cursor: default; font-weight: 600;}
.chip.on {background: color-mix(in srgb, var(--w) 22%, transparent); border-color: var(--w); color: #fff;}
.chip.solid {background: var(--w); border-color: var(--w); color: #0b1220;}

/* KPI */
.kpi {display:flex; gap: 14px; align-items:center; min-height: 104px; position: relative; overflow: hidden;}
.kpi:after {content:""; position:absolute; right:-30px; top:-30px; width:110px; height:110px; border-radius:50%;
            background: radial-gradient(circle, color-mix(in srgb, var(--w) 30%, transparent), transparent 70%);}
.kpi .ico {width: 46px; height: 46px; border-radius: 14px; display:grid; place-items:center; font-size: 1.35rem;
           background: color-mix(in srgb, var(--w) 18%, transparent); border: 1px solid color-mix(in srgb, var(--w) 45%, transparent); flex: none;}
.kpi .lbl {color: #94a3b8; font-size: .72rem; text-transform: uppercase; letter-spacing: .07em; font-weight: 700;}
.kpi .val {color: #fff; font-size: 1.75rem; font-weight: 800; line-height: 1.15; font-variant-numeric: tabular-nums;}
.kpi .sub {color: var(--w); font-size: .82rem; font-weight: 700;}

/* kartu metode */
.mcard {position: relative; overflow: hidden; border: 1px solid color-mix(in srgb, var(--w) 35%, transparent);
        background: linear-gradient(160deg, color-mix(in srgb, var(--w) 13%, transparent), rgba(255,255,255,.02) 55%);}
.mcard .top {display:flex; justify-content:space-between; align-items:center;}
.mcard h3 {margin: 0; font-size: 1.15rem; color: #fff; font-weight: 800;}
.mcard .tag {font-size: .7rem; font-weight: 800; color: #0b1220; background: var(--w); padding: 2px 9px; border-radius: 999px;}
.rings {display:flex; justify-content:space-around; margin: 8px 0 4px 0;}
.ring {text-align:center;} .ring .rl {color:#9aa6bd; font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; margin-top:-2px;}
.fbar {height: 10px; border-radius: 999px; background: rgba(255,255,255,.07); overflow:hidden; margin: 6px 0 4px 0;}
.fbar > div {height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--w), color-mix(in srgb, var(--w) 60%, #fff));}
.frow {display:flex; justify-content:space-between; color:#c7d0e0; font-size:.82rem;}
.frow b {color:#fff;}

/* tabel kapsul */
.tbl {width: 100%; border-collapse: separate; border-spacing: 0 7px; font-size: .88rem;}
.tbl th {color: #8b97ad; font-size: .7rem; text-transform: uppercase; letter-spacing: .07em; font-weight: 700;
         text-align: left; padding: 0 12px;}
.tbl td {background: rgba(255,255,255,.045); padding: 9px 12px; color: #e5e9f2; font-variant-numeric: tabular-nums;
         border-top: 1px solid rgba(255,255,255,.05); border-bottom: 1px solid rgba(255,255,255,.05);}
.tbl td:first-child {border-radius: 12px 0 0 12px; border-left: 4px solid var(--w, #34d399);}
.tbl td:last-child {border-radius: 0 12px 12px 0; border-right: 1px solid rgba(255,255,255,.05);}
.tbl tr:hover td {background: rgba(255,255,255,.075);}
.mono {font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;}
.cell {min-width: 110px;}
.cell .v {font-weight: 700; color: #fff;}
.cell .pb {height: 6px; border-radius: 999px; background: rgba(255,255,255,.07); margin-top: 5px; overflow: hidden;}
.cell .pb > div {height: 100%; border-radius: 999px; background: linear-gradient(90deg, color-mix(in srgb, var(--w) 55%, transparent), var(--w));}
.delta {display:inline-block; font-size: .7rem; font-weight: 800; padding: 1px 7px; border-radius: 999px; margin-left: 6px;
        background: rgba(52,211,153,.14); color: #6ee7b7; border: 1px solid rgba(52,211,153,.35);}
.delta.zero {background: rgba(148,163,184,.10); color: #94a3b8; border-color: rgba(148,163,184,.25);}
.delta.neg {background: rgba(251,113,133,.14); color: #fda4af; border-color: rgba(251,113,133,.35);}
.pill {display:inline-block; padding: 1px 9px; border-radius: 999px; background: var(--w); color: #0b1220 !important;
       box-shadow: 0 0 0 3px color-mix(in srgb, var(--w) 25%, transparent), 0 4px 14px color-mix(in srgb, var(--w) 35%, transparent);}
.dot {display:inline-block; width: 10px; height: 10px; border-radius: 50%; background: var(--w); margin-right: 7px;
      box-shadow: 0 0 10px var(--w);}
.yes {color:#0b1220; background:#34d399; padding:1px 8px; border-radius:999px; font-weight:800; font-size:.75rem;}
.no {color:#fda4af; background:rgba(251,113,133,.12); border:1px dashed #fb7185; padding:1px 8px; border-radius:999px; font-weight:800; font-size:.75rem;}

/* judul metode */
.mhead {display:flex; align-items:center; gap: 12px; padding: 10px 16px; border-radius: 16px; margin: 4px 0 10px 0;
        background: linear-gradient(90deg, color-mix(in srgb, var(--w) 28%, transparent), rgba(255,255,255,.02));
        border: 1px solid color-mix(in srgb, var(--w) 45%, transparent);}
.mhead .em {font-size: 1.5rem;}
.mhead h2 {margin: 0; font-size: 1.25rem; color: #fff; font-weight: 800; line-height: 1.2;}
.mhead p {margin: 1px 0 0 0; color: #c9d2e3; font-size: .85rem;}

/* kutipan parameter */
.quote {position: relative; padding: 14px 16px 12px 52px; border-radius: 16px; margin: 2px 0 10px 0;
        background: linear-gradient(120deg, color-mix(in srgb, var(--w) 16%, transparent), rgba(255,255,255,.02));
        border: 1px solid color-mix(in srgb, var(--w) 35%, transparent);}
.quote .q {position:absolute; left: 12px; top: -6px; font-size: 4rem; line-height: 1; color: var(--w); font-family: Georgia, serif; opacity: .9;}
.quote .body {font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 1.15rem; color: #fff; font-weight: 700;}
.quote .body i {font-style: italic; color: var(--w); font-family: Georgia, serif; font-size: 1.3rem; margin-right: 4px;}
.quote .body .sep {color: rgba(255,255,255,.3); margin: 0 10px;}
.quote .foot {color: #9aa6bd; font-size: .78rem; margin-top: 4px; font-weight: 600;}

/* barcode fitur */
.barcode {display:flex; flex-wrap: wrap; gap: 3px; margin: 6px 0;}
.barcode span {width: 13px; height: 22px; border-radius: 4px; background: rgba(255,255,255,.07); cursor: default;}
.barcode span.on {background: color-mix(in srgb, var(--w) 70%, transparent);}
.barcode span.core {background: var(--w); box-shadow: 0 0 0 2px #fff inset;}
.legend span {display:inline-block; width: 11px; height: 11px; border-radius: 3px; margin: 0 4px 0 10px; vertical-align: -1px;}

/* insight */
.ins h4 {margin: 0 0 6px 0; color: #fff; font-size: .98rem; font-weight: 800;}
.big200 {font-size: 2.6rem; font-weight: 900; line-height: 1; background: linear-gradient(90deg,#34d399,#fbbf24,#fb7185);
         -webkit-background-clip: text; background-clip: text; color: transparent;}
.bullet {margin: 7px 0;}
.bullet .lab {display:flex; justify-content:space-between; color:#c7d0e0; font-size:.8rem;}
.bullet .lab b {color:#fff;}
.bullet .track {height: 9px; border-radius: 999px; background: rgba(255,255,255,.07); position: relative; margin-top: 3px;}
.bullet .track > div {height: 100%; border-radius: 999px; background: var(--w);}

/* langkah metodologi */
.step {display:flex; align-items:center; gap: 10px; font-weight: 800; color:#fff; font-size: 1.02rem; margin: 2px 0 8px 0;}
.step .num {width: 30px; height: 30px; border-radius: 50%; display:grid; place-items:center; font-size: .9rem;
            background: var(--w); color: #0b1220; box-shadow: 0 0 0 4px color-mix(in srgb, var(--w) 22%, transparent);}
.flow {display:flex; align-items:stretch; gap: 6px; flex-wrap: wrap;}
.flow .node {flex: 1 1 150px; background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.09); border-radius: 16px;
             padding: 12px; text-align: center;}
.flow .node .i {font-size: 1.6rem;} .flow .node b {display:block; color:#fff; margin: 4px 0 2px 0;}
.flow .node small {color:#9aa6bd;}
.flow .arr {display:grid; place-items:center; color:#34d399; font-size: 1.4rem; font-weight: 900;}
.bitbox {font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace; line-height: 1.9; word-break: break-all;}
.b {display:inline-block; width: 15px; text-align:center; margin: 1px; border-radius: 4px; font-size: 12px;}
.bf1 {background:#fbbf24; color:#0b1220;} .bf0 {background:rgba(255,255,255,.09); color:#cbd5e1;}
.bc {background:#34d399; color:#0b1220;} .bg {background:#7dd3fc; color:#0b1220;}
.bx {outline: 2px solid #fff;} .bm {background:#fb7185 !important; color:#0b1220 !important;}
.katex-display {padding: 10px 0 6px 0; overflow-x: auto; overflow-y: visible;}
.katex {font-size: 1.1em;}

/* sidebar */
.ds-card {border-radius: 18px; padding: 14px; background: linear-gradient(160deg, rgba(52,211,153,.14), rgba(255,255,255,.02));
          border: 1px solid rgba(52,211,153,.28);}
.ds-card h3 {margin: 6px 0 0 0; color:#fff; font-size: 1.1rem; font-weight: 800;}
.ds-card .sub {color:#9aa6bd; font-size: .76rem;}
.tiles {display:grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px;}
.tile {background: rgba(0,0,0,.22); border-radius: 14px; padding: 9px 10px; border: 1px solid rgba(255,255,255,.07);}
.tile .n {font-size: 1.6rem; font-weight: 900; color: #fff; line-height: 1.1;}
.tile .t {font-size: .72rem; color: #9aa6bd; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;}
.sbar {display:flex; height: 22px; border-radius: 999px; overflow: hidden; margin: 4px 0 2px 0; font-size: .72rem; font-weight: 800;}
.sbar div {display:grid; place-items:center; color:#0b1220;}
.sblab {display:flex; justify-content:space-between; font-size: .72rem; color:#9aa6bd; font-weight: 700; margin-top: 8px;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data dan hasil
@st.cache_data
def muat_hasil():
    H_ = dict(uji=pd.read_csv(HASIL / "hasil_uji_per_seed.csv"), cv=pd.read_csv(HASIL / "hasil_cv_per_seed.csv"),
              tuning=pd.read_csv(HASIL / "tuning_parameter.csv"), konv=pd.read_csv(HASIL / "konvergensi.csv"),
              akhir=pd.read_csv(HASIL / "model_akhir_cv_terbaik.csv"),
              jga=pd.read_csv(HASIL / "jejak_ga.csv"), jsa=pd.read_csv(HASIL / "jejak_sa.csv"),
              lanskap=pd.concat([pd.read_csv(HASIL / f"rs_lanskap_{d}.csv") for d in ["Sonar", "HCC"]]))
    H_["svm_eval"] = json.loads((HASIL / "evaluasi_svm.json").read_text())
    H_["restart"] = json.loads((HASIL / "jejak_sa_restart.json").read_text())
    return H_


@st.cache_resource
def muat_data(nama):
    return core.load_dataset(nama, DATA)


@st.cache_data(show_spinner="Menghitung ilustrasi…")
def cache_ilustrasi(nama, jenis, **kw):
    d = muat_data(nama)
    return {"rs": core.ilustrasi_rs, "ga": core.ilustrasi_ga, "sa": core.ilustrasi_sa}[jenis](d, **kw)


H = muat_hasil()
_uid = itertools.count()


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def hp_terbaik(ds):
    t = H["tuning"][(H["tuning"].dataset == ds) & H["tuning"].terpilih]
    return {m: dict(zip(g.parameter, g.value)) for m, g in t.groupby("method")}


def koma(x, f="{:.3f}"):
    return f.format(x).replace(".", "{,}")


def gaya(fig, h=360, legend=True):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color="#d7dde9", size=13), margin=dict(l=10, r=10, t=30, b=10),
                      hoverlabel=dict(font_family=FONT, bgcolor="#151c2f", bordercolor="rgba(255,255,255,.2)"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)")
                      if legend else None, showlegend=legend)
    ax = dict(gridcolor="rgba(255,255,255,.06)", zerolinecolor="rgba(255,255,255,.10)", linecolor="rgba(255,255,255,.12)")
    fig.update_xaxes(**ax)
    fig.update_yaxes(**ax)
    return fig


def panel(judul, *chips):
    extra = "".join(chips)
    html(f"<div class='panel-title'>{judul}{extra}</div>")


def chip(teks, tip="", w=None, kelas=""):
    st_ = f" style='--w:{w}'" if w else ""
    return f"<span class='chip {kelas}'{st_} title='{tip}'>{teks}</span>"


CH_RUN = chip("🎲 5 run", TIP["run"])
CH_EVAL = chip("🔁 200 evaluasi", TIP["eval"])
CH_CV = chip("📊 5-fold CV", TIP["cv"])


def mhead(m, sub=""):
    w = WARNA[m]
    html(f"<div class='mhead' style='--w:{w}'><span class='em'>{IKON[m]}</span><div><h2>{NAMA[m]}</h2>"
         f"<p>{sub}</p></div></div>")


def kpi(ico, lbl, val, sub, w=EM):
    return (f"<div class='glass kpi' style='--w:{w}'><div class='ico'>{ico}</div><div><div class='lbl'>{lbl}</div>"
            f"<div class='val'>{val}</div><div class='sub'>{sub}</div></div></div>")


def step(no, judul, w):
    html(f"<div class='step'><span class='num' style='--w:{w}'>{no}</span><span>{judul}</span></div>")


def ring(v, w, lbl, txt=None, size=86, lo=0.0):
    frac = float(np.clip((v - lo) / (1 - lo), 0, 1))
    c = 2 * np.pi * 32
    txt = txt or f"{v:.3f}"
    return (f"<div class='ring'><svg viewBox='0 0 84 84' width='{size}' height='{size}'>"
            f"<circle cx='42' cy='42' r='32' fill='none' stroke='rgba(255,255,255,.08)' stroke-width='9'/>"
            f"<circle cx='42' cy='42' r='32' fill='none' stroke='{w}' stroke-width='9' stroke-linecap='round' "
            f"stroke-dasharray='{frac * c:.1f} {c:.1f}' transform='rotate(-90 42 42)'/>"
            f"<text x='42' y='47.5' text-anchor='middle' font-size='14.5' font-weight='800' fill='#fff' "
            f"font-family='Inter, sans-serif'>{txt}</text></svg><div class='rl'>{lbl}</div></div>")


def spark(ys, w, W=130, Hh=36):
    ys = np.asarray(ys, float)
    y = ys[np.linspace(0, len(ys) - 1, 45).astype(int)]
    lo, hi = y.min(), y.max()
    hi = hi if hi > lo else lo + 1e-9
    xs = np.linspace(3, W - 6, len(y))
    yy = Hh - 4 - (y - lo) / (hi - lo) * (Hh - 10)
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, yy))
    gid = f"sg{next(_uid)}"
    return (f"<svg width='{W}' height='{Hh}' viewBox='0 0 {W} {Hh}'><defs><linearGradient id='{gid}' x1='0' y1='0' "
            f"x2='0' y2='1'><stop offset='0' stop-color='{w}' stop-opacity='.45'/><stop offset='1' stop-color='{w}' "
            f"stop-opacity='0'/></linearGradient></defs><path d='M{xs[0]:.1f},{Hh} L{pts.replace(' ', ' L')} "
            f"L{xs[-1]:.1f},{Hh} Z' fill='url(#{gid})'/><polyline points='{pts}' fill='none' stroke='{w}' "
            f"stroke-width='2.2' stroke-linejoin='round'/><circle cx='{xs[-1]:.1f}' cy='{yy[-1]:.1f}' r='3.6' "
            f"fill='{w}' stroke='#0b1220' stroke-width='1.5'/></svg>")


def puzzle_path(x, y, w, h, e, s=None):
    """Path SVG satu keping puzzle. e = (atas, kanan, bawah, kiri): 0 rata, +1 tonjolan keluar, -1 lekukan ke dalam."""
    s = s or min(w, h)
    n, r = 0.085 * s, 0.125 * s
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    d = f"M{x:.1f},{y:.1f}"
    for i in range(4):
        (x1, y1), (x2, y2) = corners[i], corners[(i + 1) % 4]
        t = e[i]
        if t:
            L = np.hypot(x2 - x1, y2 - y1)
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax_, ay_ = mx - ux * n, my - uy * n
            bx_, by_ = mx + ux * n, my + uy * n
            d += f" L{ax_:.1f},{ay_:.1f} A{r:.1f},{r:.1f} 0 1 {1 if t > 0 else 0} {bx_:.1f},{by_:.1f}"
        d += f" L{x2:.1f},{y2:.1f}"
    return d + " Z"


def cm_svg(r, d, w):
    """Confusion matrix sebagai 4 keping puzzle: benar = terang (warna metode), salah = gelap bergaris silang."""
    uid = next(_uid)
    z = [[int(r["TP"]), int(r["FN"])], [int(r["FP"]), int(r["TN"])]]
    lab = [["TP", "FN"], ["FP", "TN"]]
    tot = [sum(z[0]), sum(z[1])]
    W, left, top, g = 440, 30, 30, 12
    s = (W - left - g - 4) / 2
    Hh = top + 2 * s + g + 4
    edges = {(0, 0): (0, 1, 1, 0), (0, 1): (0, 0, -1, -1), (1, 0): (-1, 1, 0, 0), (1, 1): (1, 0, 0, -1)}
    out = [f"<svg viewBox='0 0 {W} {Hh:.0f}' width='100%' style='display:block' font-family='Inter, sans-serif'>",
           f"<defs><pattern id='x{uid}' width='11' height='11' patternUnits='userSpaceOnUse'>"
           f"<path d='M0,0 L11,11 M11,0 L0,11' stroke='{w}' stroke-opacity='.38' stroke-width='1.3'/></pattern>"
           f"<filter id='f{uid}' x='-20%' y='-20%' width='140%' height='140%'><feDropShadow dx='0' dy='4' "
           f"stdDeviation='6' flood-color='{w}' flood-opacity='.35'/></filter></defs>"]
    for j, t in enumerate([f"Prediksi {d['pos']}", f"Prediksi {d['neg']}"]):
        out.append(f"<text x='{left + s / 2 + j * (s + g):.1f}' y='21' text-anchor='middle' fill='#c3cbdb' "
                   f"font-size='18' font-weight='800'>{t}</text>")
    for i, t in enumerate([f"Aktual {d['pos']}", f"Aktual {d['neg']}"]):
        cy = top + s / 2 + i * (s + g)
        out.append(f"<text x='15' y='{cy:.1f}' text-anchor='middle' fill='#c3cbdb' font-size='18' font-weight='800' "
                   f"transform='rotate(-90 15 {cy:.1f})'>{t}</text>")
    for i in range(2):
        for j in range(2):
            x0, y0 = left + j * (s + g), top + i * (s + g)
            p = puzzle_path(x0, y0, s, s, edges[(i, j)])
            benar = i == j
            pct = z[i][j] / tot[i] if tot[i] else 0
            cx, cy = x0 + s / 2, y0 + s / 2
            if benar:
                out.append(f"<path d='{p}' fill='{w}' filter='url(#f{uid})'/>")
                fg, sub = INK, "benar"
            else:
                out.append(f"<path d='{p}' fill='#141b2c'/><path d='{p}' fill='url(#x{uid})' stroke='{w}' "
                           f"stroke-width='2.4' stroke-dasharray='8 5'/>")
                fg, sub = "#ffffff", "salah"
            out.append(f"<text x='{cx:.1f}' y='{cy - 2:.1f}' text-anchor='middle' fill='{fg}' font-size='58' "
                       f"font-weight='900'>{z[i][j]}</text>")
            out.append(f"<text x='{cx:.1f}' y='{cy + 26:.1f}' text-anchor='middle' fill='{fg}' font-size='17' "
                       f"font-weight='800' opacity='.9'>{lab[i][j]} · {sub}</text><text x='{cx:.1f}' y='{cy + 46:.1f}' "
                       f"text-anchor='middle' fill='{fg}' font-size='16' font-weight='700' opacity='.75'>{pct:.0%} dari baris</text>")
    out.append("</svg>")
    return "".join(out)


def puzzle_row(items, w, H_=118):
    """Nilai parameter terbaik sebagai keping puzzle yang saling mengunci (kiri ke kanan)."""
    n = len(items)
    pw, g = (150 if n < 3 else 128), 8
    W = n * pw + (n - 1) * g + 40
    out = [f"<svg viewBox='0 0 {W} {H_ + 16}' width='100%' style='display:block;max-width:{W}px' "
           f"font-family='Inter, sans-serif'>"]
    for i, (lbl, val) in enumerate(items):
        x0 = 4 + i * (pw + g)
        e = (0, 1 if i < n - 1 else 0, 0, -1 if i > 0 else 0)
        op = [1, .82, .66][i % 3]
        out.append(f"<path d='{puzzle_path(x0, 8, pw, H_, e, s=H_)}' fill='{w}' fill-opacity='{op}' "
                   f"stroke='rgba(255,255,255,.35)' stroke-width='1.2'/>")
        out.append(f"<text x='{x0 + pw / 2:.1f}' y='{8 + H_ * .30:.1f}' text-anchor='middle' fill='{INK}' "
                   f"font-size='19' font-weight='800' opacity='.7'>{lbl}</text>")
        out.append(f"<text x='{x0 + pw / 2:.1f}' y='{8 + H_ * .82:.1f}' text-anchor='middle' fill='{INK}' "
                   f"font-size='{min(30 if n < 3 else 27, pw * 1.55 / max(len(val), 1)):.0f}' font-weight='900'>{val}</text>")
    out.append("</svg>")
    return "".join(out)


def barcode(names, mask, inti, w):
    sel = set(np.array(names)[mask])
    cells = []
    for nm in names:
        k = "core" if nm in inti else ("on" if nm in sel else "")
        tip = nm + (" · fitur inti" if nm in inti else (" · dipilih" if nm in sel else " · tidak dipilih"))
        cells.append(f"<span class='{k}' title='{tip}'></span>")
    return f"<div class='barcode' style='--w:{w}'>{''.join(cells)}</div>"


def tabel(cols, rows, w=EM, row_w=None):
    th = "".join(f"<th>{c}</th>" for c in cols)
    tr = "".join(f"<tr style='--w:{row_w[i] if row_w else w}'>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>"
                 for i, r in enumerate(rows))
    return f"<table class='tbl'><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def fitur_inti(cvr, m, batas=4):
    sub = cvr[cvr.metode == m].fitur.str.split(";")
    cnt = pd.Series([f for fs in sub for f in fs]).value_counts()
    return cnt[cnt >= batas]


def logticks(lo, hi):
    v = [10.0 ** k for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)]
    return dict(tickvals=np.log10(v), ticktext=[f"{x:g}" for x in v])


def bullet(lbl, v, w, lo=0.5, tip=""):
    frac = float(np.clip((v - lo) / (1 - lo), 0, 1)) * 100
    return (f"<div class='bullet' title='{tip}'><div class='lab'><span>{lbl}</span><b>{v:.3f}</b></div>"
            f"<div class='track'><div style='width:{frac:.1f}%;--w:{w};background:{w}'></div></div></div>")


def dotgrid(kind, w):
    """200 evaluasi sebagai 200 titik (10 baris x 20 kolom)."""
    out = ["<svg viewBox='0 0 206 106' width='100%' style='max-width:230px;display:block'>"]
    for k in range(200):
        col, row = k // 10, k % 10
        if kind == "rs":
            op = .85
        elif kind == "ga":
            op = .95 if (k // 20) % 2 == 0 else .45      # tiap 2 kolom = 1 generasi (20 kromosom)
        else:
            op = 1 if k < 10 else .35 + .5 * ((k - 10) % 40) / 40
        out.append(f"<circle cx='{4 + col * 10.1:.1f}' cy='{4 + row * 10.1:.1f}' r='3.6' fill='{w}' "
                   f"fill-opacity='{op:.2f}'/>")
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- sidebar
def svg_dataset(ds):
    if ds == "Sonar":
        arcs = "".join(f"<path d='M20,40 m{r},-{r} a{r * 1.41:.1f},{r * 1.41:.1f} 0 0 1 0,{2 * r}' fill='none' "
                       f"stroke='{EM}' stroke-opacity='{1 - i * .2:.2f}' stroke-width='3' stroke-linecap='round'/>"
                       for i, r in enumerate([10, 20, 30, 40]))
        return (f"<svg viewBox='0 0 120 80' width='100%' height='64'>{arcs}<circle cx='20' cy='40' r='6' fill='{EM}'/>"
                f"<rect x='92' y='30' width='18' height='18' rx='4' fill='{GOLD}' transform='rotate(20 101 39)'/></svg>")
    pts = "0,44 22,44 30,44 36,24 44,62 52,14 60,52 66,44 120,44"
    return (f"<svg viewBox='0 0 120 80' width='100%' height='64'><polyline points='{pts}' fill='none' stroke='{EM}' "
            f"stroke-width='3.2' stroke-linejoin='round' stroke-linecap='round'/>"
            f"<path d='M96,24 c-6,-9 -18,-2 -10,8 l10,10 l10,-10 c8,-10 -4,-17 -10,-8z' fill='{CORAL}'/></svg>")


with st.sidebar:
    html("<div style='font-weight:900;font-size:1.05rem;color:#fff;margin-bottom:6px'>🧬 GA · SA · SVM-RBF</div>")
    ds = st.radio("Dataset", ["Sonar", "HCC"], horizontal=True, label_visibility="collapsed",
                  format_func=lambda x: f"{INFO_DS[x]['ikon']} {INFO_DS[x]['judul']}")
    D = muat_data(ds)
    n_tot, n_pos = len(D["y"]), int(D["y"].sum())
    n_tr, n_te = len(D["ytr"]), len(D["yte"])
    html(f"<div class='ds-card'>{svg_dataset(ds)}<h3>{INFO_DS[ds]['judul']}</h3>"
         f"<div class='sub'>{INFO_DS[ds]['lengkap']} · UCI</div>"
         f"<div class='tiles'><div class='tile' title='Jumlah baris data'><div class='n'>{n_tot}</div>"
         f"<div class='t'>🧾 sampel</div></div><div class='tile' title='Jumlah atribut kandidat untuk diseleksi'>"
         f"<div class='n'>{D['n_feat']}</div><div class='t'>🧩 fitur</div></div></div>"
         f"<div class='sblab'><span>Kelas</span><span>{D['pos']} · {D['neg']}</span></div>"
         f"<div class='sbar'><div style='width:{n_pos / n_tot * 100:.1f}%;background:{CORAL}' title='{D['pos']}'>"
         f"{n_pos}</div><div style='width:{(1 - n_pos / n_tot) * 100:.1f}%;background:#cbd5e1' title='{D['neg']}'>"
         f"{n_tot - n_pos}</div></div>"
         f"<div class='sblab'><span>Pembagian data</span><span>80 : 20</span></div>"
         f"<div class='sbar'><div style='width:{n_tr / n_tot * 100:.1f}%;background:{EM}' title='Data latih (untuk CV)'>"
         f"latih {n_tr}</div><div style='width:{n_te / n_tot * 100:.1f}%;background:{GOLD}' "
         f"title='Data uji, dipakai sekali di akhir'>uji {n_te}</div></div></div>")
    html(f"<div style='margin:12px 0 4px 0'>{CH_CV}{CH_EVAL}{CH_RUN}</div>")
    pilih = st.multiselect("Metode", METODE, default=METODE, format_func=lambda m: f"{IKON[m]} {NAMA[m]}")
    pilih = [m for m in METODE if m in pilih] or METODE

uji = H["uji"][H["uji"].dataset == ds]
cvr = H["cv"][H["cv"].dataset == ds]
akhir = H["akhir"][H["akhir"].dataset == ds].set_index("metode")
HP = hp_terbaik(ds)

html(f"<div class='hero'><div><h1>Feature Selection dengan GA &amp; SA pada SVM-RBF</h1>"
     f"<p><span class='dots'><span style='background:{EM}'></span><span style='background:{GOLD}'></span>"
     f"<span style='background:{CORAL}'></span></span> SVM · GA-SVM · SA-SVM — fitur dan (C, γ) dicari bersamaan</p>"
     f"</div><span class='badge'>{INFO_DS[ds]['ikon']} {INFO_DS[ds]['judul']}</span></div>")

MENU = ["🏠 Overview", "📈 Convergence", "🎯 Model Evaluation", "🎛️ Hyperparameter Tuning", "▶️ Simulation",
        "📚 Methodology"]
halaman = st.radio("Menu", MENU, horizontal=True, label_visibility="collapsed", key="menu")
st.write("")

agg = uji.groupby("metode").agg(F_cv=("F_cv", "mean"), F_cv_sd=("F_cv", "std"), k=("n_fitur", "mean"),
                                red=("reduksi_pct", "mean"), acc=("akurasi", "mean"), acc_sd=("akurasi", "std"),
                                f1=("F1", "mean"), rec=("recall", "mean"), prec=("precision", "mean"),
                                t=("waktu_s", "mean")).reindex(METODE)

# ================================================================ OVERVIEW
if halaman == MENU[0]:
    a = agg.loc[pilih]
    bcv, bacc, bred = a.F_cv.idxmax(), a.acc.idxmax(), a.red.idxmax()
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("🏋️", "Akurasi CV tertinggi", f"{a.F_cv.max():.3f}", f"{IKON[bcv]} {NAMA[bcv]}", WARNA[bcv]),
                unsafe_allow_html=True)
    k2.markdown(kpi("🧪", "Akurasi uji tertinggi", f"{a.acc.max():.3f}", f"{IKON[bacc]} {NAMA[bacc]}", WARNA[bacc]),
                unsafe_allow_html=True)
    k3.markdown(kpi("✂️", "Reduksi fitur terbesar", f"{a.red.max():.0f}%",
                    f"{NAMA[bred]} · {a.loc[bred, 'k']:.1f} dari {D['n_feat']}", WARNA[bred]), unsafe_allow_html=True)
    k4.markdown(kpi("🧭", "Protokol", "5 × 200", "run × evaluasi per metode", "#e2e8f0"), unsafe_allow_html=True)
    st.write("")

    cols = st.columns(len(pilih))
    for c, m in zip(cols, pilih):
        r, w = agg.loc[m], WARNA[m]
        c.markdown(
            f"<div class='glass mcard' style='--w:{w}'><div class='top'><h3>{IKON[m]} {NAMA[m]}</h3>"
            f"<span class='tag'>{'semua fitur' if m == METODE[0] else 'seleksi fitur'}</span></div>"
            f"<div class='rings'>{ring(r.F_cv, w, 'Akurasi CV', lo=.5)}{ring(r.acc, w, 'Akurasi uji', lo=.5)}"
            f"{ring(r.f1, w, 'F1 uji', lo=.5)}</div>"
            f"<div class='frow'><span>🧩 Fitur dipakai</span><span><b>{r.k:.1f}</b> / {D['n_feat']}</span></div>"
            f"<div class='fbar'><div style='width:{r.k / D['n_feat'] * 100:.1f}%'></div></div>"
            f"<div style='margin-top:8px'>{chip(f'recall <b>{r.rec:.3f}</b>')}{chip(f'precision <b>{r.prec:.3f}</b>')}"
            f"{chip(f'⏱ {r.t:.1f} s/run')}</div></div>", unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns([1, 1])
    with c1, st.container(border=True):
        panel("Akurasi CV (latih) vs akurasi uji", CH_RUN, chip("● CV latih"), chip("◆ uji"))
        fig = go.Figure()
        ys = [NAMA[m] for m in pilih][::-1]
        for m in pilih[::-1]:
            fig.add_trace(go.Scatter(x=[agg.loc[m, "F_cv"], agg.loc[m, "acc"]], y=[NAMA[m]] * 2, mode="lines",
                                     line=dict(color=rgba(WARNA[m], .55), width=5), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[agg.loc[m, "F_cv"] for m in pilih[::-1]], y=ys, mode="markers+text",
                                 name="● Akurasi CV (latih)", text=[f"{agg.loc[m, 'F_cv']:.3f}" for m in pilih[::-1]],
                                 textposition="top center", textfont=dict(color="#cbd5e1", size=12),
                                 marker=dict(size=18, color=[WARNA[m] for m in pilih[::-1]],
                                             line=dict(color="#0b1220", width=2)),
                                 hovertemplate="%{y} · CV %{x:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[agg.loc[m, "acc"] for m in pilih[::-1]], y=ys, mode="markers+text",
                                 name="◆ Akurasi uji", text=[f"{agg.loc[m, 'acc']:.3f}" for m in pilih[::-1]],
                                 textposition="bottom center", textfont=dict(color="#fff", size=12),
                                 marker=dict(size=17, symbol="diamond", color="#0b1220",
                                             line=dict(color=[WARNA[m] for m in pilih[::-1]], width=3)),
                                 hovertemplate="%{y} · uji %{x:.3f}<extra></extra>"))
        lo_ = min(a.F_cv.min(), a.acc.min())
        hi_ = max(a.F_cv.max(), a.acc.max())
        gaya(fig, 330, legend=False)
        fig.update_layout(xaxis=dict(range=[lo_ - .04, hi_ + .04], title="Akurasi"),
                          yaxis=dict(showgrid=False, tickfont=dict(size=14, color="#fff")), margin=dict(b=45))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2, st.container(border=True):
        panel("Trade-off akurasi CV vs jumlah fitur", chip("tiap titik = 1 run"))
        fig = go.Figure()
        for m in pilih:
            s_ = uji[uji.metode == m]
            fig.add_trace(go.Scatter(x=s_.n_fitur, y=s_.F_cv, mode="markers", name=NAMA[m],
                                     marker=dict(size=15, color=WARNA[m], opacity=.9,
                                                 symbol={0: "circle", 1: "hexagon", 2: "star"}[METODE.index(m)],
                                                 line=dict(color="#0b1220", width=1.5)),
                                     customdata=np.c_[s_.seed + 1, s_.akurasi],
                                     hovertemplate=NAMA[m] + " run %{customdata[0]}<br>fitur %{x}<br>akurasi CV %{y:.3f}"
                                                   "<br>akurasi uji %{customdata[1]:.3f}<extra></extra>"))
        gaya(fig, 330)
        fig.add_annotation(x=2, y=a.F_cv.max() + .01, text="◤ ideal: akurat & ringkas", showarrow=False,
                           xanchor="left", font=dict(color=MUTED, size=11))
        fig.update_layout(margin=dict(b=45), xaxis=dict(title="Jumlah fitur terpilih", range=[0, D["n_feat"] + 3]),
                          yaxis_title="Akurasi CV")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # ---- insight SVM: arti 200, plafon SVM, dan kenapa CV ≠ uji
    if METODE[0] in pilih:
        ev = H["svm_eval"][ds]
        i1, i2, i3 = st.columns([1, 1.1, 1.2])
        with i1:
            html(f"<div class='glass ins'><h4>🎯 Arti angka 200</h4><div style='display:flex;gap:12px;align-items:center'>"
                 f"<div class='big200'>200</div><div class='muted'>kandidat dinilai per run, jatah sama untuk ketiga "
                 f"metode</div></div>"
                 + "".join(f"<div style='display:flex;align-items:center;gap:10px;margin-top:8px'>"
                           f"<div style='width:120px'>{dotgrid(kd, WARNA[m])}</div><div style='font-size:.8rem;color:#c7d0e0'>"
                           f"<b style='color:{WARNA[m]}'>{NAMA[m]}</b><br>{ket}</div></div>"
                           for m, kd, ket in [(METODE[0], "rs", "200 pasangan (C, γ) acak"),
                                              (METODE[1], "ga", "10 generasi × 20 kromosom"),
                                              (METODE[2], "sa", "10 titik awal + 190 langkah")])
                 + "</div>")
        with i2:
            rsm = agg.loc[METODE[0], "F_cv"]
            d_grid, pct_buruk = ev["grid_best"] - rsm, ev["frac_buruk"] * 100
            html(f"<div class='glass ins'><h4>📐 SVM semua fitur sudah di batas atasnya</h4>"
                 + bullet("SVM bawaan · C = 1, γ = 1/n", ev["default"], "#64748b",
                          tip="Tanpa tuning (setelan bawaan scikit-learn)")
                 + bullet(f"Grid rapat 30 × 30 · 900 titik", ev["grid_best"], rgba(EM, .7),
                          tip="Cek ulang: grid jauh lebih rapat di rentang C dan γ yang sama")
                 + bullet("Random search · 200 titik", rsm, EM, tip="Rata-rata 5 run")
                 + f"<div style='margin-top:10px'>{chip(f'Δ grid − random search = {d_grid:+.3f}', w=EM, kelas='on')}"
                 f"{chip(f'{pct_buruk:.0f}% titik grid &lt; 0,6', 'Banyak kombinasi (C, γ) menghasilkan model buruk, jadi pencarian tetap perlu')}"
                 f"</div><div class='muted' style='margin-top:6px'>Menambah titik tidak menaikkan akurasi lagi: "
                 f"yang membatasi adalah fitur yang berderau, bukan C dan γ.</div></div>")
        with i3:
            with st.container(border=True):
                panel("📉 Dari CV ke data uji")
                fig = go.Figure()
                for m in pilih:
                    fig.add_trace(go.Scatter(x=["CV (latih)", "Uji"], y=[agg.loc[m, "F_cv"], agg.loc[m, "acc"]],
                                             mode="lines+markers", name=NAMA[m], line=dict(color=WARNA[m], width=3),
                                             marker=dict(size=10, line=dict(color="#0b1220", width=1.5)),
                                             hovertemplate=NAMA[m] + " %{x}: %{y:.3f}<extra></extra>"))
                gaya(fig, 170, legend=False)
                fig.update_layout(margin=dict(t=6, b=6, l=6, r=6))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                badges = ""
                for m in pilih:
                    dlt = agg.loc[m, "acc"] - agg.loc[m, "F_cv"]
                    badges += (f"<span class='chip on' style='--w:{WARNA[m]}'>{NAMA[m]} "
                               f"{'↑' if dlt >= 0 else '↓'} {dlt:+.3f}</span>")
                html(badges + "<br>" + chip(f"1 sampel uji = {100 / n_te:.1f} poin akurasi",
                                            f"Data uji hanya {n_te} sampel")
                     + chip("GA/SA: CV sedikit optimistis",
                            "GA dan SA memilih yang terbaik dari 200 subset fitur berdasarkan CV, sehingga nilai CV "
                            "terbaiknya cenderung lebih tinggi daripada kinerja di data baru"))

# ================================================================ CONVERGENCE
elif halaman == MENU[1]:
    k = H["konv"][H["konv"].dataset == ds]
    P = {m: k[k.metode == m].pivot(index="seed", columns="evaluasi", values="F_terbaik") for m in METODE}
    cols = st.columns(len(pilih))
    for c, m in zip(cols, pilih):
        A = P[m].to_numpy()
        c.markdown(kpi(IKON[m], f"{NAMA[m]} · akurasi CV akhir", f"{A[:, -1].mean():.3f}",
                       f"rentang {A[:, -1].min():.3f} – {A[:, -1].max():.3f}", WARNA[m]), unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        a_, b_, c_ = st.columns([3, 1.1, 1.1])
        with a_:
            panel("Akurasi CV terbaik sejauh ini", CH_RUN)
        tampil_pita = b_.toggle("Pita min–maks", value=False)
        tampil_seed = c_.toggle("Garis tiap run", value=False)
        fig = go.Figure()
        akhir_y = {}
        for m in pilih:
            A = P[m].to_numpy()
            x = np.arange(1, A.shape[1] + 1)
            mu, lo, hi = A.mean(0), A.min(0), A.max(0)
            if tampil_pita:
                fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                                         fillcolor=rgba(WARNA[m], .13), line=dict(width=0), hoverinfo="skip",
                                         showlegend=False))
            if tampil_seed:
                for s, row in P[m].iterrows():
                    fig.add_trace(go.Scatter(x=x, y=row.values, line=dict(color=rgba(WARNA[m], .45), width=1),
                                             showlegend=False,
                                             hovertemplate=f"{NAMA[m]} run {s + 1}: %{{y:.4f}}<extra></extra>"))
            fig.add_trace(go.Scatter(x=x, y=mu, name=NAMA[m], line=dict(color=WARNA[m], width=3.2, shape="hv"),
                                     hovertemplate=f"{NAMA[m]}: %{{y:.4f}}<extra></extra>"))
            akhir_y[m] = mu[-1]
        urut = sorted(akhir_y, key=akhir_y.get)
        posisi, last = {}, None
        for m in urut:
            y = akhir_y[m] if last is None else max(akhir_y[m], last + 0.022)
            posisi[m] = last = y
        for m in urut:
            fig.add_annotation(x=200, y=posisi[m], text=f"<b>{akhir_y[m]:.3f}</b>", showarrow=False, xanchor="left",
                               xshift=6, font=dict(color=WARNA[m], size=13))
        gaya(fig, 450)
        fig.update_layout(hovermode="x unified", margin=dict(t=40, b=55),
                          xaxis=dict(title=dict(text="Jumlah evaluasi fitness", standoff=12), range=[0, 218]),
                          yaxis_title="Akurasi CV terbaik sejauh ini")
        st.plotly_chart(fig, width="stretch")

    with st.container(border=True):
        titik = [25, 50, 100, 200]
        panel("Akurasi CV terbaik di titik evaluasi", CH_RUN,
              chip("kapsul = tertinggi di kolom"), chip("+Δ = naik dari kolom sebelumnya"))
        V = {m: [P[m].to_numpy()[:, e - 1].mean() for e in titik] for m in pilih}
        allv = np.array(list(V.values()))
        lo_, hi_ = allv.min() - .03, allv.max()
        cmax = allv.max(0)
        rows, roww = [], []
        for m in pilih:
            w = WARNA[m]
            cells = [f"<span class='dot' style='--w:{w}'></span><b style='color:#fff'>{IKON[m]} {NAMA[m]}</b>"]
            for j, v in enumerate(V[m]):
                vt = f"{v:.3f}"
                vt = f"<span class='pill' style='--w:{w}'>{vt}</span>" if np.isclose(v, cmax[j]) else vt
                if j:
                    dv = v - V[m][j - 1]
                    badge = (f"<span class='delta {'zero' if abs(dv) < 5e-4 else ''}'>"
                             f"{'+' if dv >= 0 else ''}{dv:.3f}</span>")
                else:
                    badge = ""
                frac = (v - lo_) / (hi_ - lo_) * 100
                cells.append(f"<div class='cell' style='--w:{w}'><span class='v mono'>{vt}</span>{badge}"
                             f"<div class='pb'><div style='width:{frac:.0f}%'></div></div></div>")
            cells.append(spark(P[m].to_numpy().mean(0), w))
            rows.append(cells)
            roww.append(w)
        html(tabel(["Metode"] + [f"Evaluasi {e}" for e in titik] + ["Tren 1 → 200"], rows, row_w=roww))

# ================================================================ MODEL EVALUATION
elif halaman == MENU[2]:
    html(f"<div style='margin-bottom:8px'>{chip('🏅 model = run dengan akurasi CV tertinggi')}"
         f"{chip('🔁 dilatih ulang di seluruh data latih')}{chip(f'🧪 diuji sekali di {n_te} sampel uji')}</div>")
    cols = st.columns(len(pilih))
    for c, m in zip(cols, pilih):
        r = akhir.loc[m]
        rc = cvr[(cvr.metode == m) & (cvr.seed == r.seed)].iloc[0]
        w = WARNA[m]
        with c:
            mhead(m, "semua fitur" if m == METODE[0] else "seleksi fitur + (C, γ)")
            html(f"<div class='quote' style='--w:{w}'><span class='q'>“</span><div class='body'><i>C</i>= "
                 f"{rc.C:.4g}<span class='sep'>·</span><i>γ</i>= {rc.gamma:.4g}</div>"
                 f"<div class='foot'>— run {int(r.seed) + 1} · {int(r.n_fitur)} fitur · akurasi CV {r.F_cv:.3f}</div></div>")
            with st.container(border=True):
                panel("Confusion matrix · data uji")
                html(cm_svg(r, D, w))
                html(f"<div class='rings' style='margin-top:10px'>{ring(r.akurasi, w, 'Akurasi', size=74)}"
                     f"{ring(r.precision, w, 'Precision', size=74)}{ring(r.recall, w, 'Recall', size=74)}"
                     f"{ring(r.F1, w, 'F1', size=74)}</div>")
            with st.container(border=True):
                mask = np.isin(D["names"], rc.fitur.split(";"))
                inti = set(fitur_inti(cvr, m).index) if m != METODE[0] else set()
                panel(f"🧩 Fitur: {int(r.n_fitur)} / {D['n_feat']}")
                html(barcode(D["names"], mask, inti, w))
                if m == METODE[0]:
                    html(f"<div class='muted'>semua fitur dipakai</div>")
                else:
                    html(f"<div class='muted legend'>arahkan kursor ke kotak untuk nama fitur"
                         f"<span style='background:{w};box-shadow:0 0 0 2px #fff inset'></span>inti (≥ 4 dari 5 run)"
                         f"<span style='background:{rgba(w, .7)}'></span>dipilih"
                         f"<span style='background:rgba(255,255,255,.07)'></span>tidak</div>")
    if all(m in pilih for m in METODE[1:]):
        sama = sorted(set(fitur_inti(cvr, METODE[1]).index) & set(fitur_inti(cvr, METODE[2]).index))
        with st.container(border=True):
            panel("🤝 Fitur inti yang dipilih GA-SVM dan SA-SVM sekaligus", chip(f"{len(sama)} fitur"))
            html("".join(f"<span class='chip solid' style='--w:linear-gradient(90deg,{GOLD},{CORAL});"
                         f"background:linear-gradient(90deg,{GOLD},{CORAL})'>{f}</span>" for f in sama) or "–")

# ================================================================ HYPERPARAMETER TUNING
elif halaman == MENU[3]:
    cvagg = cvr.groupby("metode").F_cv.agg(["mean", "std"])
    tun = H["tuning"][H["tuning"].dataset == ds]
    nama_p = {"Pc": ("Pc", "peluang crossover"), "Pm": ("Pm", "peluang mutasi per bit"),
              "T0": ("T₀", "suhu awal"), "alpha": ("α", "laju pendinginan"), "step": ("langkah", "geser log₁₀C / log₁₀γ")}
    html(f"<div style='margin-bottom:6px'>{chip('🔬 tuning satu-per-satu: parameter lain di nilai bawaan')}"
         f"{chip('🎲 5 run tuning terpisah (seed 100–104)', 'Run tuning memakai seed berbeda dari run final')}"
         f"{chip('🏆 nilai terpilih = akurasi CV rata-rata tertinggi')}</div>")

    def fig_lolli(t, w, judul):
        t = t.sort_values("value")
        x = [f"{v:g}" for v in t.value]
        lo = t.F_mean.min() - .025
        best = t.terpilih.to_numpy()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=x, y=t.F_mean - lo, base=lo, width=.05, marker_color=[w if b else rgba(w, .35)
                                                                                       for b in best],
                             hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=t.F_mean, mode="markers+text", text=[f"{v:.3f}" for v in t.F_mean],
                                 textposition="top center",
                                 textfont=dict(color=["#fff" if b else MUTED for b in best], size=12),
                                 marker=dict(size=[22 if b else 13 for b in best],
                                             color=[w if b else "#0b1220" for b in best],
                                             line=dict(color=w, width=2.5),
                                             symbol=["star" if b else "circle" for b in best]),
                                 customdata=np.c_[t.F_sd, t.k_mean],
                                 hovertemplate="%{x}: akurasi CV %{y:.4f} (sd %{customdata[0]:.4f})<br>"
                                               "rata-rata %{customdata[1]:.1f} fitur<extra></extra>"))
        gaya(fig, 250, legend=False)
        fig.update_layout(title=dict(text=judul, font=dict(size=13, color="#cbd5e1"), x=0, y=.97),
                          margin=dict(t=36, b=30), bargap=.5,
                          yaxis=dict(range=[lo, t.F_mean.max() + .02], title="Akurasi CV", tickformat=".2f"),
                          xaxis=dict(type="category", showgrid=False))
        return fig

    for i, m in enumerate(pilih):
        w = WARNA[m]
        sd_, kf = cvagg.loc[m, "std"], agg.loc[m, "k"]
        if i:
            st.write("")
        if m == METODE[0]:
            best_svm = cvr[(cvr.metode == m) & (cvr.seed == akhir.loc[m, "seed"])].iloc[0]
            mhead(m, "random search: 200 pasangan (C, γ) log-uniform per run")
            a, b = st.columns([2.2, 1])
            with a, st.container(border=True):
                panel("Lanskap akurasi CV di ruang (C, γ)", chip("run 1 · 200 titik"),
                      chip("★ terbaik", w=w, kelas="on"), chip("◆ terbaik tiap run"))
                L = H["lanskap"][H["lanskap"].dataset == ds]
                fig = go.Figure(go.Scatter(x=L.log10C, y=L.log10g, mode="markers",
                                           marker=dict(size=10, color=L.F, cmin=.5, cmax=L.F.max(),
                                                       colorscale=[[0, "#111827"], [.45, "#065f46"], [1, EM]],
                                                       line=dict(color="rgba(255,255,255,.15)", width=.6),
                                                       colorbar=dict(title="CV", thickness=10, len=.85)),
                                           hovertemplate="C %{customdata[0]:.3g} · γ %{customdata[1]:.3g}<br>"
                                                         "akurasi CV %{marker.color:.3f}<extra></extra>",
                                           customdata=np.c_[10 ** L.log10C, 10 ** L.log10g], showlegend=False))
                s_ = cvr[cvr.metode == m]
                fig.add_trace(go.Scatter(x=np.log10(s_.C), y=np.log10(s_.gamma), mode="markers",
                                         marker=dict(symbol="diamond", size=12, color=GOLD,
                                                     line=dict(color="#0b1220", width=1.5)),
                                         customdata=np.c_[s_.seed + 1, s_.F_cv], showlegend=False,
                                         hovertemplate="terbaik run %{customdata[0]} · CV %{customdata[1]:.3f}"
                                                       "<extra></extra>"))
                fig.add_trace(go.Scatter(x=[np.log10(best_svm.C)], y=[np.log10(best_svm.gamma)], mode="markers",
                                         marker=dict(symbol="star", size=24, color=w, line=dict(color="#fff", width=2)),
                                         showlegend=False, hovertemplate="model akhir<extra></extra>"))
                gaya(fig, 380, legend=False)
                fig.update_layout(margin=dict(b=50), xaxis=dict(title="C (skala log)", **logticks(-2, 2.1)),
                                  yaxis=dict(title="γ (skala log)", **logticks(-3, 0.7)))
                st.plotly_chart(fig, width="stretch")
            with b:
                html(f"<div class='glass'><div class='panel-title'>Kombinasi terbaik</div>"
                     f"{puzzle_row([('C', f'{best_svm.C:.3g}'), ('γ', f'{best_svm.gamma:.3g}')], w)}"
                     f"<div class='rings' style='margin-top:10px'>{ring(cvagg.loc[m, 'mean'], w, 'Akurasi CV', lo=.5, size=104)}"
                     f"</div><div style='text-align:center'>{chip(f'± {sd_:.3f} antar-run')}</div>"
                     f"<div class='muted' style='margin-top:8px'>Rentang pencarian</div>"
                     f"{chip('C ∈ [0,01 ; 128]')}{chip('γ ∈ [0,001 ; 5]')}</div>")
        else:
            key = "GA" if m == METODE[1] else "SA"
            ps = ["Pc", "Pm"] if key == "GA" else ["T0", "alpha", "step"]
            sub = ("populasi 20 · roulette · crossover 2 titik · mutasi bit · elitism" if key == "GA"
                   else "multi-start 10 · Metropolis · pendinginan geometrik · restart")
            mhead(m, sub)
            a, b = st.columns([2.2, 1])
            with a, st.container(border=True):
                panel("Akurasi CV tiap kandidat nilai", chip("★ terpilih", w=w, kelas="on"),
                      chip("arahkan kursor: sd & jumlah fitur"))
                cc = st.columns(len(ps))
                for cx, p in zip(cc, ps):
                    t = tun[(tun.method == key) & (tun.parameter == p)]
                    cx.plotly_chart(fig_lolli(t, w, f"{nama_p[p][0]} · {nama_p[p][1]}"), width="stretch",
                                    config={"displayModeBar": False})
            with b:
                items = [(nama_p[p][0], f"{HP[key][p]:g}") for p in ps]
                html(f"<div class='glass'><div class='panel-title'>Kombinasi terbaik</div>{puzzle_row(items, w)}"
                     f"<div class='rings' style='margin-top:10px'>{ring(cvagg.loc[m, 'mean'], w, 'Akurasi CV', lo=.5, size=104)}"
                     f"</div><div style='text-align:center'>{chip(f'± {sd_:.3f} antar-run')}"
                     f"{chip(f'{kf:.1f} fitur')}</div>"
                     f"<div class='muted' style='margin-top:8px'>Kandidat diuji</div>"
                     + "".join(chip(f"{nama_p[p][0]}: " + " · ".join(f"{v:g}" for v in
                                                                      sorted(tun[(tun.method == key) & (tun.parameter == p)].value)))
                               for p in ps) + "</div>")

# ================================================================ SIMULATION
elif halaman == MENU[4]:
    with st.container(border=True):
        panel("Jalankan satu run dengan parameter pilihan", chip("⏱ 5–20 detik"), chip("nilai awal = terbaik"))
        c1, c2, c3 = st.columns(3)
        metode = c1.selectbox("Metode", METODE, index=1, format_func=lambda m: f"{IKON[m]} {NAMA[m]}")
        seed = c2.number_input("Seed", 0, 9999, 0)
        budget = c3.slider("Anggaran evaluasi", 50, 200, 200, step=10)
        params = {}
        if metode == "M2 GA-SVM":
            a, b, c = st.columns(3)
            params["Pc"] = a.select_slider("Pc", [0.6, 0.7, 0.8, 0.9, 0.95], HP["GA"]["Pc"])
            params["Pm"] = b.select_slider("Pm", [0.001, 0.005, 0.01, 0.02, 0.05], HP["GA"]["Pm"])
            params["pop_size"] = c.select_slider("Populasi", [10, 20, 30, 40], 20)
        elif metode == "M3 SA-SVM":
            a, b, c = st.columns(3)
            params["T0"] = a.select_slider("T₀", [0.005, 0.01, 0.05, 0.1, 0.2], HP["SA"]["T0"])
            params["alpha"] = b.select_slider("α", [0.80, 0.85, 0.90, 0.95, 0.99], HP["SA"]["alpha"])
            params["step"] = c.select_slider("Langkah", [0.1, 0.25, 0.5, 1.0], HP["SA"]["step"])
        jalan = st.button("🚀 Jalankan", type="primary")

    if jalan:
        bar = st.progress(0.0, text="Mulai…")

        def cb(i, total, best):
            bar.progress(i / total, text=f"Evaluasi {i}/{total} · akurasi CV terbaik {best:.4f}")

        fn = {"M1 Random search": core.run_rs, "M2 GA-SVM": core.run_ga, "M3 SA-SVM": core.run_sa}[metode]
        hasil = fn(D, int(seed), budget=budget, callback=cb, **params)
        ev = core.evaluate_test(D, hasil["best"])
        b_ = hasil["best"]
        bar.empty()
        w = WARNA[metode]
        k1, k2, k3 = st.columns(3)
        k1.markdown(kpi("🏋️", "Akurasi CV", f"{b_['F']:.4f}", f"⏱ {hasil['time']:.1f} s", w), unsafe_allow_html=True)
        k2.markdown(kpi("🧪", "Akurasi uji", f"{ev['akurasi']:.3f}", f"F1 {ev['F1']:.3f}", w), unsafe_allow_html=True)
        k3.markdown(kpi("🧩", "Jumlah fitur", f"{b_['k']} / {D['n_feat']}",
                        f"reduksi {(1 - b_['k'] / D['n_feat']) * 100:.0f}%", w), unsafe_allow_html=True)
        st.write("")
        html(f"<div class='quote' style='--w:{w}'><span class='q'>“</span><div class='body'><i>C</i>= "
             f"{10 ** b_['logC']:.4g}<span class='sep'>·</span><i>γ</i>= {10 ** b_['logG']:.4g}</div>"
             f"<div class='foot'>— hasil run ini · seed {int(seed)}</div></div>")
        a, b = st.columns([3, 2])
        with a, st.container(border=True):
            panel("Akurasi CV terbaik sejauh ini")
            fig = go.Figure(go.Scatter(x=np.arange(1, len(hasil["hist"]) + 1), y=hasil["hist"], mode="lines",
                                       line=dict(color=w, width=3, shape="hv"), fill="tozeroy",
                                       fillcolor=rgba(w, .08)))
            gaya(fig, 330, legend=False)
            fig.update_layout(margin=dict(b=50), xaxis_title="Jumlah evaluasi fitness",
                              yaxis=dict(range=[min(hasil["hist"]) - .02, max(hasil["hist"]) + .02]))
            st.plotly_chart(fig, width="stretch")
        with b, st.container(border=True):
            panel("Confusion matrix · data uji")
            html(cm_svg(ev, D, w))
        if metode != "M1 Random search":
            with st.container(border=True):
                panel(f"🧩 Fitur terpilih: {b_['k']} / {D['n_feat']}")
                html(barcode(D["names"], b_["mask"], set(), w))

# ================================================================ METHODOLOGY
else:
    with st.container(border=True):
        panel("Alur penelitian")
        html("<div class='flow'>"
             f"<div class='node'><div class='i'>📦</div><b>Data UCI</b><small>{INFO_DS[ds]['judul']} · {n_tot} × {D['n_feat']}"
             f"</small></div><div class='arr'>➜</div>"
             f"<div class='node'><div class='i'>✂️</div><b>Split 80 : 20</b><small>stratified · latih {n_tr} / uji {n_te}"
             f"</small></div><div class='arr'>➜</div>"
             f"<div class='node' style='flex-grow:1.6'><div class='i'>🔍</div><b>Pencarian · 200 evaluasi</b>"
             f"{chip('📐 SVM', w=EM, kelas='on')}{chip('🧬 GA-SVM', w=GOLD, kelas='on')}{chip('🔥 SA-SVM', w=CORAL, kelas='on')}"
             f"</div><div class='arr'>➜</div>"
             f"<div class='node'><div class='i'>🎯</div><b>Fitness</b><small>akurasi 5-fold CV<br>di data latih</small></div>"
             f"<div class='arr'>➜</div>"
             f"<div class='node'><div class='i'>🧪</div><b>Uji akhir</b><small>latih ulang solusi terbaik,<br>uji sekali</small>"
             f"</div></div>")
        a, b = st.columns([3, 2])
        with a:
            st.latex(r"\max_{S,\,C,\,\gamma}\; F(S,C,\gamma)=\frac{1}{5}\sum_{k=1}^{5}\mathrm{Akurasi}_k(S,C,\gamma)")
        with b:
            html(f"<div style='margin-top:14px'>{chip('S = himpunan fitur')}{chip('C ∈ [0,01 ; 128]')}"
                 f"{chip('γ ∈ [0,001 ; 5]')}{chip('seri &lt; 0,001 → pilih fitur lebih sedikit', w=EM, kelas='on')}</div>")
    tab_svm, tab_ga, tab_sa = st.tabs(["📐 SVM", "🧬 GA-SVM", "🔥 SA-SVM"])

    # ------------------------------------------------------------ SVM
    with tab_svm:
        mhead(METODE[0], "semua fitur · C dan γ dicari dengan random search (200 sampel)")
        with st.container(border=True):
            step(1, "Ambil sampel acak di skala log", EM)
            st.latex(r"u_1,u_2\sim\mathcal{U}(0,1),\qquad \log_{10}C=-2+4{,}107\,u_1,\qquad "
                     r"\log_{10}\gamma=-3+3{,}699\,u_2")
            seed_rs = st.number_input("Seed ilustrasi", 0, 999, 0, key="seed_rs")
            rs = cache_ilustrasi(ds, "rs", seed=int(seed_rs))
            fmax = max(x["F"] for x in rs)
            a, b = st.columns([1.2, 1])
            with a:
                step(2, "Nilai tiap sampel dengan 5-fold CV", EM)
                html(tabel(["#", "log₁₀C", "C", "log₁₀γ", "γ", "Akurasi CV"],
                           [[f"<b>{x['sampel']}</b>", f"{x['log10C']:.3f}", f"<span class='mono'>{x['C']:.4g}</span>",
                             f"{x['log10g']:.3f}", f"<span class='mono'>{x['gamma']:.4g}</span>",
                             (f"<span class='pill' style='--w:{EM}'>{x['F']:.4f}</span>" if x["F"] == fmax
                              else f"{x['F']:.4f}")] for x in rs], w=EM))
            with b:
                L = H["lanskap"][H["lanskap"].dataset == ds]
                fig = go.Figure(go.Scatter(x=L.log10C, y=L.log10g, mode="markers", hoverinfo="skip",
                                           marker=dict(size=7, color=L.F, cmin=.5, cmax=L.F.max(),
                                                       colorscale=[[0, "#111827"], [.45, "#065f46"], [1, EM]],
                                                       opacity=.55)))
                fig.add_trace(go.Scatter(x=[x["log10C"] for x in rs], y=[x["log10g"] for x in rs],
                                         mode="markers+text", text=[str(x["sampel"]) for x in rs],
                                         textfont=dict(color=INK, size=12), marker=dict(size=24, color=EM,
                                                                                         line=dict(color="#fff", width=2)),
                                         hovertemplate="sampel %{text}<extra></extra>"))
                gaya(fig, 260, legend=False)
                fig.update_layout(margin=dict(b=45), xaxis=dict(title="C", **logticks(-2, 2.1)),
                                  yaxis=dict(title="γ", **logticks(-3, 0.7)))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            step(3, "Ulangi sampai 200 → simpan pasangan dengan akurasi CV tertinggi", EM)

    # ------------------------------------------------------------ GA
    with tab_ga:
        mhead(METODE[1], "populasi 20 · seleksi roulette · crossover dua titik · mutasi bit · elitism 1 individu")
        with st.container(border=True):
            panel("Coba ubah parameter", chip("nilai awal = terbaik"))
            a, b, c = st.columns(3)
            Pc = a.select_slider("Pc", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0], float(HP["GA"]["Pc"]), key="ga_pc")
            Pm = b.select_slider("Pm", [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1], float(HP["GA"]["Pm"]), key="ga_pm")
            seed_ga = c.number_input("Seed ilustrasi", 0, 999, 0, key="seed_ga")
        g = cache_ilustrasi(ds, "ga", seed=int(seed_ga), Pc=float(Pc), Pm=float(Pm))
        n, p0 = g["n"], g["pop"][0]
        with st.container(border=True):
            step(1, "Kromosom dan dekode", GOLD)
            html(f"{chip(f'{n} bit fitur', w=GOLD, kelas='on')}{chip('12 bit C', w=EM, kelas='on')}"
                 f"{chip('12 bit γ', w='#7dd3fc', kelas='on')}<span class='muted'> · contoh individu 1</span>")
            html("<div class='bitbox'>" + "".join(
                f"<span class='b {('bf1' if v else 'bf0') if p < n else ('bc' if p < n + core.NBITS else 'bg')}'>"
                f"{int(v)}</span>" for p, v in enumerate(p0["chrom"])) + "</div>")
            st.latex(rf"v_C={g['vC']}\;\Rightarrow\;\log_{{10}}C=-2+\frac{{{g['vC']}}}{{4095}}\times4{{,}}107="
                     rf"{koma(p0['logC'])}\;\Rightarrow\;C={koma(10 ** p0['logC'], '{:.4g}')}")
            st.latex(rf"v_\gamma={g['vG']}\;\Rightarrow\;\log_{{10}}\gamma=-3+\frac{{{g['vG']}}}{{4095}}\times3{{,}}699="
                     rf"{koma(p0['logG'])}\;\Rightarrow\;\gamma={koma(10 ** p0['logG'], '{:.4g}')}")
            html(chip(f"🧩 {p0['k']} fitur bernilai 1", w=GOLD, kelas="on"))
        with st.container(border=True):
            step(2, "Fitness = rata-rata akurasi 5 fold", GOLD)
            a, b = st.columns([1.4, 1])
            with a:
                st.latex(r"F=\frac{" + "+".join(koma(v) for v in p0["folds"]) + r"}{5}=" +
                         koma(np.mean(p0["folds"]), "{:.4f}"))
            with b:
                fig = go.Figure(go.Bar(x=[f"fold {i + 1}" for i in range(5)], y=p0["folds"], width=.35,
                                       marker=dict(color=rgba(GOLD, .8), cornerradius=6),
                                       text=[f"{v:.2f}" for v in p0["folds"]], textposition="inside",
                                       insidetextanchor="start", textfont=dict(color=INK, size=12)))
                fig.add_hline(y=np.mean(p0["folds"]), line=dict(color="#fff", dash="dot", width=1.5))
                gaya(fig, 180, legend=False)
                fig.update_layout(margin=dict(t=14, b=10), yaxis=dict(range=[0, 1.1], showticklabels=False))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with st.container(border=True):
            step(3, "Seleksi roulette", GOLD)
            st.latex(r"p_i=\frac{F_i}{\sum_{j}F_j}\qquad\text{induk} = \text{individu pertama dengan }"
                     r"\sum_{j\le i}p_j\ge r,\; r\sim\mathcal{U}(0,1)")
            html(chip("populasi diperkecil ke 6 agar mudah dilihat (run sebenarnya 20)"))
            a, b = st.columns([3, 2])
            terpilih = {g["a"], g["b"]}
            a.markdown(tabel(["Individu", "Fitur", "F", "pᵢ", "Kumulatif"],
                             [[f"<b>{q + 1}</b>" + (" 🎯" if q in terpilih else ""), p["k"], f"{p['F']:.4f}",
                               f"<div class='cell' style='--w:{GOLD}'><span class='v'>{g['prob'][q]:.3f}</span>"
                               f"<div class='pb'><div style='width:{g['prob'][q] / max(g['prob']) * 100:.0f}%'></div></div></div>",
                               f"{g['cum'][q]:.3f}"] for q, p in enumerate(g["pop"])], w=GOLD), unsafe_allow_html=True)
            shades = ["#fbbf24", "#f59e0b", "#fcd34d", "#d97706", "#fde68a", "#b45309"]
            fig = go.Figure(go.Pie(labels=[f"Ind. {i}" for i in range(1, 7)], values=g["prob"], hole=.55, sort=False,
                                   direction="clockwise", textinfo="label", textfont=dict(color=INK, size=12),
                                   pull=[.08 if q in terpilih else 0 for q in range(6)],
                                   marker=dict(colors=shades, line=dict(color="#0b1220", width=3))))
            fig.add_annotation(text="🎯<br>roda<br>roulette", showarrow=False, font=dict(size=12, color="#fff"))
            b.plotly_chart(gaya(fig, 250, legend=False), width="stretch", config={"displayModeBar": False})
            st.latex(rf"r_1={koma(g['r'][0])}\Rightarrow\text{{induk A = individu {g['a'] + 1}}},\qquad "
                     rf"r_2={koma(g['r'][1])}\Rightarrow\text{{induk B = individu {g['b'] + 1}}}")
        with st.container(border=True):
            i, j = g["cut"]
            step(4, "Crossover dua titik", GOLD)
            tanda = "<" if g["crossed"] else r"\ge"
            status = "dilakukan" if g["crossed"] else "tidak dilakukan"
            st.latex(rf"u={koma(g['u_c'])}\;{tanda}\;P_c={koma(g['Pc'], '{:g}')}"
                     rf"\;\Rightarrow\;\text{{crossover {status}}}")
            html(chip(f"✂️ potong di bit {i} dan {j}") + chip("segmen berbingkai putih ditukar"))

            def bits(ch, swap=None, flips=()):
                out = []
                for p_, v in enumerate(ch):
                    cls = ("bf1" if v else "bf0") if p_ < n else ("bc" if p_ < n + core.NBITS else "bg")
                    if swap and swap[0] <= p_ < swap[1]:
                        cls += " bx"
                    if p_ in flips:
                        cls += " bm"
                    out.append(f"<span class='b {cls}'>{int(v)}</span>")
                return "<div class='bitbox'>" + "".join(out) + "</div>"

            for lbl, ch, sw in [("Induk A", g["pop"][g["a"]]["chrom"], (i, j)), ("Induk B", g["pop"][g["b"]]["chrom"], (i, j)),
                                ("Anak 1 sebelum mutasi", g["before_mut"][0], (i, j) if g["crossed"] else None)]:
                html(f"<div class='muted' style='margin-top:6px'><b style='color:#fff'>{lbl}</b></div>{bits(ch, sw)}")
        with st.container(border=True):
            step(5, "Mutasi bit", GOLD)
            st.latex(rf"P(\text{{bit dibalik}})=P_m={koma(g['Pm'], '{:g}')}\quad\Rightarrow\quad"
                     rf"\text{{rata-rata }}{koma(g['Pm'] * g['L'], '{:.2f}')}\text{{ bit per anak}}")
            for q in range(2):
                fl_ = g["flips"][q]
                html(f"<div class='muted' style='margin-top:6px'><b style='color:#fff'>Anak {q + 1}</b> · "
                     f"<span style='color:{CORAL}'>{len(fl_)} bit berubah</span></div>"
                     f"{bits(g['kids'][q]['chrom'], flips=set(fl_))}")
            html(tabel(["Anak", "Fitur", "C", "γ", "F"],
                       [[f"<b>{q + 1}</b>", k_["k"], f"<span class='mono'>{10 ** k_['logC']:.3g}</span>",
                         f"<span class='mono'>{10 ** k_['logG']:.3g}</span>", f"{k_['F']:.4f}"]
                        for q, k_ in enumerate(g["kids"])], w=GOLD))
        with st.container(border=True):
            step(6, "Elitism", GOLD)
            e = g["pop"][g["elite"]]
            ie, Fe, ke = g["elite"] + 1, e["F"], e["k"]
            html(f"{chip(f'👑 individu {ie}', w=GOLD, kelas='solid')}"
                 f"{chip(f'F = {Fe:.4f}')}{chip(f'{ke} fitur')}"
                 f"<span class='muted'> disalin utuh ke generasi berikutnya, sisanya diisi anak dari langkah 3–5</span>")
        with st.container(border=True):
            step(7, "Evolusi populasi sampai 200 evaluasi", GOLD)
            html(chip("run 1 · parameter terbaik") + chip("tiap titik = 1 kromosom") +
                 chip("garis = terbaik di generasi", w=GOLD, kelas="on"))
            J = H["jga"][H["jga"].dataset == ds]
            rng_ = np.random.default_rng(1)
            fig = go.Figure(go.Scatter(x=J.generasi + rng_.uniform(-.18, .18, len(J)), y=J.F, mode="markers",
                                       marker=dict(size=8, color=rgba(GOLD, .45), line=dict(color=GOLD, width=.8)),
                                       hovertemplate="generasi %{x:.0f}<br>F %{y:.3f}<extra></extra>", name="kromosom"))
            gb = J.groupby("generasi").F
            fig.add_trace(go.Scatter(x=gb.max().index, y=gb.max().values, mode="lines+markers", name="terbaik",
                                     line=dict(color=GOLD, width=3), marker=dict(size=9, symbol="star")))
            fig.add_trace(go.Scatter(x=gb.median().index, y=gb.median().values, mode="lines", name="median",
                                     line=dict(color="#fff", width=1.5, dash="dot")))
            gaya(fig, 330)
            fig.update_layout(margin=dict(b=50), xaxis=dict(title="Generasi", dtick=1), yaxis_title="Akurasi CV")
            st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------ SA
    with tab_sa:
        mhead(METODE[2], "multi-start 10 titik · 5 kandidat per suhu · Metropolis · pendinginan geometrik · "
                         "restart setelah 8 tingkat tanpa perbaikan")
        with st.container(border=True):
            panel("Coba ubah parameter", chip("nilai awal = terbaik"))
            a, b, c, d_ = st.columns(4)
            T0 = a.select_slider("T₀", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], float(HP["SA"]["T0"]), key="sa_t0")
            alpha = b.select_slider("α", [0.80, 0.85, 0.90, 0.95, 0.99], float(HP["SA"]["alpha"]), key="sa_a")
            step_ = c.select_slider("Langkah", [0.1, 0.25, 0.5, 1.0], float(HP["SA"]["step"]), key="sa_s")
            seed_sa = d_.number_input("Seed ilustrasi", 0, 999, 0, key="seed_sa")
        s_ = cache_ilustrasi(ds, "sa", seed=int(seed_sa), T0=float(T0), alpha=float(alpha), step=float(step_))
        with st.container(border=True):
            step(1, "Multi-start: 10 titik acak, mulai dari yang terbaik", CORAL)
            F0 = [x["F"] for x in s_["starts"]]
            bs = s_["best_start"]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=[str(q) for q in range(1, 11)], y=[v - (min(F0) - .05) for v in F0],
                                 base=min(F0) - .05, width=.06,
                                 marker_color=[CORAL if q == bs else "rgba(255,255,255,.18)" for q in range(10)],
                                 hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[str(q) for q in range(1, 11)], y=F0, mode="markers+text",
                                     text=[f"{v:.3f}" for v in F0], textposition="top center",
                                     textfont=dict(color=["#fff" if q == bs else MUTED for q in range(10)], size=11),
                                     marker=dict(size=[24 if q == bs else 13 for q in range(10)],
                                                 symbol=["star" if q == bs else "circle" for q in range(10)],
                                                 color=[CORAL if q == bs else "#0b1220" for q in range(10)],
                                                 line=dict(color=CORAL, width=2))))
            gaya(fig, 250, legend=False)
            fig.update_layout(margin=dict(b=45), xaxis_title="Titik awal",
                              xaxis=dict(type="category"), yaxis=dict(title="Akurasi CV", range=[min(F0) - .05, max(F0) + .09]))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with st.container(border=True):
            step(2, "Tetangga dan kriteria Metropolis", CORAL)
            html(chip("50% · balik 1 bit fitur", w=CORAL, kelas="on") + chip("25% · geser log₁₀C ± langkah", w=CORAL, kelas="on")
                 + chip("25% · geser log₁₀γ ± langkah", w=CORAL, kelas="on"))
            st.latex(r"\Delta F=F_\text{baru}-F_\text{lama},\qquad P(\text{terima})=\min\left\{1,\;e^{\Delta F/T}\right\}"
                     r",\qquad\text{diterima bila } u<P,\; u\sim\mathcal{U}(0,1)")
            stp = pd.DataFrame(s_["steps"])
            rows = []
            for _, x in stp.iterrows():
                dcol = EM if x.dF > 0 else (MUTED if x.dF == 0 else CORAL)
                rows.append([f"<b>{x.langkah}</b>", f"{x['T']:.4g}", x.gerak, f"{x.F_lama:.4f}", f"{x.F_baru:.4f}",
                             f"<span style='color:{dcol};font-weight:800'>{x.dF:+.4f}</span>",
                             f"<div class='cell' style='--w:{CORAL};min-width:70px'><span class='v'>{x.P:.3f}</span>"
                             f"<div class='pb'><div style='width:{x.P * 100:.0f}%'></div></div></div>",
                             "–" if pd.isna(x.u) else f"{x.u:.3f}",
                             "<span class='yes'>✓ terima</span>" if x.diterima else "<span class='no'>✕ tolak</span>"])
            html(tabel(["Langkah", "T", "Gerakan", "F lama", "F baru", "ΔF", "P", "u", "Keputusan"], rows, w=CORAL))
            html(chip("10 langkah pertama") + chip("ΔF ≥ 0 → langsung diterima, tanpa u"))
        with st.container(border=True):
            step(3, "Pendinginan dan restart", CORAL)
            st.latex(rf"T_\ell=T_0\,\alpha^\ell={koma(T0, '{:g}')}\times{koma(alpha, '{:g}')}^\ell"
                     r"\qquad(\text{5 kandidat per tingkat }\ell)")
            lv = np.arange(0, 40)
            a, b = st.columns(2)
            with a:
                fig = go.Figure(go.Scatter(x=lv, y=T0 * alpha ** lv, mode="lines", fill="tozeroy",
                                           fillcolor=rgba(CORAL, .12), line=dict(color=CORAL, width=3)))
                gaya(fig, 240, legend=False)
                fig.update_layout(margin=dict(b=45), xaxis_title="Tingkat suhu ℓ", yaxis_title="T")
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            with b:
                dFs = [-0.001, -0.005, -0.01, -0.02]
                Ts = {"ℓ = 0": T0, "ℓ = 10": T0 * alpha ** 10, "ℓ = 30": T0 * alpha ** 30}
                html("<div class='muted'>Peluang menerima solusi lebih buruk, e<sup>ΔF/T</sup></div>")
                rows = [[f"<b>{x:+.3f}</b>"] + [f"<div class='cell' style='--w:{CORAL};min-width:60px'><span class='v'>"
                                                 f"{np.exp(x / t_):.3f}</span><div class='pb'><div style='width:"
                                                 f"{np.exp(x / t_) * 100:.0f}%'></div></div></div>" for t_ in Ts.values()]
                        for x in dFs]
                html(tabel(["ΔF"] + list(Ts), rows, w=CORAL))
            html(chip("🔄 restart: 8 tingkat (40 evaluasi) tanpa perbaikan → kembali ke solusi terbaik, T = T₀",
                      w=CORAL, kelas="on"))
        with st.container(border=True):
            step(4, "Lintasan lengkap sampai 200 evaluasi", CORAL)
            html(chip("run 1 · parameter terbaik") + chip("● diterima", w=CORAL, kelas="on") + chip("○ ditolak")
                 + chip("garis putus = restart"))
            J = H["jsa"][H["jsa"].dataset == ds]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=J.evaluasi, y=J["T"], yaxis="y2", fill="tozeroy", mode="lines", name="suhu T",
                                     line=dict(color=rgba(CORAL, .35), width=1, shape="hv"), fillcolor=rgba(CORAL, .07),
                                     hovertemplate="T = %{y:.4f}<extra></extra>"))
            ok = J[J.diterima]
            no = J[~J.diterima]
            fig.add_trace(go.Scatter(x=no.evaluasi, y=no.F_kandidat, mode="markers", name="ditolak",
                                     marker=dict(size=6, color="rgba(0,0,0,0)", line=dict(color=MUTED, width=1)),
                                     hovertemplate="eval %{x}: %{y:.3f} ditolak<extra></extra>"))
            fig.add_trace(go.Scatter(x=ok.evaluasi, y=ok.F_kandidat, mode="markers", name="diterima",
                                     marker=dict(size=7, color=CORAL), hovertemplate="eval %{x}: %{y:.3f} diterima<extra></extra>"))
            fig.add_trace(go.Scatter(x=J.evaluasi, y=J.F_sekarang, mode="lines", name="solusi sekarang",
                                     line=dict(color=CORAL, width=1.6, shape="hv")))
            fig.add_trace(go.Scatter(x=J.evaluasi, y=J.F_terbaik, mode="lines", name="terbaik",
                                     line=dict(color="#fff", width=2.6, shape="hv")))
            for e_ in H["restart"][ds]:
                fig.add_vline(x=e_, line=dict(color=GOLD, dash="dash", width=1.4))
            gaya(fig, 380)
            fig.update_layout(margin=dict(b=50), xaxis_title="Evaluasi", yaxis=dict(title="Akurasi CV",
                                                                                     range=[J.F_kandidat.quantile(.03) - .02,
                                                                                            J.F_terbaik.max() + .02]),
                              yaxis2=dict(overlaying="y", side="right", showgrid=False, title="T",
                                          range=[0, J["T"].max() * 1.6], tickformat=".3f",
                                          tickfont=dict(color=MUTED)))
            st.plotly_chart(fig, width="stretch")
