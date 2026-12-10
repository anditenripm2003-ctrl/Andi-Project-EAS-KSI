"""Dashboard Streamlit: Seleksi Fitur dengan GA dan SA pada SVM-RBF (Sonar & HCC Survival).

Jalankan lokal:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ga_sa_svm as core

ROOT = Path(__file__).parent
HASIL, DATA = ROOT / "hasil", ROOT / "data"

METODE = ["M1 Random search", "M2 GA-SVM", "M3 SA-SVM"]
SINGKAT = {"M1 Random search": "Random search", "M2 GA-SVM": "GA-SVM", "M3 SA-SVM": "SA-SVM"}
WARNA = {"M1 Random search": "#8d99ae", "M2 GA-SVM": "#e76f51", "M3 SA-SVM": "#2a9d8f"}
IKON = {"M1 Random search": "🎲", "M2 GA-SVM": "🧬", "M3 SA-SVM": "🔥"}

st.set_page_config(page_title="GA & SA untuk Seleksi Fitur SVM", page_icon="🧬", layout="wide")

# ---------------------------------------------------------------- gaya tampilan
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #264653 0%, #2a9d8f 55%, #e9c46a 100%); color: #fff;
       padding: 26px 30px; border-radius: 18px; margin-bottom: 18px;}
.hero h1 {color: #fff; font-size: 1.9rem; margin: 0 0 6px 0;}
.hero p {margin: 0; opacity: .92; font-size: 1.02rem;}
.kartu {background: #fff; border-radius: 16px; padding: 16px 18px 12px 18px; box-shadow: 0 3px 14px rgba(0,0,0,.07);
        border-top: 6px solid var(--w); height: 100%;}
.kartu h3 {margin: 0 0 10px 0; font-size: 1.15rem; color: #264653;}
.kartu .baris {display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px dashed #e5e7eb;
               font-size: .95rem;}
.kartu .baris:last-child {border-bottom: none;}
.kartu .nilai {font-weight: 700; color: #1f2933;}
.kartu .sub {color: #6b7280; font-size: .8rem;}
.pita {display:inline-block; padding: 3px 10px; border-radius: 999px; background: var(--w); color: #fff;
       font-size: .8rem; font-weight: 600; margin: 2px 4px 2px 0;}
.chip {display:inline-block; padding: 2px 9px; border-radius: 999px; background: #eef2f6; color: #264653;
       font-size: .8rem; margin: 2px 3px;}
.judul-metode {padding: 12px 18px; border-radius: 12px; color: #fff; background: var(--w); margin: 6px 0 12px 0;}
.judul-metode h2 {color: #fff; margin: 0; font-size: 1.45rem;}
.judul-metode p {margin: 2px 0 0 0; opacity: .92;}
.bitbox {font-family: ui-monospace, Menlo, monospace; line-height: 1.9; word-break: break-all;}
.b {display:inline-block; width: 15px; text-align:center; margin: 1px; border-radius: 3px; font-size: 12px;}
.bf1 {background:#264653; color:#fff;} .bf0 {background:#d9e2e8; color:#264653;}
.bc {background:#f4a261; color:#1f2933;} .bg {background:#e9c46a; color:#1f2933;}
.bx {outline: 2px solid #7b2cbf;} .bm {background:#d62828 !important; color:#fff !important;}
.rumus {background:#f8fafc; border-left: 4px solid #2a9d8f; padding: 8px 14px; border-radius: 6px; margin: 6px 0;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data dan hasil
@st.cache_data
def muat_hasil():
    return dict(uji=pd.read_csv(HASIL / "hasil_uji_per_seed.csv"), cv=pd.read_csv(HASIL / "hasil_cv_per_seed.csv"),
                tuning=pd.read_csv(HASIL / "tuning_parameter.csv"), konv=pd.read_csv(HASIL / "konvergensi.csv"),
                akhir=pd.read_csv(HASIL / "model_akhir_cv_terbaik.csv"))


@st.cache_resource
def muat_data(nama):
    return core.load_dataset(nama, DATA)


@st.cache_data(show_spinner="Menghitung ilustrasi…")
def cache_ilustrasi(nama, jenis, **kw):
    d = muat_data(nama)
    return {"rs": core.ilustrasi_rs, "ga": core.ilustrasi_ga, "sa": core.ilustrasi_sa}[jenis](d, **kw)


H = muat_hasil()


def hp_terbaik(ds):
    t = H["tuning"][(H["tuning"].dataset == ds) & H["tuning"].terpilih]
    return {m: dict(zip(g.parameter, g.value)) for m, g in t.groupby("method")}


def kartu(judul, warna, baris, pita=None):
    isi = "".join(f"<div class='baris'><span>{k}</span><span class='nilai'>{v}</span></div>" for k, v in baris)
    p = f"<div style='margin-top:8px'><span class='pita' style='--w:{warna}'>{pita}</span></div>" if pita else ""
    return f"<div class='kartu' style='--w:{warna}'><h3>{judul}</h3>{isi}{p}</div>"


def judul_metode(teks, sub, warna):
    st.markdown(f"<div class='judul-metode' style='--w:{warna}'><h2>{teks}</h2><p>{sub}</p></div>",
                unsafe_allow_html=True)


def fig_cm(r, d, judul, warna):
    """Confusion matrix sebagai heatmap: jumlah, label TP/FN/FP/TN, dan persen per baris aktual."""
    z = np.array([[r["TP"], r["FN"]], [r["FP"], r["TN"]]], float)
    pct = z / z.sum(1, keepdims=True)
    lab = [["TP", "FN"], ["FP", "TN"]]
    teks = [[f"<b>{int(z[i, j])}</b><br>{lab[i][j]} · {pct[i, j]:.0%}" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=pct, x=[f"Prediksi {d['pos']}", f"Prediksi {d['neg']}"],
                               y=[f"Aktual {d['pos']}", f"Aktual {d['neg']}"], text=teks, texttemplate="%{text}",
                               textfont=dict(size=17), colorscale=[[0, "#f8fafc"], [1, warna]], zmin=0, zmax=1,
                               showscale=False, hovertemplate="%{y} · %{x}<extra></extra>", xgap=4, ygap=4))
    fig.update_layout(title=dict(text=judul, x=0.02, font=dict(size=14)), height=300,
                      margin=dict(l=10, r=10, t=45, b=10), yaxis=dict(autorange="reversed"),
                      plot_bgcolor="#fff", paper_bgcolor="#fff")
    return fig


def bits_html(ch, n, swap=None, flips=()):
    out = []
    for p, v in enumerate(ch):
        cls = ("bf1" if v else "bf0") if p < n else ("bc" if p < n + core.NBITS else "bg")
        if swap and swap[0] <= p < swap[1]:
            cls += " bx"
        if p in flips:
            cls += " bm"
        out.append(f"<span class='b {cls}'>{int(v)}</span>")
    return "<div class='bitbox'>" + "".join(out) + "</div>"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🧬 GA & SA · SVM-RBF")
    ds = st.selectbox("Dataset", ["Sonar", "HCC"],
                      format_func=lambda x: {"Sonar": "🔊 Sonar (208 × 60)", "HCC": "🏥 HCC Survival (165 × 49)"}[x])
    halaman = st.radio("Halaman", ["🏠 Ringkasan", "📈 Konvergensi", "⚙️ Hyperparameter", "🔍 Detail per run",
                                   "▶️ Coba sendiri", "📚 Tentang metode"])
    st.divider()
    st.caption({"Sonar": "Sinyal sonar 60 pita frekuensi. Positif = **Mine** (111/208). Latih 166 · uji 42.",
                "HCC": "Data klinis 165 pasien kanker hati, ±10% nilai hilang. Positif = **meninggal ≤ 1 tahun** "
                       "(63/165). Latih 132 · uji 33."}[ds])
    st.caption("Fitness: rata-rata akurasi 5-fold CV · 200 evaluasi per run · 5 seed · split 80:20")

D = muat_data(ds)
uji = H["uji"][H["uji"].dataset == ds]
cvr = H["cv"][H["cv"].dataset == ds]
HP = hp_terbaik(ds)

st.markdown(f"<div class='hero'><h1>Seleksi Fitur dengan GA dan SA pada SVM-RBF</h1>"
            f"<p>Dataset <b>{ds}</b> · Random search (semua fitur) vs GA-SVM vs SA-SVM (multi-start + restart) · "
            f"fitur dan (C, γ) dicari bersamaan</p></div>", unsafe_allow_html=True)

# ================================================================ RINGKASAN
if halaman == "🏠 Ringkasan":
    agg = uji.groupby("metode").agg(F_cv=("F_cv", "mean"), F_cv_sd=("F_cv", "std"), k=("n_fitur", "mean"),
                                    red=("reduksi_pct", "mean"), acc=("akurasi", "mean"), acc_sd=("akurasi", "std"),
                                    f1=("F1", "mean"), rec=("recall", "mean"), bal=("balanced_acc", "mean"),
                                    t=("waktu_s", "mean")).reindex(METODE)
    cols = st.columns(3)
    for c, m in zip(cols, METODE):
        r = agg.loc[m]
        c.markdown(kartu(f"{IKON[m]} {SINGKAT[m]}", WARNA[m], [
            ("Akurasi CV (latih)", f"{r.F_cv:.3f} <span class='sub'>± {r.F_cv_sd:.3f}</span>"),
            ("Akurasi uji", f"{r.acc:.3f} <span class='sub'>± {r.acc_sd:.3f}</span>"),
            ("F1 uji", f"{r.f1:.3f}"), ("Recall uji", f"{r.rec:.3f}"),
            ("Jumlah fitur", f"{r.k:.1f} / {D['n_feat']}"), ("Waktu per run", f"{r.t:.1f} s")],
            pita=f"reduksi fitur {r.red:.0f}%"), unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for nama, kol, sd, pola in [("Akurasi CV (latih)", "F_cv", "F_cv_sd", ""),
                                    ("Akurasi uji", "acc", "acc_sd", "/")]:
            fig.add_bar(name=nama, x=[SINGKAT[m] for m in METODE], y=agg[kol],
                        error_y=dict(type="data", array=agg[sd], color="#555"),
                        marker=dict(color=[WARNA[m] for m in METODE], pattern_shape=pola,
                                    opacity=1 if pola == "" else .55),
                        text=[f"{v:.3f}" for v in agg[kol]], textposition="outside")
        fig.update_layout(barmode="group", title="Akurasi rata-rata 5 seed (garis = sd)", height=380,
                          yaxis=dict(range=[min(.5, agg[["F_cv", "acc"]].min().min() - .1), 1], title="Akurasi"),
                          legend=dict(orientation="h", y=-0.15), margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = go.Figure(go.Bar(x=agg.k, y=[SINGKAT[m] for m in METODE], orientation="h",
                               marker_color=[WARNA[m] for m in METODE],
                               text=[f"{v:.1f} fitur" for v in agg.k], textposition="inside"))
        fig.add_vline(x=D["n_feat"], line_dash="dot", annotation_text=f"semua = {D['n_feat']}")
        fig.update_layout(title="Jumlah fitur terpilih", height=380, margin=dict(t=50, b=10),
                          xaxis_title="Fitur", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")

    st.info("**Cara membaca.** Di CV (data latih) GA dan SA lebih tinggi daripada random search dengan sekitar separuh "
            "fitur. Di data uji keunggulan itu tidak terbawa: data uji sangat kecil (Sonar 42, HCC 33 sampel; satu "
            "sampel = 2,4–3,0 poin persen) dan memilih satu subset dari ratusan kandidat dengan lipatan CV yang sama "
            "membuat akurasi CV cenderung terlalu optimis.", icon="💡")

# ================================================================ KONVERGENSI
elif halaman == "📈 Konvergensi":
    k = H["konv"][H["konv"].dataset == ds]
    P = {m: k[k.metode == m].pivot(index="seed", columns="evaluasi", values="F_terbaik") for m in METODE}

    rows = []
    for m in METODE:
        A = P[m].to_numpy()
        awal, akhir = A[:, 0], A[:, -1]
        target = awal + 0.95 * (akhir - awal)
        n95 = [int(np.argmax(a >= t)) + 1 for a, t in zip(A, target)]
        rows.append({"Metode": SINGKAT[m], "F awal": A[:, 0].mean(), "F @50": A[:, 49].mean(),
                     "F @100": A[:, 99].mean(), "F @200": A[:, -1].mean(), "Evaluasi ke 95% peningkatan": np.mean(n95)})
    ringkas = pd.DataFrame(rows).set_index("Metode")

    cols = st.columns(3)
    for c, m in zip(cols, METODE):
        r = ringkas.loc[SINGKAT[m]]
        c.markdown(kartu(f"{IKON[m]} {SINGKAT[m]}", WARNA[m], [
            ("Akurasi CV akhir", f"{r['F @200']:.3f}"), ("Naik dari evaluasi pertama", f"+{r['F @200'] - r['F awal']:.3f}"),
            ("95% peningkatan tercapai", f"evaluasi ke-{r['Evaluasi ke 95% peningkatan']:.0f}")]),
            unsafe_allow_html=True)
    st.write("")

    fig = go.Figure()
    for m in METODE:
        A = P[m].to_numpy()
        x = np.arange(1, A.shape[1] + 1)
        mu, lo, hi = A.mean(0), A.min(0), A.max(0)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor=WARNA[m],
                                 opacity=.18, line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=mu, name=SINGKAT[m], line=dict(color=WARNA[m], width=3.5),
                                 hovertemplate=f"{SINGKAT[m]}: %{{y:.4f}}<extra></extra>"))
        e95 = int(round(ringkas.loc[SINGKAT[m], "Evaluasi ke 95% peningkatan"]))
        fig.add_trace(go.Scatter(x=[e95], y=[mu[e95 - 1]], mode="markers", showlegend=False,
                                 marker=dict(size=12, color=WARNA[m], symbol="diamond", line=dict(color="#fff", width=1.5)),
                                 hovertemplate=f"95% peningkatan {SINGKAT[m]}: evaluasi {e95}<extra></extra>"))
        fig.add_annotation(x=200, y=mu[-1], text=f"<b>{mu[-1]:.3f}</b>", showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=WARNA[m], size=13))
    fig.update_layout(title="Akurasi CV terbaik sejauh ini: rata-rata 5 seed (garis) dan rentang min–maks (pita)",
                      height=480, hovermode="x unified", xaxis=dict(title="Jumlah evaluasi fitness", range=[0, 215]),
                      yaxis_title="Akurasi CV terbaik sejauh ini", legend=dict(orientation="h", y=1.08, x=0),
                      margin=dict(t=80))
    st.plotly_chart(fig, width="stretch")
    st.caption("◆ = evaluasi saat rata-rata kurva mencapai 95% dari total peningkatannya. Pita sempit berarti hasil "
               "stabil antar-seed; kurva yang naik lebih awal berarti lebih efisien.")

    st.markdown("**Ringkasan kecepatan konvergensi** (rata-rata 5 seed)")
    st.dataframe(ringkas.style.format("{:.3f}", subset=["F awal", "F @50", "F @100", "F @200"])
                 .format("{:.0f}", subset=["Evaluasi ke 95% peningkatan"]), width="stretch")

    with st.expander("Lihat tiap seed per metode"):
        fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=[SINGKAT[m] for m in METODE],
                            horizontal_spacing=.04)
        for c, m in enumerate(METODE, 1):
            for s, a in P[m].iterrows():
                fig.add_trace(go.Scatter(x=np.arange(1, len(a) + 1), y=a.values, name=f"seed {s}",
                                         line=dict(width=1.6), showlegend=(c == 1), legendgroup=f"s{s}"), row=1, col=c)
        fig.update_layout(height=360, margin=dict(t=40), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

# ================================================================ HYPERPARAMETER
elif halaman == "⚙️ Hyperparameter":
    st.subheader("🏆 Hyperparameter terbaik")
    ga, sa = HP["GA"], HP["SA"]
    c1, c2, c3 = st.columns(3)
    c1.markdown(kartu("🎲 Random search", WARNA[METODE[0]], [
        ("Sampel (C, γ)", "200"), ("Distribusi", "log-uniform"), ("C", "[0,01 ; 128]"), ("γ", "[0,001 ; 5]"),
        ("Fitur", "semua")], pita="tanpa tuning"), unsafe_allow_html=True)
    c2.markdown(kartu("🧬 GA-SVM", WARNA[METODE[1]], [
        ("Pc (crossover)", f"{ga['Pc']:g}"), ("Pm (mutasi/bit)", f"{ga['Pm']:g}"),
        ("Populasi", "20"), ("Seleksi", "roulette"), ("Crossover", "dua titik"), ("Elitism", "1 individu"),
        ("Bit C / bit γ", "12 / 12")], pita=f"hasil tuning {ds}"), unsafe_allow_html=True)
    c3.markdown(kartu("🔥 SA-SVM", WARNA[METODE[2]], [
        ("T₀ (suhu awal)", f"{sa['T0']:g}"), ("α (pendinginan)", f"{sa['alpha']:g}"),
        ("Langkah log₁₀ C/γ", f"{sa['step']:g}"), ("Kandidat per suhu", "5"), ("Multi-start", "10 titik"),
        ("Restart", "8 tingkat tanpa perbaikan")], pita=f"hasil tuning {ds}"), unsafe_allow_html=True)

    st.write("")
    st.subheader("🧪 Hyperparameter yang diuji")
    st.markdown("Setiap parameter diuji **satu per satu** sementara parameter lain ditahan di **nilai tengah**; "
                "tiap kandidat dijalankan dengan 5 seed tuning (100–104). Nilai terpilih = rata-rata akurasi CV "
                "tertinggi (seri < 0,001 → fitur lebih sedikit).")
    hp_all = {d_: hp_terbaik(d_) for d_ in ["Sonar", "HCC"]}
    nama_p = {"Pc": "Pc (crossover)", "Pm": "Pm (mutasi per bit)", "T0": "T₀ (suhu awal)",
              "alpha": "α (pendinginan)", "step": "Langkah log₁₀ C/γ"}
    tengah = {"Pc": 0.7, "Pm": 0.01, "T0": 0.05, "alpha": 0.90, "step": 0.25}
    tbl = []
    for meth, ps in [("GA", ["Pc", "Pm"]), ("SA", ["T0", "alpha", "step"])]:
        for p in ps:
            kand = sorted(H["tuning"][(H["tuning"].method == meth) & (H["tuning"].parameter == p)].value.unique())
            tbl.append({"Metode": meth, "Parameter": nama_p[p], "Kandidat": " · ".join(f"{v:g}" for v in kand),
                        "Nilai tengah": f"{tengah[p]:g}", "Terpilih Sonar": f"{hp_all['Sonar'][meth][p]:g}",
                        "Terpilih HCC": f"{hp_all['HCC'][meth][p]:g}"})
    st.dataframe(pd.DataFrame(tbl), hide_index=True, width="stretch")

    t = H["tuning"][H["tuning"].dataset == ds]
    pars = [("GA", "Pc"), ("GA", "Pm"), ("SA", "T0"), ("SA", "alpha"), ("SA", "step")]
    fig = make_subplots(rows=1, cols=5, subplot_titles=[f"{m} · {nama_p[p]}" for m, p in pars], shared_yaxes=True,
                        horizontal_spacing=.03)
    for c, (m, p) in enumerate(pars, 1):
        sub = t[(t.method == m) & (t.parameter == p)]
        w = WARNA["M2 GA-SVM"] if m == "GA" else WARNA["M3 SA-SVM"]
        fig.add_bar(x=[f"{v:g}" for v in sub.value], y=sub.F_mean, error_y=dict(type="data", array=sub.F_sd),
                    marker=dict(color=[w if s else "#d1d5db" for s in sub.terpilih]),
                    text=[f"{v:.3f}" for v in sub.F_mean], textposition="outside", showlegend=False,
                    hovertemplate="nilai %{x}<br>F rata-rata %{y:.4f}<extra></extra>", row=1, col=c)
    fig.update_yaxes(range=[max(0, (t.F_mean - t.F_sd).min() - .03), min(1, (t.F_mean + t.F_sd).max() + .04)],
                     row=1, col=1, title="Rata-rata akurasi CV")
    fig.update_layout(height=380, title=f"Hasil tuning pada {ds} (berwarna = terpilih, garis = sd 5 seed)",
                      margin=dict(t=80))
    st.plotly_chart(fig, width="stretch")

    st.subheader("🎯 C dan γ yang ditemukan tiap run")
    fig = go.Figure()
    for m in METODE:
        s = cvr[cvr.metode == m]
        fig.add_trace(go.Scatter(x=s.C, y=s.gamma, mode="markers", name=SINGKAT[m],
                                 marker=dict(size=8 + s.n_fitur / 3, color=WARNA[m], opacity=.85,
                                             line=dict(color="#fff", width=1)),
                                 customdata=np.c_[s.seed, s.F_cv, s.n_fitur],
                                 hovertemplate="seed %{customdata[0]}<br>C = %{x:.3g}<br>γ = %{y:.3g}<br>"
                                               "F = %{customdata[1]:.4f}<br>fitur = %{customdata[2]}<extra></extra>"))
    fig.update_layout(height=420, xaxis=dict(type="log", title="C", range=[-2.1, 2.2]),
                      yaxis=dict(type="log", title="γ", range=[-3.1, 0.8]),
                      title="Ukuran titik = jumlah fitur terpilih", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

# ================================================================ DETAIL PER RUN
elif halaman == "🔍 Detail per run":
    st.subheader("🏁 Model akhir tiap metode (run dengan akurasi CV tertinggi)")
    akhir = H["akhir"][H["akhir"].dataset == ds].set_index("metode")
    cols = st.columns(3)
    for c, m in zip(cols, METODE):
        r = akhir.loc[m]
        c.plotly_chart(fig_cm(r, D, f"{IKON[m]} {SINGKAT[m]} · seed {r.seed} · akurasi {r.akurasi:.3f}", WARNA[m]),
                       width="stretch")
        c.markdown(f"<span class='chip'>akurasi CV {r.F_cv:.3f}</span><span class='chip'>F1 {r.F1:.3f}</span>"
                   f"<span class='chip'>recall {r.recall:.3f}</span><span class='chip'>{int(r.n_fitur)} fitur</span>",
                   unsafe_allow_html=True)
    st.divider()
    st.subheader("🔎 Pilih run")
    c1, c2 = st.columns(2)
    m = c1.selectbox("Metode", METODE, index=1)
    s = c2.selectbox("Seed", sorted(uji.seed.unique()))
    r = uji[(uji.metode == m) & (uji.seed == s)].iloc[0]
    rc = cvr[(cvr.metode == m) & (cvr.seed == s)].iloc[0]
    a, b = st.columns([2, 3])
    with a:
        st.plotly_chart(fig_cm(r, D, f"Confusion matrix data uji · {SINGKAT[m]} seed {s}", WARNA[m]),
                        width="stretch")
    with b:
        st.markdown(kartu(f"{IKON[m]} {SINGKAT[m]} · seed {s}", WARNA[m], [
            ("Akurasi CV (latih)", f"{r.F_cv:.4f}"), ("Akurasi uji", f"{r.akurasi:.3f}"),
            ("Precision / Recall", f"{r.precision:.3f} / {r.recall:.3f}"),
            ("F1 · balanced acc.", f"{r.F1:.3f} · {r.balanced_acc:.3f}"),
            ("C · γ", f"{rc.C:.3g} · {rc.gamma:.3g}"), ("Jumlah fitur", f"{int(r.n_fitur)} / {D['n_feat']}")]),
            unsafe_allow_html=True)
    if m != "M1 Random search":
        st.markdown("**Fitur terpilih**<br>" + "".join(f"<span class='chip'>{f}</span>" for f in rc.fitur.split(";")),
                    unsafe_allow_html=True)
    with st.expander("Tabel semua run"):
        st.dataframe(uji[["metode", "seed", "F_cv", "n_fitur", "akurasi", "precision", "recall", "F1",
                          "balanced_acc", "TP", "FP", "FN", "TN"]].round(3), hide_index=True, width="stretch")

# ================================================================ COBA SENDIRI
elif halaman == "▶️ Coba sendiri":
    st.markdown("Jalankan satu run dengan parameter pilihan Anda. Satu run 200 evaluasi butuh sekitar 5–20 detik.")
    c1, c2, c3 = st.columns(3)
    metode = c1.selectbox("Metode", METODE, index=1)
    seed = c2.number_input("Seed", 0, 9999, 0)
    budget = c3.slider("Anggaran evaluasi", 50, 200, 200, step=10)
    params = {}
    if metode == "M2 GA-SVM":
        a, b, c = st.columns(3)
        params["Pc"] = a.select_slider("Pc (crossover)", [0.6, 0.7, 0.8, 0.9, 0.95], HP["GA"]["Pc"])
        params["Pm"] = b.select_slider("Pm (mutasi per bit)", [0.001, 0.005, 0.01, 0.02, 0.05], HP["GA"]["Pm"])
        params["pop_size"] = c.select_slider("Populasi", [10, 20, 30, 40], 20)
    elif metode == "M3 SA-SVM":
        a, b, c = st.columns(3)
        params["T0"] = a.select_slider("T₀", [0.005, 0.01, 0.05, 0.1, 0.2], HP["SA"]["T0"])
        params["alpha"] = b.select_slider("α", [0.80, 0.85, 0.90, 0.95, 0.99], HP["SA"]["alpha"])
        params["step"] = c.select_slider("Langkah log₁₀ C/γ", [0.1, 0.25, 0.5, 1.0], HP["SA"]["step"])
        a2, b2 = st.columns(2)
        params["n_init"] = a2.select_slider("Multi-start (titik awal)", [1, 5, 10, 20], 10)
        params["patience"] = b2.select_slider("Restart setelah … tingkat tanpa perbaikan", [4, 8, 12, 1000], 8,
                                              format_func=lambda x: "tanpa restart" if x == 1000 else str(x))
    st.caption("Nilai awal slider = hyperparameter terbaik hasil tuning untuk dataset ini.")

    if st.button("🚀 Jalankan", type="primary"):
        bar = st.progress(0.0, text="Mulai…")

        def cb(i, total, best):
            bar.progress(i / total, text=f"Evaluasi {i}/{total} · akurasi CV terbaik {best:.4f}")

        fn = {"M1 Random search": core.run_rs, "M2 GA-SVM": core.run_ga, "M3 SA-SVM": core.run_sa}[metode]
        hasil = fn(D, int(seed), budget=budget, callback=cb, **params)
        ev = core.evaluate_test(D, hasil["best"])
        b_ = hasil["best"]
        st.success(f"Selesai dalam {hasil['time']:.1f} s" +
                   (f" · {hasil['restarts']} restart" if "restarts" in hasil else ""))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Akurasi CV", f"{b_['F']:.4f}")
        m2.metric("Akurasi uji", f"{ev['akurasi']:.3f}")
        m3.metric("F1 uji", f"{ev['F1']:.3f}")
        m4.metric("Jumlah fitur", f"{b_['k']} / {D['n_feat']}")
        a, b = st.columns([3, 2])
        fig = go.Figure(go.Scatter(x=np.arange(1, len(hasil["hist"]) + 1), y=hasil["hist"], mode="lines",
                                   line=dict(color=WARNA[metode], width=3)))
        fig.update_layout(title="Akurasi CV terbaik sejauh ini", height=320, xaxis_title="Evaluasi",
                          yaxis=dict(range=[min(hasil["hist"]) - .02, max(hasil["hist"]) + .02]), margin=dict(t=45))
        a.plotly_chart(fig, width="stretch")
        b.plotly_chart(fig_cm(ev, D, "Confusion matrix data uji", WARNA[metode]), width="stretch")
        st.markdown(f"C = **{10 ** b_['logC']:.4g}**, γ = **{10 ** b_['logG']:.4g}**")
        if metode != "M1 Random search":
            st.markdown("".join(f"<span class='chip'>{f}</span>" for f in np.array(D["names"])[b_["mask"]]),
                        unsafe_allow_html=True)

# ================================================================ TENTANG METODE
else:
    st.subheader("Alur penelitian")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#264653",
          fillcolor="#eef6f5"];
  data [label="Data UCI\\nSonar / HCC"]; split [label="Split stratified 80:20\\n+ 5-fold CV di data latih"];
  rs [label="M1 Random search\\nsemua fitur", fillcolor="#e5e7eb"];
  ga [label="M2 GA-SVM\\nfitur + (C, γ)", fillcolor="#fbd5c8"];
  sa [label="M3 SA-SVM\\nfitur + (C, γ)", fillcolor="#cdeae6"];
  fit [label="Fitness = rata-rata\\nakurasi 5-fold CV\\n(200 evaluasi)"];
  akhir [label="Latih ulang solusi terbaik\\nuji sekali di data uji"];
  data -> split; split -> rs; split -> ga; split -> sa; rs -> fit; ga -> fit; sa -> fit; fit -> akhir; }
""")
    st.markdown("<div class='rumus'><b>Fungsi objektif (dimaksimalkan):</b> F(S, C, γ) = (1/5) Σ<sub>k=1..5</sub> "
                "akurasi<sub>k</sub>(S, C, γ) · bila dua kandidat berselisih F &lt; 0,001, dipilih yang fiturnya "
                "lebih sedikit.</div>", unsafe_allow_html=True)
    ga, sa = HP["GA"], HP["SA"]

    # ------------------------------------------------------------ M1
    st.divider()
    judul_metode("🎲 M1 · Random search (pembanding)", "Semua fitur dipakai; hanya C dan γ yang dicari.",
                 WARNA[METODE[0]])
    with st.container(border=True):
        st.markdown("Setiap sampel mengambil dua bilangan acak u₁, u₂ ~ Uniform(0,1), lalu memetakannya ke skala log:")
        st.markdown("<div class='rumus'>log₁₀C = −2 + u₁ × 4,107 &nbsp;·&nbsp; log₁₀γ = −3 + u₂ × 3,699</div>",
                    unsafe_allow_html=True)
        rs = pd.DataFrame(cache_ilustrasi(ds, "rs", seed=0))
        st.markdown(f"**Contoh 4 sampel pertama (seed 0) pada {ds}:**")
        st.dataframe(rs.rename(columns={"sampel": "Sampel", "log10C": "log₁₀C", "log10g": "log₁₀γ", "gamma": "γ",
                                        "F": "Akurasi CV"})
                     .style.format({"log₁₀C": "{:.3f}", "C": "{:.4g}", "log₁₀γ": "{:.3f}", "γ": "{:.4g}",
                                    "Akurasi CV": "{:.4f}"}), hide_index=True, width="stretch")
        st.caption("Diulang 200 kali; pasangan dengan akurasi CV tertinggi menjadi solusi.")

    # ------------------------------------------------------------ M2
    st.divider()
    judul_metode("🧬 M2 · GA-SVM", f"Populasi 20 · roulette · crossover dua titik · mutasi bit · elitism 1 · "
                                   f"Pc = {ga['Pc']:g}, Pm = {ga['Pm']:g} (terbaik untuk {ds})", WARNA[METODE[1]])
    g = cache_ilustrasi(ds, "ga", seed=0, Pc=float(ga["Pc"]), Pm=float(ga["Pm"]))
    n = g["n"]
    p0 = g["pop"][0]
    with st.container(border=True):
        st.markdown("##### Langkah 1 · Kromosom dan dekode")
        st.markdown(f"Kromosom = **{n} bit fitur** (<span class='b bf1'>1</span> dipakai, <span class='b bf0'>0</span>"
                    f" tidak) + **12 bit C** <span class='b bc'>·</span> + **12 bit γ** <span class='b bg'>·</span> = "
                    f"{g['L']} bit. Contoh individu 1:", unsafe_allow_html=True)
        st.markdown(bits_html(p0["chrom"], n), unsafe_allow_html=True)
        st.markdown(f"<div class='rumus'>Bit C → v = {g['vC']} → log₁₀C = −2 + {g['vC']}/4095 × 4,107 = "
                    f"{p0['logC']:.3f} → <b>C = {10 ** p0['logC']:.4g}</b><br>Bit γ → v = {g['vG']} → "
                    f"log₁₀γ = −3 + {g['vG']}/4095 × 3,699 = {p0['logG']:.3f} → <b>γ = {10 ** p0['logG']:.4g}</b>"
                    f"<br>Bit fitur bernilai 1: <b>{p0['k']} fitur</b> dipakai</div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("##### Langkah 2 · Fitness (akurasi 5-fold CV)")
        fl = p0["folds"]
        st.markdown("<div class='rumus'>F = (" + " + ".join(f"{v:.3f}" for v in fl) +
                    f") / 5 = <b>{np.mean(fl):.4f}</b></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("##### Langkah 3 · Seleksi roulette: p<sub>i</sub> = F<sub>i</sub> / ΣF", unsafe_allow_html=True)
        st.caption("Populasi diperkecil menjadi 6 individu agar mudah dilihat (run sebenarnya 20).")
        pop = pd.DataFrame({"Individu": range(1, 7), "Fitur": [p["k"] for p in g["pop"]],
                            "C": [10 ** p["logC"] for p in g["pop"]], "γ": [10 ** p["logG"] for p in g["pop"]],
                            "F": [p["F"] for p in g["pop"]], "p = F/ΣF": g["prob"], "Kumulatif": g["cum"]})
        a, b = st.columns([3, 2])
        a.dataframe(pop.style.format({"C": "{:.3g}", "γ": "{:.3g}", "F": "{:.4f}", "p = F/ΣF": "{:.3f}",
                                      "Kumulatif": "{:.3f}"}), hide_index=True, width="stretch")
        fig = go.Figure(go.Pie(labels=[f"Ind. {i}" for i in range(1, 7)], values=g["prob"], hole=.45, sort=False,
                               direction="clockwise", textinfo="label+percent",
                               marker=dict(colors=["#264653", "#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51"])))
        fig.update_layout(height=260, margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
        b.plotly_chart(fig, width="stretch")
        st.markdown(f"<div class='rumus'>r₁ = {g['r'][0]:.3f} → <b>induk A = individu {g['a'] + 1}</b> · "
                    f"r₂ = {g['r'][1]:.3f} → <b>induk B = individu {g['b'] + 1}</b> (individu pertama yang nilai "
                    f"kumulatifnya ≥ r)</div>", unsafe_allow_html=True)
    with st.container(border=True):
        i, j = g["cut"]
        st.markdown("##### Langkah 4 · Crossover dua titik")
        st.markdown(f"Bilangan acak {g['u_c']:.3f} {'<' if g['crossed'] else '≥'} Pc = {g['Pc']:g} → crossover "
                    f"**{'dilakukan' if g['crossed'] else 'tidak dilakukan'}**. Titik potong: bit {i} dan bit {j}; "
                    f"segmen bergaris ungu ditukar antara kedua induk.")
        st.markdown("Induk A")
        st.markdown(bits_html(g["pop"][g["a"]]["chrom"], n, swap=(i, j)), unsafe_allow_html=True)
        st.markdown("Induk B")
        st.markdown(bits_html(g["pop"][g["b"]]["chrom"], n, swap=(i, j)), unsafe_allow_html=True)
        st.markdown("Anak 1 sebelum mutasi (segmen ungu berasal dari induk B)")
        st.markdown(bits_html(g["before_mut"][0], n, swap=(i, j) if g["crossed"] else None), unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("##### Langkah 5 · Mutasi bit")
        st.markdown(f"Setiap bit dibalik dengan peluang Pm = {g['Pm']:g}. Bit yang berubah ditandai "
                    f"<span class='b bm'>1</span> merah.", unsafe_allow_html=True)
        for q in range(2):
            fl_ = g["flips"][q]
            st.markdown(f"Anak {q + 1}: {len(fl_)} bit berubah" + (f" (posisi {', '.join(map(str, fl_))})" if fl_ else ""))
            st.markdown(bits_html(g["kids"][q]["chrom"], n, flips=set(fl_)), unsafe_allow_html=True)
        kd = pd.DataFrame({"Anak": [1, 2], "Fitur": [k_["k"] for k_ in g["kids"]],
                           "C": [10 ** k_["logC"] for k_ in g["kids"]], "γ": [10 ** k_["logG"] for k_ in g["kids"]],
                           "F (akurasi CV)": [k_["F"] for k_ in g["kids"]]})
        st.dataframe(kd.style.format({"C": "{:.3g}", "γ": "{:.3g}", "F (akurasi CV)": "{:.4f}"}), hide_index=True)
    with st.container(border=True):
        st.markdown("##### Langkah 6 · Elitism dan generasi berikutnya")
        e = g["pop"][g["elite"]]
        st.markdown(f"Individu terbaik generasi ini adalah **individu {g['elite'] + 1}** (F = {e['F']:.4f}, "
                    f"{e['k']} fitur). Ia disalin utuh ke generasi berikutnya; sisa populasi diisi anak hasil "
                    f"langkah 3–5. Proses diulang sampai 200 evaluasi (±10 generasi).")

    # ------------------------------------------------------------ M3
    st.divider()
    judul_metode("🔥 M3 · SA-SVM (multi-start + restart)",
                 f"T₀ = {sa['T0']:g}, α = {sa['alpha']:g}, langkah = {sa['step']:g} (terbaik untuk {ds}) · "
                 f"5 kandidat per suhu · restart setelah 8 tingkat tanpa perbaikan", WARNA[METODE[2]])
    s_ = cache_ilustrasi(ds, "sa", seed=0, T0=float(sa["T0"]), alpha=float(sa["alpha"]), step=float(sa["step"]))
    with st.container(border=True):
        st.markdown("##### Langkah 1 · Multi-start: 10 titik acak, mulai dari yang terbaik")
        F0 = [x["F"] for x in s_["starts"]]
        fig = go.Figure(go.Bar(x=[str(q) for q in range(1, 11)], y=F0,
                               marker_color=[WARNA[METODE[2]] if q == s_["best_start"] else "#cbd5e1"
                                             for q in range(10)], text=[f"{v:.3f}" for v in F0],
                               textposition="outside",
                               customdata=np.c_[[x["k"] for x in s_["starts"]], [10 ** x["logC"] for x in s_["starts"]],
                                                [10 ** x["logG"] for x in s_["starts"]]],
                               hovertemplate="titik %{x}<br>F = %{y:.4f}<br>fitur = %{customdata[0]}<br>"
                                             "C = %{customdata[1]:.3g}<br>γ = %{customdata[2]:.3g}<extra></extra>"))
        fig.update_layout(height=260, margin=dict(t=10, b=10), xaxis_title="Titik awal", yaxis_title="Akurasi CV",
                          yaxis=dict(range=[max(0, min(F0) - .1), 1]))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Titik {s_['best_start'] + 1} (berwarna) menjadi solusi awal SA. Ke-10 evaluasi ini dihitung "
                   "dalam anggaran 200.")
    with st.container(border=True):
        st.markdown("##### Langkah 2 · Tetangga dan kriteria Metropolis")
        st.markdown("<div class='rumus'>Tetangga: 50% balik 1 bit fitur · 25% geser log₁₀C ± langkah · 25% geser "
                    "log₁₀γ ± langkah<br>ΔF = F<sub>baru</sub> − F<sub>lama</sub> · diterima bila ΔF ≥ 0, atau bila "
                    "u &lt; P = e<sup>ΔF/T</sup> dengan u ~ Uniform(0,1)</div>", unsafe_allow_html=True)
        stp = pd.DataFrame(s_["steps"])
        tampil = pd.DataFrame({"Langkah": stp.langkah, "T": stp["T"], "Gerakan": stp.gerak, "F lama": stp.F_lama,
                               "F baru": stp.F_baru, "ΔF": stp.dF, "P": stp.P,
                               "u": ["–" if pd.isna(v) else f"{v:.3f}" for v in stp.u],
                               "Keputusan": np.where(stp.diterima, "✅ diterima", "❌ ditolak")})
        st.dataframe(tampil.style.format({"T": "{:.4g}", "F lama": "{:.4f}", "F baru": "{:.4f}", "ΔF": "{:+.4f}",
                                          "P": "{:.3f}"}), hide_index=True, width="stretch")
        st.caption("10 langkah pertama dari solusi awal (seed 0). Bila ΔF ≥ 0 tidak perlu bilangan acak u. "
                   "Suhu turun setiap 5 kandidat.")
    with st.container(border=True):
        st.markdown("##### Langkah 3 · Pendinginan dan restart")
        lv = np.arange(0, 40)
        T = sa["T0"] * sa["alpha"] ** lv
        a, b = st.columns(2)
        fig = go.Figure(go.Scatter(x=lv, y=T, mode="lines+markers", line=dict(color=WARNA[METODE[2]], width=3)))
        fig.update_layout(height=280, title=f"T<sub>ℓ</sub> = {sa['T0']:g} × {sa['alpha']:g}<sup>ℓ</sup>",
                          xaxis_title="Tingkat suhu ℓ (5 kandidat per tingkat)", yaxis_title="T", margin=dict(t=45))
        a.plotly_chart(fig, width="stretch")
        dFs = [-0.001, -0.005, -0.01, -0.02]
        Ts = [sa["T0"], sa["T0"] * sa["alpha"] ** 10, sa["T0"] * sa["alpha"] ** 30]
        tbl = pd.DataFrame({"ΔF": dFs, **{f"T = {t_:.2g}": [np.exp(x / t_) for x in dFs] for t_ in Ts}})
        b.markdown("**Peluang menerima solusi yang lebih buruk** (P = e<sup>ΔF/T</sup>)", unsafe_allow_html=True)
        b.dataframe(tbl.style.format("{:.3f}"), hide_index=True, width="stretch")
        st.markdown("<div class='rumus'><b>Restart (re-annealing):</b> bila solusi terbaik tidak membaik selama 8 "
                    "tingkat suhu berturut-turut (40 evaluasi), SA kembali ke solusi terbaik dan suhu dinaikkan lagi "
                    "ke T₀. Ini mencegah SA tersangkut di daerah datar, misalnya C sangat kecil yang membuat model "
                    "menebak satu kelas.</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------ evaluasi + rujukan
    st.divider()
    judul_metode("📏 Evaluasi dan rujukan", "Cara hasil dinilai dan sumber metode", "#264653")
    with st.container(border=True):
        st.markdown("""
- **Data uji (sekali):** akurasi, precision, recall, F1, balanced accuracy, confusion matrix.
- **Seleksi fitur:** jumlah fitur |S| dan reduksi = (n − |S|)/n × 100%.
- **Kestabilan:** rata-rata ± sd dari 5 seed.
- **Efisiensi:** kurva konvergensi akurasi CV terbaik terhadap jumlah evaluasi.

**Rujukan metode**
- Ding, S. & Chen, L. (2010). Intelligent Optimization Methods for High-Dimensional Data Classification for Support
  Vector Machines. *Intelligent Information Management* 2(6), 354–364. https://doi.org/10.4236/iim.2010.26043
- Gaspar, P., Carbonell, J. & Oliveira, J. L. (2012). On the parameter optimization of Support Vector Machines for
  binary classification. *Journal of Integrative Bioinformatics* 9(3), 33–43. https://doi.org/10.1515/jib-2012-201

**Data (UCI Machine Learning Repository, CC BY 4.0)**
- Sejnowski, T. & Gorman, R. (1988). Connectionist Bench (Sonar, Mines vs. Rocks). https://doi.org/10.24432/C5T01Q
- Santos, M. S., Abreu, P. H., García-Laencina, P. J., Simão, A. & Carvalho, A. (2015). HCC Survival.
  https://doi.org/10.24432/C5TS4S
""")
