"""Dashboard Streamlit: Seleksi Fitur dengan GA dan SA pada SVM-RBF (Sonar & HCC Survival).

Jalankan lokal:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ga_sa_svm as core

ROOT = Path(__file__).parent
HASIL = ROOT / "hasil"
DATA = ROOT / "data"

METODE = ["M1 Random search", "M2 GA-SVM", "M3 SA-SVM"]
WARNA = alt.Scale(domain=METODE, range=["#7f7f7f", "#d55e00", "#0072b2"])

st.set_page_config(page_title="Seleksi Fitur GA & SA pada SVM", page_icon="🧬", layout="wide")


# ---------------------------------------------------------------- muat hasil eksperimen
@st.cache_data
def muat_hasil():
    return dict(
        uji=pd.read_csv(HASIL / "hasil_uji_per_seed.csv"),
        cv=pd.read_csv(HASIL / "hasil_cv_per_seed.csv"),
        tuning=pd.read_csv(HASIL / "tuning_parameter.csv"),
        frek=pd.read_csv(HASIL / "frekuensi_fitur.csv"),
        konv=pd.read_csv(HASIL / "konvergensi.csv"),
        akhir=pd.read_csv(HASIL / "model_akhir_cv_terbaik.csv"),
    )


@st.cache_resource
def muat_data(nama):
    return core.load_dataset(nama, DATA)


H = muat_hasil()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🧬 GA & SA pada SVM-RBF")
ds = st.sidebar.selectbox("Dataset", ["Sonar", "HCC"],
                          format_func=lambda x: {"Sonar": "Sonar (208 × 60)", "HCC": "HCC Survival (165 × 49)"}[x])
info = {
    "Sonar": "Sinyal sonar dari 60 pita frekuensi. Kelas positif = **Mine** (111 dari 208). Data latih 166, uji 42.",
    "HCC": "Data klinis 165 pasien kanker hati (sekitar 10% nilai hilang). Kelas positif = **meninggal dalam 1 tahun** "
           "(63 dari 165). Data latih 132, uji 33.",
}
st.sidebar.markdown(info[ds])
st.sidebar.divider()
st.sidebar.markdown(
    "**Pengaturan eksperimen**\n"
    "- Fitness: rata-rata akurasi 5-fold CV (data latih)\n"
    "- Seri < 0,001 → fitur lebih sedikit\n"
    "- C ∈ [0,01; 128], γ ∈ [0,001; 5]\n"
    "- 200 evaluasi per run, 5 seed\n"
    "- Split stratified 80:20 (seed 42)"
)

st.title("Seleksi Fitur dengan GA dan SA pada SVM-RBF")
st.caption(f"Dataset: **{ds}** · M1 random search (semua fitur) vs M2 GA-SVM vs M3 SA-SVM (multi-start + restart)")

uji = H["uji"][H["uji"].dataset == ds]
cv = H["cv"][H["cv"].dataset == ds]

tabs = st.tabs(["📊 Ringkasan", "📈 Konvergensi", "🧩 Seleksi fitur", "🔍 Per seed", "⚙️ Tuning",
                "▶️ Coba sendiri", "ℹ️ Tentang"])

# ---------------------------------------------------------------- 1. ringkasan
with tabs[0]:
    agg = uji.groupby("metode").agg(
        F_cv=("F_cv", "mean"), F_cv_sd=("F_cv", "std"), n_fitur=("n_fitur", "mean"),
        reduksi=("reduksi_pct", "mean"), akurasi=("akurasi", "mean"), akurasi_sd=("akurasi", "std"),
        F1=("F1", "mean"), F1_sd=("F1", "std"), recall=("recall", "mean"),
        bal=("balanced_acc", "mean"), waktu=("waktu_s", "mean")).reindex(METODE)

    cols = st.columns(3)
    for c, m in zip(cols, METODE):
        r = agg.loc[m]
        c.subheader(m)
        c.metric("Akurasi CV (latih)", f"{r.F_cv:.3f}", f"± {r.F_cv_sd:.3f}", delta_color="off")
        c.metric("Akurasi uji", f"{r.akurasi:.3f}", f"± {r.akurasi_sd:.3f}", delta_color="off")
        c.metric("Jumlah fitur", f"{r.n_fitur:.1f}", f"reduksi {r.reduksi:.0f}%", delta_color="off")

    st.markdown("#### Rata-rata ± sd dari 5 seed")
    tabel = pd.DataFrame({
        "Akurasi CV": agg.F_cv.map("{:.3f}".format) + " ± " + agg.F_cv_sd.map("{:.3f}".format),
        "Jumlah fitur": agg.n_fitur.map("{:.1f}".format),
        "Reduksi (%)": agg.reduksi.map("{:.1f}".format),
        "Akurasi uji": agg.akurasi.map("{:.3f}".format) + " ± " + agg.akurasi_sd.map("{:.3f}".format),
        "F1 uji": agg.F1.map("{:.3f}".format) + " ± " + agg.F1_sd.map("{:.3f}".format),
        "Recall uji": agg.recall.map("{:.3f}".format),
        "Balanced acc. uji": agg.bal.map("{:.3f}".format),
        "Waktu per run (s)": agg.waktu.map("{:.1f}".format),
    })
    st.dataframe(tabel, width="stretch")

    metrik = st.radio("Metrik pada grafik", ["F_cv", "akurasi", "F1", "recall", "balanced_acc"], horizontal=True,
                      format_func=lambda x: {"F_cv": "Akurasi CV", "akurasi": "Akurasi uji", "F1": "F1 uji",
                                             "recall": "Recall uji", "balanced_acc": "Balanced acc. uji"}[x])
    base = alt.Chart(uji).encode(x=alt.X("metode:N", sort=METODE, title=None))
    batang = base.mark_bar(opacity=0.35).encode(y=alt.Y(f"mean({metrik}):Q", title=metrik,
                                                         scale=alt.Scale(zero=False)),
                                                 color=alt.Color("metode:N", scale=WARNA, legend=None))
    titik = base.mark_circle(size=70).encode(y=f"{metrik}:Q", color=alt.Color("metode:N", scale=WARNA, legend=None),
                                             tooltip=["seed", alt.Tooltip(f"{metrik}:Q", format=".3f"), "n_fitur"])
    st.altair_chart((batang + titik).properties(height=320), width="stretch")
    st.caption("Batang = rata-rata 5 seed; titik = tiap seed.")

    st.info("Di CV, GA dan SA lebih tinggi daripada random search dengan sekitar separuh fitur. Di data uji "
            "keunggulan itu tidak terbawa: data uji sangat kecil (Sonar 42, HCC 33 sampel), dan memilih satu subset "
            "dari ratusan kandidat dengan lipatan CV yang sama membuat akurasi CV cenderung terlalu optimis.")

# ---------------------------------------------------------------- 2. konvergensi
with tabs[1]:
    k = H["konv"][H["konv"].dataset == ds]
    per_seed = st.checkbox("Tampilkan tiap seed", value=True)
    rata = k.groupby(["metode", "evaluasi"], as_index=False).F_terbaik.mean()
    garis = alt.Chart(rata).mark_line(strokeWidth=3).encode(
        x=alt.X("evaluasi:Q", title="Jumlah evaluasi fitness"),
        y=alt.Y("F_terbaik:Q", title="Akurasi CV terbaik sejauh ini", scale=alt.Scale(zero=False)),
        color=alt.Color("metode:N", scale=WARNA, title="Metode"),
        tooltip=["metode", "evaluasi", alt.Tooltip("F_terbaik:Q", format=".4f")])
    chart = garis
    if per_seed:
        tipis = alt.Chart(k).mark_line(strokeWidth=0.8, opacity=0.35).encode(
            x="evaluasi:Q", y="F_terbaik:Q", color=alt.Color("metode:N", scale=WARNA, legend=None),
            detail="seed:N")
        chart = tipis + garis
    st.altair_chart(chart.properties(height=420), width="stretch")
    st.caption("Garis tebal = rata-rata 5 seed; garis tipis = tiap seed. Kurva yang naik lebih cepat berarti lebih "
               "efisien; bagian yang mendatar berarti pencarian sudah konvergen.")

# ---------------------------------------------------------------- 3. seleksi fitur
with tabs[2]:
    f = H["frek"][H["frek"].dataset == ds].melt(id_vars=["dataset", "fitur"], var_name="metode",
                                                  value_name="frekuensi")
    urutan = muat_data(ds)["names"]
    heat = alt.Chart(f).mark_rect().encode(
        x=alt.X("fitur:N", sort=urutan, title=None, axis=alt.Axis(labelAngle=-90)),
        y=alt.Y("metode:N", title=None),
        color=alt.Color("frekuensi:Q", scale=alt.Scale(scheme="blues", domain=[0, 5]),
                        title="Terpilih (dari 5 seed)"),
        tooltip=["fitur", "metode", "frekuensi"])
    st.altair_chart(heat.properties(height=180), width="stretch")

    c1, c2 = st.columns(2)
    wide = H["frek"][H["frek"].dataset == ds]
    for c, m in zip((c1, c2), ["M2 GA-SVM", "M3 SA-SVM"]):
        inti = wide[wide[m] >= 4].fitur.tolist()
        c.markdown(f"**Fitur inti {m}** (terpilih ≥ 4 dari 5 seed): {len(inti)} fitur")
        c.write(", ".join(inti) if inti else "–")
    sama = set(wide[wide["M2 GA-SVM"] >= 4].fitur) & set(wide[wide["M3 SA-SVM"] >= 4].fitur)
    st.success(f"Fitur inti yang dipilih GA **dan** SA: {', '.join(sorted(sama)) if sama else 'tidak ada'}")

    st.markdown("#### Subset terpilih tiap run")
    st.dataframe(cv[cv.metode != "M1 Random search"][["metode", "seed", "F_cv", "n_fitur", "C", "gamma", "fitur"]]
                 .round({"F_cv": 4, "C": 3, "gamma": 4}), width="stretch", hide_index=True)

# ---------------------------------------------------------------- 4. per seed
with tabs[3]:
    st.dataframe(uji[["metode", "seed", "F_cv", "n_fitur", "akurasi", "precision", "recall", "F1", "balanced_acc",
                      "TP", "FP", "FN", "TN", "waktu_s"]].round(3), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    m = c1.selectbox("Metode", METODE)
    s = c2.selectbox("Seed", sorted(uji.seed.unique()))
    r = uji[(uji.metode == m) & (uji.seed == s)].iloc[0]
    d = muat_data(ds)
    cm = pd.DataFrame([[r.TP, r.FN], [r.FP, r.TN]],
                      index=[f"Aktual {d['pos']}", f"Aktual {d['neg']}"],
                      columns=[f"Prediksi {d['pos']}", f"Prediksi {d['neg']}"])
    st.markdown(f"**Confusion matrix data uji** — {m}, seed {s}")
    st.table(cm)
    st.markdown("**Model akhir tiap metode** (run dengan akurasi CV tertinggi)")
    st.dataframe(H["akhir"][H["akhir"].dataset == ds].drop(columns="dataset").round(3),
                 width="stretch", hide_index=True)

# ---------------------------------------------------------------- 5. tuning
with tabs[4]:
    t = H["tuning"][H["tuning"].dataset == ds].copy()
    st.markdown("Parameter diuji **satu per satu** (parameter lain di nilai tengah), seed tuning 100–104. "
                "Nilai terpilih = rata-rata akurasi CV tertinggi.")
    for meth in ["GA", "SA"]:
        sub = t[t.method == meth]
        st.markdown(f"#### {meth}: terpilih " + ", ".join(
            f"{p} = {v:g}" for p, v in sub[sub.terpilih].set_index("parameter").value.items()))
        ch = alt.Chart(sub).mark_bar().encode(
            x=alt.X("value:N", title="Nilai"), y=alt.Y("F_mean:Q", title="Rata-rata akurasi CV",
                                                       scale=alt.Scale(zero=False)),
            color=alt.Color("terpilih:N", scale=alt.Scale(domain=[True, False], range=["#d55e00", "#bbbbbb"]),
                            legend=None),
            column=alt.Column("parameter:N", title=None),
            tooltip=["parameter", "value", alt.Tooltip("F_mean:Q", format=".4f"),
                     alt.Tooltip("F_sd:Q", format=".4f"), "k_mean"])
        st.altair_chart(ch.properties(width=180, height=220))
    st.dataframe(t.drop(columns="dataset").round(4), width="stretch", hide_index=True)

# ---------------------------------------------------------------- 6. coba sendiri
with tabs[5]:
    st.markdown("Jalankan satu run dengan parameter pilihan Anda. Satu run 200 evaluasi butuh sekitar "
                "5–20 detik, tergantung server.")
    d = muat_data(ds)
    c1, c2, c3 = st.columns(3)
    metode = c1.selectbox("Metode ", METODE, index=1)
    seed = c2.number_input("Seed", 0, 9999, 0)
    budget = c3.slider("Anggaran evaluasi", 50, 200, 200, step=10)
    params = {}
    if metode == "M2 GA-SVM":
        a, b, c = st.columns(3)
        params["Pc"] = a.select_slider("Pc (crossover)", [0.6, 0.7, 0.8, 0.9, 0.95], 0.7)
        params["Pm"] = b.select_slider("Pm (mutasi per bit)", [0.001, 0.005, 0.01, 0.02, 0.05], 0.02)
        params["pop_size"] = c.select_slider("Populasi", [10, 20, 30, 40], 20)
    elif metode == "M3 SA-SVM":
        a, b, c = st.columns(3)
        params["T0"] = a.select_slider("T0", [0.005, 0.01, 0.05, 0.1, 0.2], 0.01)
        params["alpha"] = b.select_slider("α (pendinginan)", [0.80, 0.85, 0.90, 0.95, 0.99], 0.90)
        params["step"] = c.select_slider("Langkah log10 C/γ", [0.1, 0.25, 0.5, 1.0], 0.25)
        a2, b2 = st.columns(2)
        params["n_init"] = a2.select_slider("Multi-start (titik awal)", [1, 5, 10, 20], 10)
        params["patience"] = b2.select_slider("Restart setelah … tingkat tanpa perbaikan", [4, 8, 12, 1000], 8,
                                              format_func=lambda x: "tanpa restart" if x == 1000 else str(x))

    if st.button("Jalankan", type="primary"):
        bar = st.progress(0.0, text="Mulai…")

        def cb(i, total, best):
            bar.progress(i / total, text=f"Evaluasi {i}/{total} · akurasi CV terbaik {best:.4f}")

        fn = {"M1 Random search": core.run_rs, "M2 GA-SVM": core.run_ga, "M3 SA-SVM": core.run_sa}[metode]
        r = fn(d, int(seed), budget=budget, callback=cb, **params)
        ev = core.evaluate_test(d, r["best"])
        b = r["best"]
        st.success(f"Selesai dalam {r['time']:.1f} s" + (f" · {r['restarts']} restart" if "restarts" in r else ""))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Akurasi CV", f"{b['F']:.4f}")
        m2.metric("Akurasi uji", f"{ev['akurasi']:.3f}")
        m3.metric("F1 uji", f"{ev['F1']:.3f}")
        m4.metric("Jumlah fitur", f"{b['k']} / {d['n_feat']}")
        st.write(f"C = {10 ** b['logC']:.4g}, γ = {10 ** b['logG']:.4g}")
        st.write("**Fitur terpilih:** " + ", ".join(np.array(d["names"])[b["mask"]]))
        st.line_chart(pd.DataFrame({"Akurasi CV terbaik": r["hist"]},
                                   index=pd.RangeIndex(1, len(r["hist"]) + 1, name="evaluasi")))
        st.table(pd.DataFrame([[ev["TP"], ev["FN"]], [ev["FP"], ev["TN"]]],
                              index=[f"Aktual {d['pos']}", f"Aktual {d['neg']}"],
                              columns=[f"Prediksi {d['pos']}", f"Prediksi {d['neg']}"]))

# ---------------------------------------------------------------- 7. tentang
with tabs[6]:
    st.markdown("""
### Rancangan
| Kode | Metode | Fitur | Parameter (C, γ) |
|---|---|---|---|
| M1 | Random search | semua fitur | 200 pasang acak log-uniform |
| M2 | GA-SVM | dipilih GA | dicari bersamaan |
| M3 | SA-SVM | dipilih SA | dicari bersamaan |

**GA:** kromosom = n bit fitur + 12 bit log₁₀C + 12 bit log₁₀γ; populasi 20; seleksi roulette; crossover dua titik;
mutasi bit; elitism 1 individu.

**SA:** solusi = mask fitur + log₁₀C + log₁₀γ; multi-start 10 titik; tetangga 50% balik 1 bit fitur, 25% geser C,
25% geser γ; kriteria Metropolis; pendinginan geometrik; restart ke solusi terbaik bila 8 tingkat suhu tanpa perbaikan.

**Evaluasi:** akurasi, precision, recall, F1, balanced accuracy, confusion matrix di data uji; jumlah fitur dan
reduksi; frekuensi fitur terpilih dalam 5 seed; kurva konvergensi.

### Rujukan
- Ding, S. & Chen, L. (2010). Intelligent Optimization Methods for High-Dimensional Data Classification for Support
  Vector Machines. *Intelligent Information Management* 2(6), 354–364. https://doi.org/10.4236/iim.2010.26043
- Gaspar, P., Carbonell, J. & Oliveira, J. L. (2012). On the parameter optimization of Support Vector Machines for
  binary classification. *Journal of Integrative Bioinformatics* 9(3), 33–43. https://doi.org/10.1515/jib-2012-201

### Data (UCI Machine Learning Repository, CC BY 4.0)
- Sejnowski, T. & Gorman, R. (1988). Connectionist Bench (Sonar, Mines vs. Rocks). https://doi.org/10.24432/C5T01Q
- Santos, M. S., Abreu, P. H., García-Laencina, P. J., Simão, A. & Carvalho, A. (2015). HCC Survival.
  https://doi.org/10.24432/C5TS4S
""")
