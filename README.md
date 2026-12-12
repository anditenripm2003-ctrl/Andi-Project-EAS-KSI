# Dashboard: Seleksi Fitur dengan GA dan SA pada SVM-RBF

Dashboard Streamlit untuk hasil eksperimen seleksi fitur wrapper (GA-SVM dan SA-SVM) dibandingkan dengan
SVM random search pada data UCI Sonar dan HCC Survival.

## Isi folder

```
app.py               # aplikasi Streamlit
ga_sa_svm.py         # algoritma (sama dengan notebook): data, fitness, RS, GA, SA, evaluasi uji
requirements.txt     # paket yang dibutuhkan
.streamlit/config.toml
data/                # sonar.all-data, hcc-data.txt (UCI, CC BY 4.0)
hasil/               # hasil eksperimen dari notebook (CSV)
```

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru, lalu unggah **seluruh isi folder ini** (termasuk folder `data/`, `hasil/`
   dan `.streamlit/`).
2. Buka https://share.streamlit.io, masuk dengan akun GitHub, pilih **Create app**.
3. Pilih repository dan branch, isi **Main file path** dengan `app.py`, lalu **Deploy**.
4. Tunggu beberapa menit sampai paket dari `requirements.txt` selesai dipasang.

## Halaman dashboard

Menu utama berbentuk pill di bagian atas; dataset dan metode yang ditampilkan dipilih di sidebar
(kartu dataset: jumlah sampel dan fitur, komposisi kelas, pembagian latih/uji).

- **Overview**: KPI utama, kartu tiap metode (ring akurasi CV / uji / F1, bar fitur), dumbbell akurasi CV vs uji,
  trade-off akurasi CV terhadap jumlah fitur, dan tiga kartu insight: arti angka 200, batas atas SVM semua fitur
  (SVM bawaan vs grid rapat 30 × 30 vs random search), serta perubahan dari CV ke data uji.
- **Convergence**: garis rata-rata 5 run; pita min–maks dan garis tiap run bisa dinyalakan lewat toggle.
  Tabel di titik evaluasi 25/50/100/200 dengan progress bar, badge +Δ, kapsul nilai tertinggi, dan sparkline.
- **Model Evaluation**: confusion matrix berbentuk puzzle (benar = terang, salah = gelap bergaris silang),
  C dan γ dalam kartu kutipan, ring akurasi/precision/recall/F1, barcode fitur terpilih, fitur inti bersama.
- **Hyperparameter Tuning**: lanskap random search (C, γ) untuk SVM, lollipop akurasi CV tiap kandidat untuk
  GA dan SA, dan kombinasi terbaik sebagai keping puzzle.
- **Simulation**: menjalankan satu run dengan parameter pilihan.
- **Methodology**: alur penelitian, fungsi objektif, dan ilustrasi langkah demi langkah SVM, GA-SVM, SA-SVM
  dengan angka sungguhan, termasuk evolusi populasi GA dan lintasan lengkap SA.

Palet: emerald `#34d399` (SVM), warm gold `#fbbf24` (GA-SVM), coral red `#fb7185` (SA-SVM) di tema gelap,
font Inter.

File hasil tambahan (dibuat dari modul yang sama dengan notebook): `rs_lanskap_*.csv` (200 sampel random search
run 1), `evaluasi_svm.json` (cek SVM bawaan dan grid 30 × 30), `jejak_ga.csv`, `jejak_sa.csv`,
`jejak_sa_restart.json` (lintasan run 1 dengan parameter terbaik).

Catatan: di file `hasil/`, metode pembanding tercatat sebagai "M1 Random search"; di dashboard ditampilkan sebagai SVM.
