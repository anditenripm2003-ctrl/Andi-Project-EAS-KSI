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

## Tab dashboard

- **Ringkasan**: rata-rata ± sd dari 5 seed (akurasi CV, akurasi/F1/recall uji, jumlah fitur, waktu).
- **Konvergensi**: akurasi CV terbaik sejauh ini terhadap jumlah evaluasi.
- **Seleksi fitur**: frekuensi tiap fitur terpilih dalam 5 seed, fitur inti GA dan SA.
- **Per seed**: hasil uji tiap run dan confusion matrix.
- **Tuning**: hasil tuning parameter GA (Pc, Pm) dan SA (T0, α, langkah).
- **Coba sendiri**: menjalankan satu run GA/SA/random search dengan parameter pilihan.
- **Tentang**: rancangan, rujukan, dan sumber data.

Hasil di tab selain "Coba sendiri" dibaca dari folder `hasil/` dan tidak dihitung ulang.
