# Klasifikasi Kondisi Cuaca Maritim & Rekomendasi Melaut (Sulawesi Tenggara)

Proyek ini mengklasifikasikan kondisi cuaca maritim (**Aman**, **Waspada**, **Berbahaya**) menggunakan **LightGBM** dan **Support Vector Machine (SVM)**, lalu melanjutkan hasilnya ke rekomendasi melaut berbasis **Forward Chaining** untuk perairan Sulawesi Tenggara.

## Data & Aturan Pelabelan
- **Data Latih:** `5.107` baris data cuaca maritim.
- **Data Uji Sulawesi Tenggara:** `686` baris data.
- **Ambang Kategori:**
  - **Berbahaya:** tinggi gelombang `>= 2,5 m` atau kecepatan angin `>= 17,2 m/s`
  - **Waspada:** tinggi gelombang `>= 1,25 m` atau kecepatan angin `>= 10,8 m/s`
  - **Aman:** selain kondisi di atas

## Hasil Uji pada Data Uji Sultra
- **LightGBM:** akurasi **99,42%** (digunakan sebagai model klasifikasi utama pada alur rekomendasi).
- **SVM (setelah perbaikan):** akurasi **~90,96%** setelah menggunakan `StandardScaler`, `class_weight="balanced"`, serta mengecualikan fitur non-generalisasi (`latitude`, `longitude`, `records`) meningkat dari evaluasi awal SVM (`0,00%`) yang sebelumnya cenderung memprediksi ke satu kelas akibat pergeseran distribusi fitur dan ketidakseimbangan kelas.

## Rekomendasi Melaut (Forward Chaining)
Hasil status cuaca dari model klasifikasi dipadukan dengan konteks operasional di perairan Sulawesi Tenggara melalui mesin inferensi *forward chaining* (`R1`–`R14`) untuk menghasilkan rekomendasi:
- **Aman Melaut**
- **Melaut Terbatas**
- **Tunda Melaut**

## Streamlit
- **Streamlit:** `https://klasifikasi-cuaca-maritim-sultra.streamlit.app`

## Catatan Penggunaan
- Sistem ini dirancang sebagai alat bantu informasi dan simulasi rekomendasi melaut; keputusan akhir di lapangan tetap perlu menyesuaikan kondisi aktual setempat serta informasi resmi instansi maritim/meteorologi.
- Alat bantu kecerdasan buatan (AI) dimanfaatkan untuk membantu penulisan kode program dan , sementara pengolahan data, pengujian model, dan peninjauan akhir dilakukan oleh pengembang.
