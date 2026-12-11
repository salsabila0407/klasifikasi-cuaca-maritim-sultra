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
- **LightGBM:** akurasi **99,42%**.
- **SVM:** akurasi **0,00%** (seluruh data uji diprediksi ke satu kelas akibat pergeseran distribusi data / batas keputusan model pada data baru).
