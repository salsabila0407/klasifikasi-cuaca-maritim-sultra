# Klasifikasi Kondisi Cuaca Maritim & Rekomendasi Melaut (Sulawesi Tenggara)

Proyek ini mengklasifikasikan kondisi cuaca maritim (**Aman**, **Waspada**, **Berbahaya**) menggunakan **LightGBM** dan **Support Vector Machine (SVM)**, lalu melanjutkan hasilnya ke rekomendasi melaut berbasis **Forward Chaining** untuk perairan Sulawesi Tenggara.

## Data & Aturan Pelabelan
- **Data Latih:** `5.107` baris data cuaca maritim.
- **Data Uji Sulawesi Tenggara:** `686` baris data.
- **Ambang Kategori:**
  - **Berbahaya:** tinggi gelombang `>= 2,5 m` atau kecepatan angin `>= 17,2 m/s`
  - **Waspada:** tinggi gelombang `>= 1,25 m` atau kecepatan angin `>= 10,8 m/s`
  - **Aman:** selain kondisi di atas
- **Catatan Konteks Sultra:** Pada data uji Sultra (`686` baris), nilai tertinggi yang tercatat adalah tinggi gelombang `~1,55 m` (median `~0,44 m`) dan kecepatan angin `15,50 m/s` (median `9,11 m/s`). Karena ambang di atas berasal dari aturan awal dataset, kalibrasi ambang khusus perairan Sultra menjadi catatan pengembangan selanjutnya.

## Hasil Uji pada Data Uji Sultra
- **LightGBM:** akurasi **99,42%**.
- **SVM:** akurasi **0,00%** (seluruh data uji diprediksi ke satu kelas akibat pergeseran distribusi data / batas keputusan model pada data baru).
