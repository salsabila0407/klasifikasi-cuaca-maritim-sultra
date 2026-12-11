import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import lightgbm as lgb

st.set_page_config(
    page_title="Klasifikasi Cuaca Maritim & Rekomendasi Melaut",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #f8fafc;
        color: #0f172a;
      }
      .t10-header {
        font-family: 'Segoe UI', Arial, sans-serif;
        background: #0369a1;
        color: #ffffff;
        padding: 16px 18px;
        border-radius: 10px;
        margin-bottom: 12px;
      }
      .t10-judul {
        font-size: 18px;
        font-weight: 700;
        color: #ffffff;
      }
      .t10-sub {
        font-size: 12.5px;
        color: #e0f2fe;
        margin-top: 3px;
      }
      .t10-kartu-hasil {
        font-family: 'Segoe UI', Arial, sans-serif;
        background: #f0f7ff;
        color: #0f172a;
        padding: 15px 18px;
        border-radius: 10px;
        margin-top: 12px;
        border: 1px solid #bae6fd;
        border-left: 5px solid #0284c7;
      }
      .t10-meta {
        font-size: 13px;
        color: #334155;
        margin-top: 6px;
      }
      .t10-rek {
        margin-top: 10px;
        font-size: 14px;
        color: #0f172a;
      }
      .t10-ket {
        margin-top: 8px;
        padding: 10px 12px;
        background: #ffffff;
        border: 1px solid #bae6fd;
        border-radius: 8px;
        font-size: 13px;
        color: #1e293b;
        line-height: 1.45;
      }
      button[kind="primary"] {
        background-color: #0284c7 !important;
        border-color: #0284c7 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
      }
      button[kind="primary"]:hover {
        background-color: #0369a1 !important;
        border-color: #0369a1 !important;
        color: #ffffff !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

fitur_terpilih = [
    "latitude",
    "longitude",
    "records",
    "avg_water_temp",
    "avg_air_temp",
    "max_wind_speed",
    "avg_wave_height",
    "avg_temp_anomaly",
    "selisih_suhu_air_udara",
]

label_balik = {0: "Aman", 1: "Waspada", 2: "Berbahaya"}
label_ke_kode = {"Aman": 0, "Waspada": 1, "Berbahaya": 2}

KETERANGAN_REK = {
    "Aman Melaut": (
        "Kondisi relatif mendukung untuk melaut sesuai zona, armada, dan"
        " waktu yang dipilih."
    ),
    "Melaut Terbatas": (
        "Boleh melaut dengan pembatasan jarak/area (utamakan perairan"
        " terlindung), pantau cuaca ketat, dan perhatikan keselamatan."
    ),
    "Tunda Melaut": (
        "Disarankan tidak melaut dulu karena risiko gelombang/angin atau"
        " kerentanan armada/zona/waktu terlalu tinggi."
    ),
}

PRESET_T10 = {
    "Aman (Teluk/Pesisir)": {
        "lat": -4.02,
        "lon": 122.62,
        "rec": 420,
        "wtemp": 29.2,
        "atemp": 28.6,
        "anom": 0.2,
        "wind": 6.5,
        "wave": 0.6,
        "armada": "Kapal Motor",
        "zona": "Perairan Teluk/Pesisir",
        "waktu": "Siang",
    },
    "Waspada (Perairan Lepas)": {
        "lat": -4.35,
        "lon": 122.95,
        "rec": 500,
        "wtemp": 28.2,
        "atemp": 27.1,
        "anom": 0.3,
        "wind": 14.2,
        "wave": 1.6,
        "armada": "Ketinting/Sampan",
        "zona": "Perairan Lepas",
        "waktu": "Siang",
    },
    "Berbahaya (Perairan Lepas)": {
        "lat": -5.35,
        "lon": 123.10,
        "rec": 680,
        "wtemp": 27.8,
        "atemp": 25.8,
        "anom": 0.6,
        "wind": 24.5,
        "wave": 3.2,
        "armada": "Kapal >5 GT",
        "zona": "Perairan Lepas",
        "waktu": "Malam",
    },
}

basis_aturan = [
    {
        "id": "R1",
        "kondisi": lambda f: f["kondisi_cuaca"] == "Berbahaya" and f["zona_perairan"] == "Perairan Lepas",
        "deskripsi": "IF kondisi_cuaca == Berbahaya AND zona == Perairan Lepas THEN Tunda Melaut",
        "rekomendasi": "Tunda Melaut",
    },
    {
        "id": "R2",
        "kondisi": lambda f: f["kondisi_cuaca"] == "Berbahaya",
        "deskripsi": "IF kondisi_cuaca == Berbahaya THEN Tunda Melaut",
        "rekomendasi": "Tunda Melaut",
    },

    {
        "id": "R3",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Ketinting/Sampan"
            and f["zona_perairan"] == "Perairan Lepas"
        ),
        "deskripsi": "IF Waspada AND Ketinting/Sampan AND Perairan Lepas THEN Tunda Melaut",
        "rekomendasi": "Tunda Melaut",
    },
    {
        "id": "R4",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Ketinting/Sampan"
            and f["waktu_melaut"] == "Malam"
        ),
        "deskripsi": "IF Waspada AND Ketinting/Sampan AND Malam THEN Tunda Melaut",
        "rekomendasi": "Tunda Melaut",
    },
    {
        "id": "R5",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Ketinting/Sampan"
            and f.get("musim_sultra") == "Peralihan/Puncak Angin"
        ),
        "deskripsi": "IF Waspada AND Ketinting/Sampan AND Peralihan/Puncak Angin THEN Tunda Melaut",
        "rekomendasi": "Tunda Melaut",
    },
    {
        "id": "R6",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Ketinting/Sampan"
            and f["zona_perairan"] == "Perairan Teluk/Pesisir"
            and f["waktu_melaut"] in ["Pagi", "Siang"]
            and f.get("musim_sultra") == "Normal"
        ),
        "deskripsi": "IF Waspada AND Ketinting/Sampan AND Teluk/Pesisir AND Pagi/Siang AND Normal THEN Melaut Terbatas",
        "rekomendasi": "Melaut Terbatas",
    },

    {
        "id": "R7",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Kapal Motor"
            and f["zona_perairan"] == "Perairan Lepas"
            and f.get("musim_sultra") == "Peralihan/Puncak Angin"
        ),
        "deskripsi": "IF Waspada AND Kapal Motor AND Perairan Lepas AND Peralihan/Puncak Angin THEN Tunda Melaut",
        "rekomendasi": "Tunda Melaut",
    },
    {
        "id": "R8",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Kapal Motor"
            and f["waktu_melaut"] == "Malam"
            and f.get("musim_sultra") == "Peralihan/Puncak Angin"
        ),
        "deskripsi": "IF Waspada AND Kapal Motor AND Malam AND Peralihan/Puncak Angin THEN Tunda Melaut",
        "rekomendasi": "Tunda Melaut",
    },
    {
        "id": "R9",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Kapal Motor"
            and f["zona_perairan"] == "Perairan Lepas"
            and f.get("musim_sultra") == "Normal"
        ),
        "deskripsi": "IF Waspada AND Kapal Motor AND Perairan Lepas AND Normal THEN Melaut Terbatas",
        "rekomendasi": "Melaut Terbatas",
    },
    {
        "id": "R10",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Kapal Motor"
            and f["zona_perairan"] == "Perairan Teluk/Pesisir"
        ),
        "deskripsi": "IF Waspada AND Kapal Motor AND Perairan Teluk/Pesisir THEN Melaut Terbatas",
        "rekomendasi": "Melaut Terbatas",
    },

    {
        "id": "R11",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Kapal >5 GT"
            and f["zona_perairan"] == "Perairan Teluk/Pesisir"
        ),
        "deskripsi": "IF Waspada AND Kapal >5 GT AND Perairan Teluk/Pesisir THEN Melaut Terbatas",
        "rekomendasi": "Melaut Terbatas",
    },
    {
        "id": "R12",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Kapal >5 GT"
            and f["zona_perairan"] == "Perairan Lepas"
        ),
        "deskripsi": "IF Waspada AND Kapal >5 GT AND Perairan Lepas THEN Melaut Terbatas",
        "rekomendasi": "Melaut Terbatas",
    },

    {
        "id": "R13",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Aman"
            and f["jenis_armada"] == "Ketinting/Sampan"
            and f["zona_perairan"] == "Perairan Lepas"
        ),
        "deskripsi": "IF Aman AND Ketinting/Sampan AND Perairan Lepas THEN Melaut Terbatas",
        "rekomendasi": "Melaut Terbatas",
    },
    {
        "id": "R14",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Aman"
            and f["jenis_armada"] == "Ketinting/Sampan"
            and f["waktu_melaut"] == "Malam"
        ),
        "deskripsi": "IF Aman AND Ketinting/Sampan AND Malam THEN Melaut Terbatas",
        "rekomendasi": "Melaut Terbatas",
    },
    {
        "id": "R15",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Aman"
            and f["jenis_armada"] == "Ketinting/Sampan"
            and f["zona_perairan"] == "Perairan Teluk/Pesisir"
            and f["waktu_melaut"] in ["Pagi", "Siang"]
        ),
        "deskripsi": "IF Aman AND Ketinting/Sampan AND Teluk/Pesisir AND Pagi/Siang THEN Aman Melaut",
        "rekomendasi": "Aman Melaut",
    },

    {
        "id": "R16",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Aman"
            and f["jenis_armada"] == "Kapal Motor"
            and f["zona_perairan"] == "Perairan Teluk/Pesisir"
        ),
        "deskripsi": "IF Aman AND Kapal Motor AND Perairan Teluk/Pesisir THEN Aman Melaut",
        "rekomendasi": "Aman Melaut",
    },
    {
        "id": "R17",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Aman"
            and f["jenis_armada"] == "Kapal Motor"
            and f["zona_perairan"] == "Perairan Lepas"
            and f.get("musim_sultra") == "Normal"
        ),
        "deskripsi": "IF Aman AND Kapal Motor AND Perairan Lepas AND Normal THEN Aman Melaut",
        "rekomendasi": "Aman Melaut",
    },
    {
        "id": "R18",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Aman"
            and f["jenis_armada"] == "Kapal >5 GT"
            and f["zona_perairan"] == "Perairan Teluk/Pesisir"
        ),
        "deskripsi": "IF Aman AND Kapal >5 GT AND Perairan Teluk/Pesisir THEN Aman Melaut",
        "rekomendasi": "Aman Melaut",
    },
    {
        "id": "R19",
        "kondisi": lambda f: (
            f["kondisi_cuaca"] == "Aman"
            and f["jenis_armada"] == "Kapal >5 GT"
            and f["zona_perairan"] == "Perairan Lepas"
        ),
        "deskripsi": "IF Aman AND Kapal >5 GT AND Perairan Lepas THEN Aman Melaut",
        "rekomendasi": "Aman Melaut",
    },
    {
        "id": "R20",
        "kondisi": lambda f: (
            f.get("wilayah_sultra") == "Antarpulau/Kepulauan Sultra"
            and f["kondisi_cuaca"] == "Waspada"
            and f["jenis_armada"] == "Ketinting/Sampan"
        ),
        "deskripsi": "IF wilayah == Antarpulau/Kepulauan Sultra AND Waspada AND Ketinting/Sampan THEN Tunda Melaut",
        "rekomendasi": "Tunda Melaut",
    },
]


def forward_chaining_rekomendasi(fakta_awal, aturan_list=basis_aturan):
    fakta = dict(fakta_awal)
    aturan_terpicu = []
    rekomendasi_terpicu = []

    prioritas_rekomendasi = {
        "Tunda Melaut": 3,
        "Melaut Terbatas": 2,
        "Aman Melaut": 1,
    }

    for aturan in aturan_list:
        if aturan["kondisi"](fakta):
            rek = aturan["rekomendasi"]
            rekomendasi_terpicu.append(rek)
            aturan_terpicu.append({
                "id": aturan["id"],
                "deskripsi": aturan["deskripsi"],
                "rekomendasi": rek,
            })

    if not aturan_terpicu:
        if fakta.get("kondisi_cuaca") == "Berbahaya":
            rek_dasar = "Tunda Melaut"
        elif fakta.get("kondisi_cuaca") == "Waspada":
            rek_dasar = "Melaut Terbatas"
        else:
            rek_dasar = "Aman Melaut"

        rekomendasi_terpicu.append(rek_dasar)
        aturan_terpicu.append({
            "id": "R_DASAR",
            "deskripsi": "Aturan dasar berdasarkan kondisi cuaca yang teridentifikasi",
            "rekomendasi": rek_dasar,
        })

    rekomendasi_terbaik = max(
        rekomendasi_terpicu,
        key=lambda r: prioritas_rekomendasi.get(r, 0),
    )
    fakta["rekomendasi_melaut"] = rekomendasi_terbaik

    return {
        "rekomendasi": rekomendasi_terbaik,
        "daftar_rekomendasi": rekomendasi_terpicu,
        "aturan_terpicu": aturan_terpicu,
        "fakta_akhir": fakta,
    }


def tentukan_konteks_sultra_input(zona, angin, gelombang):
    if zona == "Perairan Teluk/Pesisir":
        wilayah = "Teluk Kendari/Pesisir Sultra"
    else:
        wilayah = "Antarpulau/Kepulauan Sultra"

    if float(angin) >= 11.0 or float(gelombang) >= 0.8:
        musim = "Peralihan/Puncak Angin"
    else:
        musim = "Normal"

    return wilayah, musim


@st.cache_resource
def muat_model_dan_scaler():
    if (
        os.path.exists("model_lgbm.joblib")
        and os.path.exists("model_svm.joblib")
        and os.path.exists("scaler.joblib")
    ):
        return (
            joblib.load("model_lgbm.joblib"),
            joblib.load("model_svm.joblib"),
            joblib.load("scaler.joblib"),
        )

    jalur_data = None
    for kandidat in [
        "Dataset/3. data_fitur_cuaca_maritim.csv",
        "Dataset/2. data_bersih_cuaca_maritim.csv",
    ]:
        if os.path.exists(kandidat):
            jalur_data = kandidat
            break

    if jalur_data is None:
        return None, None, None

    df = pd.read_csv(jalur_data).copy()
    if "selisih_suhu_air_udara" not in df.columns and {
        "avg_water_temp",
        "avg_air_temp",
    }.issubset(df.columns):
        df["selisih_suhu_air_udara"] = df["avg_water_temp"] - df["avg_air_temp"]

    if "kondisi_cuaca_maritim" in df.columns:
        y_raw = df["kondisi_cuaca_maritim"]
        y = y_raw.map(label_ke_kode).fillna(y_raw).astype(int)
    elif {"avg_wave_height", "max_wind_speed"}.issubset(df.columns):
        y = np.where(
            (df["avg_wave_height"] >= 2.5) | (df["max_wind_speed"] >= 17.2),
            2,
            np.where(
                (df["avg_wave_height"] >= 1.25) | (df["max_wind_speed"] >= 10.8),
                1,
                0,
            ),
        )
    else:
        return None, None, None

    X = df[fitur_terpilih].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model_lgbm = lgb.LGBMClassifier(random_state=42, verbose=-1)
    model_lgbm.fit(X, y)

    model_svm = SVC(kernel="rbf", random_state=42)
    model_svm.fit(X_scaled, y)

    return model_lgbm, model_svm, scaler


def jalankan_sistem_lengkap(
    latitude,
    longitude,
    records,
    avg_water_temp,
    avg_air_temp,
    max_wind_speed,
    avg_wave_height,
    avg_temp_anomaly,
    jenis_armada,
    zona_perairan,
    waktu_melaut,
    wilayah_sultra="Teluk Kendari/Pesisir Sultra",
    musim_sultra="Normal",
    model_pilihan="LightGBM",
    model_lgbm=None,
    model_svm=None,
    scaler=None,
):
    selisih_suhu = float(avg_water_temp) - float(avg_air_temp)

    input_df = pd.DataFrame([{
        "latitude": float(latitude),
        "longitude": float(longitude),
        "records": float(records),
        "avg_water_temp": float(avg_water_temp),
        "avg_air_temp": float(avg_air_temp),
        "max_wind_speed": float(max_wind_speed),
        "avg_wave_height": float(avg_wave_height),
        "avg_temp_anomaly": float(avg_temp_anomaly),
        "selisih_suhu_air_udara": selisih_suhu,
    }])[fitur_terpilih]

    if model_lgbm is not None and model_svm is not None and scaler is not None:
        if model_pilihan == "SVM":
            input_svm = scaler.transform(input_df)
            kode_pred = int(model_svm.predict(input_svm)[0])
        else:
            kode_pred = int(model_lgbm.predict(input_df)[0])
        kondisi_prediksi = label_balik.get(kode_pred, "Waspada")
    else:
        if float(avg_wave_height) >= 2.5 or float(max_wind_speed) >= 17.2:
            kondisi_prediksi = "Berbahaya"
        elif float(avg_wave_height) >= 1.25 or float(max_wind_speed) >= 10.8:
            kondisi_prediksi = "Waspada"
        else:
            kondisi_prediksi = "Aman"

    fakta = {
        "kondisi_cuaca": kondisi_prediksi,
        "jenis_armada": jenis_armada,
        "zona_perairan": zona_perairan,
        "waktu_melaut": waktu_melaut,
        "wilayah_sultra": wilayah_sultra,
        "musim_sultra": musim_sultra,
    }

    hasil_fc = forward_chaining_rekomendasi(fakta)
    aturan_ids = [a["id"] for a in hasil_fc["aturan_terpicu"]]

    return {
        "model_digunakan": model_pilihan,
        "kondisi_cuaca_prediksi": kondisi_prediksi,
        "rekomendasi_melaut": hasil_fc["rekomendasi"],
        "aturan_terpicu": aturan_ids,
    }


def terapkan_preset():
    pilihan = st.session_state["skenario_pilih"]
    if pilihan == "Isi Manual":
        st.session_state.update({
            "lat_val": 0.0,
            "lon_val": 0.0,
            "rec_val": 0,
            "wtemp_val": 0.0,
            "atemp_val": 0.0,
            "anom_val": 0.0,
            "wind_val": 0.0,
            "wave_val": 0.0,
        })
    elif pilihan in PRESET_T10:
        p = PRESET_T10[pilihan]
        st.session_state.update({
            "lat_val": float(p["lat"]),
            "lon_val": float(p["lon"]),
            "rec_val": int(p["rec"]),
            "wtemp_val": float(p["wtemp"]),
            "atemp_val": float(p["atemp"]),
            "anom_val": float(p["anom"]),
            "wind_val": float(p["wind"]),
            "wave_val": float(p["wave"]),
            "armada_val": p["armada"],
            "zona_val": p["zona"],
            "waktu_val": p["waktu"],
        })


defaults = {
    "lat_val": 0.0,
    "lon_val": 0.0,
    "rec_val": 0,
    "wtemp_val": 0.0,
    "atemp_val": 0.0,
    "anom_val": 0.0,
    "wind_val": 0.0,
    "wave_val": 0.0,
    "armada_val": "Kapal Motor",
    "zona_val": "Perairan Teluk/Pesisir",
    "waktu_val": "Siang",
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

st.markdown(
    """
    <div class="t10-header">
      <div class="t10-judul">Klasifikasi Cuaca Maritim &amp; Rekomendasi Melaut</div>
      <div class="t10-sub">LightGBM &amp; SVM &bull; Forward Chaining &bull; Sulawesi Tenggara</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.selectbox(
    "Skenario:",
    [
        "Isi Manual",
        "Aman (Teluk/Pesisir)",
        "Waspada (Perairan Lepas)",
        "Berbahaya (Perairan Lepas)",
    ],
    key="skenario_pilih",
    on_change=terapkan_preset,
)

c1, c2, c3 = st.columns(3)
with c1:
    model_pilihan = st.selectbox("Model:", ["LightGBM", "SVM"], index=0)
    records = st.number_input("Records:", step=1, key="rec_val")
    temp_anom = st.number_input("Temp Anom:", step=0.1, format="%.2f", key="anom_val")
    armada = st.selectbox("Armada:", ["Ketinting/Sampan", "Kapal Motor", "Kapal >5 GT"], key="armada_val")

with c2:
    lat = st.number_input("Latitude:", step=0.01, format="%.2f", key="lat_val")
    water_t = st.number_input("Water T:", step=0.1, format="%.2f", key="wtemp_val")
    max_wind = st.number_input("Max Wind:", step=0.1, format="%.2f", key="wind_val")
    zona = st.selectbox("Zona:", ["Perairan Teluk/Pesisir", "Perairan Lepas"], key="zona_val")

with c3:
    lon = st.number_input("Longitude:", step=0.01, format="%.2f", key="lon_val")
    air_t = st.number_input("Air T:", step=0.1, format="%.2f", key="atemp_val")
    wave = st.number_input("Wave (m):", step=0.05, format="%.2f", key="wave_val")
    waktu = st.selectbox("Waktu:", ["Pagi", "Siang", "Malam"], key="waktu_val")

model_lgbm, model_svm, scaler = muat_model_dan_scaler()

if st.button("Jalankan Rekomendasi", type="primary"):
    wilayah_s, musim_s = tentukan_konteks_sultra_input(zona, max_wind, wave)
    res = jalankan_sistem_lengkap(
        latitude=lat,
        longitude=lon,
        records=records,
        avg_water_temp=water_t,
        avg_air_temp=air_t,
        max_wind_speed=max_wind,
        avg_wave_height=wave,
        avg_temp_anomaly=temp_anom,
        jenis_armada=armada,
        zona_perairan=zona,
        waktu_melaut=waktu,
        wilayah_sultra=wilayah_s,
        musim_sultra=musim_s,
        model_pilihan=model_pilihan,
        model_lgbm=model_lgbm,
        model_svm=model_svm,
        scaler=scaler,
    )

    kondisi = res["kondisi_cuaca_prediksi"]
    rek_teks = res["rekomendasi_melaut"]
    penjelasan_rek = KETERANGAN_REK.get(
        rek_teks,
        "Evaluasi rekomendasi berdasarkan kondisi cuaca dan konteks operasional melaut.",
    )
    aturan_str = ", ".join(res.get("aturan_terpicu") or []) or "-"
    selisih = round(float(water_t) - float(air_t), 3)

    aksen_warna = {
        "Aman": "#059669",
        "Waspada": "#d97706",
        "Berbahaya": "#dc2626",
    }.get(kondisi, "#d97706")

    st.markdown(
        f"""
        <div class="t10-kartu-hasil">
          <div style="font-size:16px;font-weight:700;">
            Status Cuaca ({res["model_digunakan"]}):
            <span style="color:{aksen_warna};font-weight:800;">{kondisi.upper()}</span>
          </div>
          <div class="t10-meta">
            Wilayah: <b>{wilayah_s}</b> | Musim: <b>{musim_s}</b> | Selisih Suhu: <b>{selisih:+.3f}&deg;</b>
          </div>
          <div class="t10-rek"><b>Rekomendasi Melaut:</b> {rek_teks}</div>
          <div class="t10-ket"><b>Keterangan Rekomendasi:</b> {penjelasan_rek}</div>
          <div class="t10-meta">Aturan terpicu: <b>{aturan_str}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
