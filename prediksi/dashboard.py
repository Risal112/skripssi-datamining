import warnings 
import streamlit as st

warnings.filterwarnings("ignore", category=DeprecationWarning) 


import pandas as pd
import numpy as np
import pickle
import os
import random
from datetime import datetime

# --- KONFIGURASI ---
FOLDER_MODEL = "models"
FOLDER_OUTPUT = "output"

# --- FUNGSI UNTUK MEMUAT ARTEFAK ---
@st.cache_resource
def muat_artefak():
    """Memuat model, scaler, dan encoder yang sudah disimpan."""
    artefak = {}
    file_artefak = [
        "model_knn_final.pkl", "scaler_final.pkl", "encoder_alat_final.pkl",
        "encoder_peminjam_final.pkl", "original_name_map.pkl"
    ]
    for file in file_artefak:
        path_lengkap = os.path.join(FOLDER_MODEL, file)
        try:
            with open(path_lengkap, 'rb') as f:
                nama_objek = file.split('.')[0]
                artefak[nama_objek] = pickle.load(f)
        except FileNotFoundError:
            st.error(f"Error: File '{path_lengkap}' tidak ditemukan. Jalankan program_utama.py terlebih dahulu.")
            return None
    return artefak

# --- FUNGSI UNTUK SIMULASI PREDIKSI ---
def jalankan_prediksi_simulasi(artefak, tanggal, jumlah_prediksi=10):
    """Menjalankan simulasi untuk menghasilkan beberapa prediksi barang."""
    hasil_prediksi = []
    
    daftar_peminjam_unik = artefak['encoder_peminjam_final'].classes_
    frekuensi_alat_asumsi = np.arange(10, 50) 
    
    try:
        for _ in range(jumlah_prediksi):
            peminjam_acak = random.choice(daftar_peminjam_unik)
            peminjam_encoded = artefak['encoder_peminjam_final'].transform([peminjam_acak])[0]
            
            data_input = pd.DataFrame({
                "Peminjam_encoded": [peminjam_encoded],
                "Bulan": [tanggal.month],
                "Frekuensi Alat": [random.choice(frekuensi_alat_asumsi)],
                "Hari_Ke": [tanggal.weekday()],
                "Minggu_Ke": [tanggal.isocalendar().week]
            })
            
            input_scaled = artefak['scaler_final'].transform(data_input)
            prediksi_encoded = artefak['model_knn_final'].predict(input_scaled)[0]
            prediksi_simple = artefak['encoder_alat_final'].inverse_transform([prediksi_encoded])[0]
            
            peta_nama_asli = artefak['original_name_map']
            nama_mungkin = peta_nama_asli.get(prediksi_simple, ["Tidak Diketahui"])
            nama_final = random.choice(nama_mungkin)
            
            hasil_prediksi.append(nama_final)
            
        return hasil_prediksi
        
    except Exception as e:
        return [f"Terjadi kesalahan saat prediksi: {e}"]

# --- TAMPILAN UTAMA APLIKASI WEB ---

st.set_page_config(layout="wide", page_title="Dasbor Prediksi Peminjaman")

artefak = muat_artefak()

st.title("📊 Dasbor Prediksi Peminjaman Barang")
st.write("Aplikasi ini menggunakan model K-Nearest Neighbor untuk memprediksi kategori alat yang akan dipinjam.")

# --- SIDEBAR UNTUK PENGATURAN ---
with st.sidebar:
    st.header("⚙️ Pengaturan")
    
    # TAMBAHAN: Input jumlah prediksi
    jumlah_prediksi = st.number_input(
        "Jumlah Prediksi yang Diinginkan", 
        min_value=1, 
        max_value=50, 
        value=10, 
        step=1,
        help="Pilih berapa banyak simulasi prediksi yang ingin dijalankan."
    )
    
    st.divider()
    st.subheader("Performa Model")
    path_akurasi = os.path.join(FOLDER_OUTPUT, "akurasi_model.txt")
    if os.path.exists(path_akurasi):
        with open(path_akurasi, "r") as f:
            nilai_akurasi = float(f.read())
        st.metric(label="Akurasi (Data Uji)", value=f"{nilai_akurasi:.2%}")
    else:
        st.info("Akurasi akan tampil di sini setelah `program_utama.py` dijalankan.")

# --- BAGIAN PREDIKSI INTERAKTIF ---
st.header("🔮 Buat Prediksi Baru")

if artefak:
    col1, col2 = st.columns([1, 3])
    with col1:
        tanggal_prediksi = st.date_input("Pilih Tanggal Peminjaman:", datetime.now())
        
        if st.button(f"Buat {jumlah_prediksi} Prediksi", type="primary"):
            with st.spinner(f'Menjalankan {jumlah_prediksi} simulasi prediksi...'):
                hasil_simulasi = jalankan_prediksi_simulasi(artefak, tanggal_prediksi, jumlah_prediksi)
            
            st.success("Prediksi Selesai!")
            
            # Tampilkan hasil dalam bentuk DataFrame
            df_hasil = pd.DataFrame({
                'No.': range(1, jumlah_prediksi + 1), 
                'Barang yang Kemungkinan Dipinjam': hasil_simulasi
            })
            st.dataframe(df_hasil, hide_index=True, use_container_width=True)

st.divider()

# --- BAGIAN GRAFIK UTAMA & DETAIL ---
st.header("📈 Tren Hasil Simulasi (3 Bulan)")
st.write("Grafik ini menunjukkan hasil simulasi tren peminjaman untuk periode Mei-Juli 2025.")

path_grafik_utama = os.path.join(FOLDER_OUTPUT, "grafik_tren_bulanan_utama.png")
if os.path.exists(path_grafik_utama):
    st.image(path_grafik_utama, caption="Prediksi Tren Peminjaman Bulanan")
else:
    st.warning("File grafik utama tidak ditemukan. Jalankan `program_utama.py` untuk membuatnya.")

# --- BAGIAN GRAFIK DETAIL ---
st.header("📊 Grafik Detail per Bulan")
grafik_detail_mei = os.path.join(FOLDER_OUTPUT, "grafik_detail_may.png")
grafik_detail_juni = os.path.join(FOLDER_OUTPUT, "grafik_detail_june.png")
grafik_detail_juli = os.path.join(FOLDER_OUTPUT, "grafik_detail_july.png")

if os.path.exists(grafik_detail_mei):
    tab1, tab2, tab3 = st.tabs(["Mei 2025", "Juni 2025", "Juli 2025"])
    with tab1:
        st.image(grafik_detail_mei, caption="Prediksi Tren Harian Detail - Mei 2025")
    with tab2:
        st.image(grafik_detail_juni, caption="Prediksi Tren Harian Detail - Juni 2025")
    with tab3:
        st.image(grafik_detail_juli, caption="Prediksi Tren Harian Detail - Juli 2025")
else:
    st.warning("File grafik detail tidak ditemukan. Jalankan `program_utama.py` untuk membuatnya.")