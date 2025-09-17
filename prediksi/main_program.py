# program_utama_final.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pickle
import random
import os
import calendar
from typing import List, Dict, Tuple

# --- KONFIGURASI GLOBAL ---
class Konfigurasi:
    """Menampung semua konfigurasi untuk skrip."""
    FOLDER_DATA = "data"
    FOLDER_MODEL = "models"
    FOLDER_OUTPUT = "output"
    NAMA_FILE_DATA = "datarill.csv"
    
    # Nama Kolom
    KOLOM_TANGGAL_PINJAM = "Tanggal Peminjaman"
    KOLOM_NAMA_ALAT = "Nama Alat"
    KOLOM_NAMA_PEMINJAM = "Nama Peminjam"
    KOLOM_NAMA_ALAT_SIMPLE = "Nama Alat Simplified"
    
    # Pengaturan Model & Fitur
    UKURAN_DATA_UJI = 0.2
    RANDOM_STATE = 42
    MIN_SAMPEL_PER_KELAS = 3
    JUMLAH_CV_SPLITS = 5
    
    # Pengaturan Simulasi
    TANGGAL_AWAL_SIMULASI = "2025-05-01"
    TANGGAL_AKHIR_SIMULASI = "2025-07-31"
    AMBANG_BATAS_TRANSAKSI = 0.15
    ITERASI_SIMULASI_PER_HARI = 10
    AMBANG_BATAS_PELUANG = 0.99

# --- FUNGSI UTILITAS ---
def sederhanakan_nama(nama: str) -> str:
    """Menyederhanakan nama alat ke dalam kategori umum."""
    nama_lower = str(nama).lower()
    if "black magic pocket cinema camera" in nama_lower: return "Black Magic Pocket Cinema Camera"
    if any(term in nama_lower for term in ["camera", "cam", "kamera", "black magic"]): return "Camera"
    if any(term in nama_lower for term in ["baterai", "battery", "batrai"]): return "Battery"
    if any(term in nama_lower for term in ["charger", "carger", "cas"]): return "Charger"
    if any(term in nama_lower for term in ["lensa", "lens"]): return "Lens"
    if any(term in nama_lower for term in ["tripod", "tripot", "libek"]): return "Tripod"
    if any(term in nama_lower for term in ["memory", "memori", "sd card"]): return "Memory"
    if any(term in nama_lower for term in ["lampu", "lighting", "light", "godox"]): return "Lighting"
    if "drone" in nama_lower: return "Drone"
    if "gimbal" in nama_lower: return "Gimbal"
    if any(term in nama_lower for term in ["laptop", "rog"]): return "Laptop"
    return nama_lower.title()

def hitung_spesifisitas(conf_matrix: np.ndarray, nama_kelas: List[str]):
    """Menghitung dan menampilkan Spesifisitas untuk setiap kelas."""
    print("\nLaporan Spesifisitas (Specificity):")
    for i, nama in enumerate(nama_kelas):
        tn = conf_matrix.sum() - (conf_matrix[i, :].sum() + conf_matrix[:, i].sum() - conf_matrix[i, i])
        fp = conf_matrix[:, i].sum() - conf_matrix[i, i]
        spesifisitas = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f"  - {nama:<20}: {spesifisitas:.2f}")

# --- FUNGSI PLOTTING ---
def buat_grafik_tren_bulanan(df: pd.DataFrame, judul: str, nama_file: str, folder_output: str):
    """Membuat dan menyimpan plot time series bulanan."""
    if df.empty:
        print(f"⚠️ Melewatkan plot '{judul}' karena tidak ada data.")
        return
    
    df_agg = df.copy()
    df_agg["Tanggal_Prediksi"] = pd.to_datetime(df_agg["Tanggal_Prediksi"])
    hitungan_bulanan = df_agg.groupby([df_agg['Tanggal_Prediksi'].dt.month, 'Alat_Prediksi_Simplified']).size().unstack(fill_value=0)
    hitungan_bulanan.index = [calendar.month_name[i] for i in hitungan_bulanan.index]
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 8))
    hitungan_bulanan.plot(kind='line', marker='o', linestyle='-', ax=ax, alpha=0.8)
    
    ax.set_title(judul, fontsize=18, pad=20)
    ax.set_xlabel("Bulan Prediksi", fontsize=14)
    ax.set_ylabel("Jumlah Prediksi Peminjaman (dari Simulasi)", fontsize=14)
    ax.legend(title='Kategori Alat', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.xticks(rotation=0)
    fig.tight_layout(rect=[0, 0, 0.85, 1])
    
    path_file = os.path.join(folder_output, nama_file)
    fig.savefig(path_file, dpi=300)
    print(f"Grafik tren bulanan disimpan ke: {path_file}")
    plt.show()
    plt.close(fig)

def buat_grafik_tren_periode(df: pd.DataFrame, judul: str, nama_file: str, folder_output: str):
    """Membuat dan menyimpan plot time series untuk periode tertentu."""
    if df.empty:
        print(f"⚠️ Melewatkan plot '{judul}' karena tidak ada data.")
        return
        
    df_agg = df.copy()
    df_agg["Tanggal_Prediksi"] = pd.to_datetime(df_agg["Tanggal_Prediksi"])
    data_agg = df_agg.groupby([pd.Grouper(key='Tanggal_Prediksi', freq='D'), 'Alat_Prediksi_Simplified']).size().unstack(fill_value=0)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(15, 8))
    data_agg.plot(kind='line', marker='o', linestyle='-', alpha=0.8, ax=ax)
    
    ax.set_title(judul, fontsize=18)
    ax.set_ylabel("Jumlah Prediksi Peminjaman", fontsize=14)
    ax.legend(title='Kategori Alat', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    jumlah_bulan = len(df_agg['Tanggal_Prediksi'].dt.month.unique())
    format_tanggal = mdates.DateFormatter('%d %b' if jumlah_bulan > 1 else '%d')
    ax.set_xlabel(f"Hari di Bulan {df_agg['Tanggal_Prediksi'].dt.month_name().iloc[0]}" if jumlah_bulan == 1 else "Periode", fontsize=14)
    ax.xaxis.set_major_formatter(format_tanggal)
    fig.autofmt_xdate(rotation=15, ha='right')
    fig.tight_layout(rect=[0, 0, 0.85, 1])
    
    path_file = os.path.join(folder_output, nama_file)
    fig.savefig(path_file, dpi=300)
    print(f"Grafik detail disimpan ke: {path_file}")
    plt.show()
    plt.close(fig)

# --- FUNGSI LOGIKA INTI ---
def muat_dan_proses_data(config: Konfigurasi) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Memuat, membersihkan, dan memproses dataset awal."""
    print("Memuat dan memproses data...")
    path_data = os.path.join(config.FOLDER_DATA, config.NAMA_FILE_DATA)
    try:
        df = pd.read_csv(path_data, sep=";")
    except FileNotFoundError:
        print(f"Error: File data tidak ditemukan di '{path_data}'.")
        return pd.DataFrame(), {}

    df.columns = df.columns.str.strip()
    df[config.KOLOM_NAMA_ALAT_SIMPLE] = df[config.KOLOM_NAMA_ALAT].apply(sederhanakan_nama)
    
    peta_nama_asli = df.groupby(config.KOLOM_NAMA_ALAT_SIMPLE)[config.KOLOM_NAMA_ALAT].unique().apply(list).to_dict()

    df[config.KOLOM_TANGGAL_PINJAM] = pd.to_datetime(df[config.KOLOM_TANGGAL_PINJAM], errors='coerce', dayfirst=True)
    df.dropna(subset=[config.KOLOM_TANGGAL_PINJAM], inplace=True)
    df.dropna(inplace=True)

    kelas_valid = df[config.KOLOM_NAMA_ALAT_SIMPLE].value_counts()
    kelas_valid = kelas_valid[kelas_valid >= config.MIN_SAMPEL_PER_KELAS].index
    df = df[df[config.KOLOM_NAMA_ALAT_SIMPLE].isin(kelas_valid)].copy()
    
    if df.empty:
        print("\n")
    
    return df, peta_nama_asli

def siapkan_fitur_dan_target(df_latih: pd.DataFrame, df_uji: pd.DataFrame, config: Konfigurasi) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, LabelEncoder, LabelEncoder, List[str], pd.DataFrame]:
    
    print("\n")
    
    for df in [df_latih, df_uji]:
        df["Bulan"] = df[config.KOLOM_TANGGAL_PINJAM].dt.month
        df["Hari_Ke"] = df[config.KOLOM_TANGGAL_PINJAM].dt.dayofweek
        df["Minggu_Ke"] = df[config.KOLOM_TANGGAL_PINJAM].dt.isocalendar().week.astype(int)

    frekuensi_map = df_latih[config.KOLOM_NAMA_ALAT_SIMPLE].value_counts().to_dict()
    df_latih["Frekuensi Alat"] = df_latih[config.KOLOM_NAMA_ALAT_SIMPLE].map(frekuensi_map)
    df_uji["Frekuensi Alat"] = df_uji[config.KOLOM_NAMA_ALAT_SIMPLE].map(frekuensi_map).fillna(0)

    encoder_peminjam = LabelEncoder().fit(df_latih[config.KOLOM_NAMA_PEMINJAM])
    encoder_alat = LabelEncoder().fit(df_latih[config.KOLOM_NAMA_ALAT_SIMPLE])

    df_latih["Peminjam_encoded"] = encoder_peminjam.transform(df_latih[config.KOLOM_NAMA_PEMINJAM])
    df_latih["Alat_encoded"] = encoder_alat.transform(df_latih[config.KOLOM_NAMA_ALAT_SIMPLE])

    df_uji["Peminjam_encoded"] = df_uji[config.KOLOM_NAMA_PEMINJAM].apply(lambda x: encoder_peminjam.transform([x])[0] if x in encoder_peminjam.classes_ else -1)
    df_uji["Alat_encoded"] = df_uji[config.KOLOM_NAMA_ALAT_SIMPLE].apply(lambda x: encoder_alat.transform([x])[0] if x in encoder_alat.classes_ else -1)

    df_uji = df_uji[(df_uji["Peminjam_encoded"] != -1) & (df_uji["Alat_encoded"] != -1)].copy()

    nama_fitur = ["Peminjam_encoded", "Bulan", "Frekuensi Alat", "Hari_Ke", "Minggu_Ke"]
    X_latih = df_latih[nama_fitur]
    y_latih = df_latih["Alat_encoded"]
    X_uji = df_uji[nama_fitur]
    y_uji = df_uji["Alat_encoded"]
    
    return X_latih, y_latih, X_uji, y_uji, encoder_peminjam, encoder_alat, nama_fitur, df_latih

def simpan_data_knn_ready(X_latih, y_latih, X_uji, y_uji, nama_fitur, config):
    print("\nMenyimpan data siap pakai untuk KNN (scaled & resampled)...")
    
    df_latih = pd.DataFrame(X_latih, columns=nama_fitur)
    df_latih['Alat_encoded'] = y_latih
    
    df_uji = pd.DataFrame(X_uji, columns=nama_fitur)
    df_uji['Alat_encoded'] = y_uji.values

    path_latih = os.path.join(config.FOLDER_OUTPUT, 'data_latih_knn_ready.csv')
    df_latih.to_csv(path_latih, index=False, sep=';', float_format='%.8f')
    print(f"Data latih siap KNN disimpan ke: {path_latih}")

    path_uji = os.path.join(config.FOLDER_OUTPUT, 'data_uji_knn_ready.csv')
    df_uji.to_csv(path_uji, index=False, sep=';', float_format='%.8f')
    print(f"Data uji siap KNN disimpan ke: {path_uji}")

def latih_dan_evaluasi_model(X_latih: pd.DataFrame, y_latih: pd.Series, X_uji: pd.DataFrame, y_uji: pd.Series, encoder_alat: LabelEncoder, nama_fitur: List[str], config: Konfigurasi) -> Tuple[KNeighborsClassifier, StandardScaler]:

    print("\nMelakukan scaling data dan menerapkan SMOTE pada data latih...")
    scaler = StandardScaler().fit(X_latih)
    X_latih_scaled = scaler.transform(X_latih)
    X_uji_scaled = scaler.transform(X_uji)

    smote_k = min(5, y_latih.value_counts().min() - 1) if y_latih.value_counts().min() > 1 else 1
    smote = SMOTE(random_state=config.RANDOM_STATE, k_neighbors=smote_k)
    X_latih_res, y_latih_res = smote.fit_resample(X_latih_scaled, y_latih)

    simpan_data_knn_ready(X_latih_res, y_latih_res, X_uji_scaled, y_uji, nama_fitur, config)

    print("\nMelatih dan mengoptimalkan model dengan GridSearchCV...")
    n_splits_cv = min(config.JUMLAH_CV_SPLITS, pd.Series(y_latih_res).value_counts().min())
    if n_splits_cv < 2: n_splits_cv = 2
    print(f"Menggunakan n_splits={n_splits_cv} untuk Cross-Validation.")

    param_grid = {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"], "metric": ["euclidean", "manhattan"]}
    strategi_cv = StratifiedKFold(n_splits=n_splits_cv, shuffle=True, random_state=config.RANDOM_STATE)
    
    grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=strategi_cv, n_jobs=-1)
    grid_search.fit(X_latih_res, y_latih_res)
    model_knn_terbaik = grid_search.best_estimator_

    print(f"\nParameter Terbaik: {grid_search.best_params_}")
    y_pred = model_knn_terbaik.predict(X_uji_scaled)
    
    akurasi = accuracy_score(y_uji, y_pred)
    print(f"Akurasi Data Uji: {akurasi * 100:.2f}%")
    try:
        path_akurasi = os.path.join(config.FOLDER_OUTPUT, "akurasi_model.txt")
        with open(path_akurasi, "w") as f:
            f.write(f"{akurasi:.4f}")
        print(f"Akurasi model disimpan ke: {path_akurasi}")
    except Exception as e:
        print(f" Gagal menyimpan file akurasi: {e}")
    
    print("\nLaporan Klasifikasi:")
    semua_label = np.union1d(y_uji.unique(), y_pred)
    nama_target = encoder_alat.inverse_transform(semua_label)
    print(classification_report(y_uji, y_pred, labels=semua_label, target_names=nama_target, zero_division=0))
    
    cm = confusion_matrix(y_uji, y_pred, labels=semua_label)
    hitung_spesifisitas(cm, nama_target)

    print("\nMembuat plot Confusion Matrix...")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=nama_target)
    fig, ax = plt.subplots(figsize=(12, 12))
    disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation=45, values_format='d')
    ax.set_title("Confusion Matrix (Model KNN)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FOLDER_OUTPUT, "confusion_matrix_final.png"), dpi=300)
    plt.show()
    
    return model_knn_terbaik, scaler

def jalankan_simulasi_prediksi(df_latih: pd.DataFrame, model: KNeighborsClassifier, scaler: StandardScaler, enc_peminjam: LabelEncoder, enc_alat: LabelEncoder, peta_nama_asli: Dict, nama_fitur: List[str], config: Konfigurasi) -> pd.DataFrame:

    print(f"\n--- MENJALANKAN SIMULASI UNTUK {config.TANGGAL_AWAL_SIMULASI} HINGGA {config.TANGGAL_AKHIR_SIMULASI} ---")
    print(f"--- Hanya menyimpan prediksi dengan peluang > {config.AMBANG_BATAS_PELUANG*100:.0f}% ---")
    
    prob_harian = df_latih[config.KOLOM_TANGGAL_PINJAM].dt.dayofweek.value_counts(normalize=True)
    rentang_tanggal = pd.date_range(start=config.TANGGAL_AWAL_SIMULASI, end=config.TANGGAL_AKHIR_SIMULASI, freq="D")
    peminjam_unik = df_latih[config.KOLOM_NAMA_PEMINJAM].unique()
    frekuensi_unik = df_latih["Frekuensi Alat"].unique()
    
    hasil_prediksi = []
    for tanggal in rentang_tanggal:
        if prob_harian.get(tanggal.dayofweek, 0) < config.AMBANG_BATAS_TRANSAKSI:
            continue
        
        for _ in range(config.ITERASI_SIMULASI_PER_HARI):
            try:
                peminjam = random.choice(peminjam_unik)
                peminjam_enc = enc_peminjam.transform([peminjam])[0]
                
                data_input = pd.DataFrame({
                    "Peminjam_encoded": [peminjam_enc], "Bulan": [tanggal.month],
                    "Frekuensi Alat": [random.choice(frekuensi_unik)],
                    "Hari_Ke": [tanggal.dayofweek], "Minggu_Ke": [tanggal.isocalendar().week]
                })
                
                input_scaled = scaler.transform(data_input[nama_fitur])
                
                prediksi_proba = model.predict_proba(input_scaled)[0]
                peluang_tertinggi = np.max(prediksi_proba)
                
                if peluang_tertinggi > config.AMBANG_BATAS_PELUANG:
                    prediksi_encoded = np.argmax(prediksi_proba)
                    prediksi_simple = enc_alat.inverse_transform([prediksi_encoded])[0]
                    
                    nama_mungkin = peta_nama_asli.get(prediksi_simple, [])
                    if nama_mungkin:
                        nama_final = random.choice(nama_mungkin)
                        hasil_prediksi.append({
                            "Tanggal_Prediksi": tanggal, 
                            "Alat_Prediksi": nama_final,
                            "Alat_Prediksi_Simplified": prediksi_simple,
                            "Peluang": peluang_tertinggi
                        })
            except Exception:
                continue
                
    return pd.DataFrame(hasil_prediksi)

def buat_visualisasi(df_prediksi: pd.DataFrame, config: Konfigurasi):

    if df_prediksi.empty:
        print("\n⚠️ Tidak ada prediksi yang dihasilkan (setelah filtering peluang), visualisasi dilewati.")
        return

    path_prediksi = os.path.join(config.FOLDER_OUTPUT, "hasil_prediksi_harian_difilter.csv")
    df_prediksi.to_csv(path_prediksi, index=False, sep=';', float_format='%.4f')
    print(f"\nPrediksi harian yang difilter disimpan ke '{path_prediksi}'.")

    print("\nMembuat grafik utama (tren bulanan)...")
    judul_grafik = "Prediksi Tren Peminjaman Bulanan"
    buat_grafik_tren_bulanan(df_prediksi, judul_grafik, "grafik_tren_bulanan_difilter.png", config.FOLDER_OUTPUT)
    
    print("\nMembuat grafik detail untuk analisis mendalam...")
    for bulan_num in sorted(df_prediksi['Tanggal_Prediksi'].dt.month.unique()):
        nama_bulan = calendar.month_name[bulan_num]
        df_bulanan = df_prediksi[df_prediksi['Tanggal_Prediksi'].dt.month == bulan_num]
        judul_grafik_detail = f"Prediksi Tren Detail - {nama_bulan} 2025"
        buat_grafik_tren_periode(df_bulanan, judul_grafik_detail, f"grafik_detail_{nama_bulan.lower()}_difilter.png", config.FOLDER_OUTPUT)

    df_mei_juni = df_prediksi[df_prediksi['Tanggal_Prediksi'].dt.month.isin([5, 6])]
    if not df_mei_juni.empty:
        judul_grafik_gabungan = "Prediksi Tren Detail - Mei & Juni 2025"
        buat_grafik_tren_periode(df_mei_juni, judul_grafik_gabungan, "grafik_detail_mei_juni_difilter.png", config.FOLDER_OUTPUT)

def simpan_artefak(model, scaler, enc_alat, enc_peminjam, peta_nama_asli, config: Konfigurasi):
    
    print("\nMenyimpan model dan objek preprocessing...")
    artefak = {
        "model_knn_final.pkl": model,
        "scaler_final.pkl": scaler,
        "encoder_alat_final.pkl": enc_alat,
        "encoder_peminjam_final.pkl": enc_peminjam,
        "original_name_map.pkl": peta_nama_asli
    }
    for nama_file, obj in artefak.items():
        with open(os.path.join(config.FOLDER_MODEL, nama_file), "wb") as f:
            pickle.dump(obj, f)
    print("Semua artefak berhasil disimpan.")

def main():
    """Alur utama dengan metodologi yang diperbaiki."""
    config = Konfigurasi()
    os.makedirs(config.FOLDER_MODEL, exist_ok=True)
    os.makedirs(config.FOLDER_OUTPUT, exist_ok=True)
    np.random.seed(config.RANDOM_STATE)
    random.seed(config.RANDOM_STATE)

    df, peta_nama_asli = muat_dan_proses_data(config)
    if df.empty:
        return

    print("\nMembagi data menjadi set latih dan uji...")
    df_latih_awal, df_uji_awal = train_test_split(
        df, 
        test_size=config.UKURAN_DATA_UJI, 
        stratify=df[config.KOLOM_NAMA_ALAT_SIMPLE], 
        random_state=config.RANDOM_STATE
    )
    
    X_latih, y_latih, X_uji, y_uji, enc_peminjam, enc_alat, nama_fitur, df_latih_diproses = siapkan_fitur_dan_target(
        df_latih_awal.copy(), df_uji_awal.copy(), config
    )
    
    model, scaler = latih_dan_evaluasi_model(
        X_latih, y_latih, X_uji, y_uji, enc_alat, nama_fitur, config
    )

    df_prediksi = jalankan_simulasi_prediksi(
        df_latih_diproses, model, scaler, enc_peminjam, enc_alat, peta_nama_asli, nama_fitur, config
    )
    buat_visualisasi(df_prediksi, config)

    simpan_artefak(model, scaler, enc_alat, enc_peminjam, peta_nama_asli, config)

    print("\n--- Proses Selesai ---")

if __name__ == "__main__":
    main()
