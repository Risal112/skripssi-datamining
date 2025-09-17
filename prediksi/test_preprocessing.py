# test_preprocessing.py (Versi Final yang disesuaikan)

import unittest
import os
import shutil
import pandas as pd
from unittest.mock import patch, MagicMock

# PENTING: Ganti 'main_program_final' dengan nama file .py utama Anda yang benar
import main_program as main_program

class TestFullPipeline(unittest.TestCase):
    """
    Menguji eksekusi lengkap dari fungsi main_program.main().
    """

    @classmethod
    def setUpClass(cls):
        """
        Menyiapkan direktori sementara dan data palsu untuk seluruh tes.
        """
        cls.test_dir = "temp_test_integration_dir"
        cls.data_dir = os.path.join(cls.test_dir, "data")
        cls.models_dir = os.path.join(cls.test_dir, "models")
        cls.output_dir = os.path.join(cls.test_dir, "output")

        os.makedirs(cls.data_dir, exist_ok=True)
        os.makedirs(cls.models_dir, exist_ok=True)
        os.makedirs(cls.output_dir, exist_ok=True)

        cls.csv_path = os.path.join(cls.data_dir, "datarill.csv")
        
        # Data palsu sekarang memiliki panjang array yang sama (120) untuk semua kolom
        fake_data = {
            "Nama Alat": ["Sony A7S III Camera", "Lensa Canon 24-70mm", "Baterai NPFZ100", "Tripod Manfrotto", "Memory Card 128GB", "Charger Sony", "Gimbal DJI", "Drone Mavic"] * 15,
            "Tanggal Peminjaman": ["01/01/2024", "02/01/2024", "03/01/2024", "04/01/2024", "05/01/2024", "06/01/2024", "07/01/2024", "08/01/2024"] * 15,
            "Nama Peminjam": ["Andi", "Budi", "Cici", "Dedi", "Eka", "Fani", "Gilang", "Hani", "Indra", "Joko"] * 12,
            "Nama Petugas": ["Petugas A", "Petugas B"] * 60
        }
        pd.DataFrame(fake_data).to_csv(cls.csv_path, index=False, sep=";")

    @classmethod
    def tearDownClass(cls):
        """
        Membersihkan direktori sementara setelah semua tes.
        """
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir)

    @patch('matplotlib.pyplot.show', MagicMock())
    def test_main_pipeline_runs_and_creates_all_files(self):
        """
        Tes Integrasi: Menjalankan fungsi main() dan memverifikasi semua file output.
        """
        # Patch atribut class Konfigurasi agar merujuk ke direktori tes sementara
        with patch.object(main_program.Konfigurasi, 'FOLDER_DATA', self.data_dir), \
             patch.object(main_program.Konfigurasi, 'FOLDER_MODEL', self.models_dir), \
             patch.object(main_program.Konfigurasi, 'FOLDER_OUTPUT', self.output_dir):
            
            # Jalankan fungsi utama dari program
            main_program.main()

            # --- VERIFIKASI FILE ---
            print("\nMemverifikasi file yang dihasilkan...")

            # Verifikasi file model
            expected_models = [
                "model_knn_final.pkl", "scaler_final.pkl", "encoder_alat_final.pkl",
                "encoder_peminjam_final.pkl", "original_name_map.pkl"
            ]
            for f in expected_models:
                path = os.path.join(self.models_dir, f)
                self.assertTrue(os.path.exists(path), f"File model tidak ditemukan: {f}")
                print(f"✅ Ditemukan: {f}")

            # (DIUBAH) Verifikasi file output tanpa grafik perbandingan
            expected_outputs = [
                "data_latih_knn_ready.csv",
                "data_uji_knn_ready.csv",
                "akurasi_model.txt",
                "confusion_matrix_final.png",
                "hasil_prediksi_harian_difilter.csv",
                "grafik_tren_bulanan_difilter.png",
                "grafik_detail_may_difilter.png",
                "grafik_detail_june_difilter.png",
                "grafik_detail_july_difilter.png",
                "grafik_detail_mei_juni_difilter.png"
            ]
            
            for f in expected_outputs:
                path = os.path.join(self.output_dir, f)
                self.assertTrue(os.path.exists(path), f"File output yang diharapkan tidak ditemukan: {f}")
                print(f"✅ Ditemukan: {f}")
            
            print("\nTes integrasi berhasil. Semua file yang diharapkan telah dibuat.")

if __name__ == '__main__':
    unittest.main(argv=['first-arg-is-ignored'], exit=False)
