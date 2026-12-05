# PCB Vision — Defect Detection

Prototype Streamlit untuk inspeksi cacat PCB dengan YOLO11s dan checkpoint PCB-IND dari Google Colab.

## Jalankan dari workspace WSL yang sudah ada

Ekstrak isi starter ke dalam `~/projects/PCB_Defect_Detection/`, bukan folder baru. Pastikan model yang sudah diunduh tetap di `models/best.pt`.

```bash
cd ~/projects/PCB_Defect_Detection
source ~/projects/.venv/bin/activate
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Buka http://localhost:8501 di browser. Jika port 8501 sudah terpakai, gunakan 8502.

Gunakan environment yang sudah terbukti bisa mengimpor Ultralytics, PyTorch, OpenCV, dan Streamlit. Tidak perlu menginstal ulang dependensi. File requirements.txt adalah referensi untuk instalasi di environment baru; PyTorch dengan CUDA harus dipasang sesuai platform GPU. Checkpoint tidak disertakan dalam starter.

## Fitur versi pertama

- Upload satu gambar PCB (JPEG/PNG/WEBP).
- Inferensi YOLO11s di GPU CUDA atau CPU.
- Confidence dan IoU NMS yang dapat diatur.
- Gambar asli dan hasil anotasi, jumlah cacat per kelas, confidence, serta waktu inferensi.
- Unduh hasil deteksi PNG dan tabel deteksi CSV.
- Dashboard metrik baseline berdasarkan hasil eksperimen pengguna (validation dan test).
- Hasil inspeksi dipertahankan selama rerun Streamlit; model dibaca sekali dan di-cache.

## Struktur

```
PCB_Defect_Detection/
├── models/best.pt           # model pengguna, tidak termasuk archive
├── utils/detection.py
├── app.py
├── .streamlit/config.toml
├── requirements.txt
├── README.md
└── tests/test_detection.py
```

## Pemeriksaan cepat

```bash
python -m unittest discover -s tests -v
```

Pengujian ini memeriksa decoding gambar, format hasil deteksi, warna anotasi, dan laporan tanpa GPU sungguhan (menggunakan model mock). Jalankan aplikasi dengan best.pt untuk menguji inferensi sesungguhnya.

## Batasan

Model dilatih pada potongan PCB 300 × 300 px. Versi pertama memproses gambar tunggal dengan resize oleh YOLO; foto PCB utuh beresolusi tinggi memerlukan sliced inference yang belum diimplementasikan. Model tidak menjamin PCB bebas cacat jika tidak mendeteksi objek. Kelas open dan stain perlu perhatian khusus. Dashboard metrik mencatat eksperimen baseline pengguna, tidak otomatis menghitung ulang metrik.

## Update V2

V2 menambahkan tab Batch inspection (maksimal 20 gambar, 100 MB total ukuran file, 30 megapiksel gabungan). Gambar diproses secara berurutan untuk menjaga penggunaan VRAM GPU. Gambar gagal tetap tercatat sebagai Error. Ringkasan CSV mencakup gambar dengan dan tanpa deteksi; detail CSV mencantumkan setiap bounding box. ZIP berisi semua gambar hasil, tabel, dan konfigurasi inferensi.

Tampilan anotasi sekarang mendukung ID ringkas atau nama kelas dan confidence. ID pada gambar sesuai tabel; penempatan label berusaha menghindari tumpang tindih, tetapi pada gambar sangat padat tidak selalu bisa menjamin semua label bebas tumpang tindih.

Untuk update, hentikan server (Ctrl+C), ekstrak paket V2 langsung ke project yang ada, lalu jalankan kembali Streamlit. Model best.pt tidak termasuk paket dan tidak akan ditimpa. V2 tidak memerlukan library tambahan. Sliced inference masih direncanakan sebagai V3.

## Update V3: sliced inference

Tab Sliced inference menambahkan inspeksi gambar PCB beresolusi tinggi tanpa library tambahan. Gambar sumber dipotong menjadi tile (default 300 px, overlap 25%), kemudian diprediksi satu per satu dengan YOLO11s pada imgsz 640. Koordinat deteksi dari masing-masing tile diterjemahkan kembali ke koordinat gambar sumber. Global NMS (default IoU 0.50) menyaring prediksi bertumpuk dalam kelas yang sama. Maksimum 256 tile dan 15.000 kandidat untuk melindungi resource. Grid preview hanya untuk tampilan; tidak digunakan sebagai input model.

Opsi perbandingan direct vs sliced menjalankan kedua metode dengan model, threshold, dan gambar yang sama. Jumlah deteksi yang lebih banyak tidak berarti akurasi lebih tinggi tanpa ground truth. Full PCB mungkin berbeda karakteristik dari patch PCB-IND; validasi kuantitatif terpisah diperlukan. NMS berbasis IoU tidak menjamin semua duplikat terhapus, khususnya box yang terpotong di tepi tile. Gambar kecil menghasilkan satu tile, tanpa detail baru.

Cara update: Ctrl+C, ekstrak ZIP V3 pada root project V2 yang sama, jalankan tes, lalu jalankan Streamlit kembali. Paket V3 tidak mengganti checkpoint dan tidak membutuhkan library baru.

## Update V4: inspection report dan diagnostik overlap

Semua mode (single, batch, sliced) sekarang memiliki ekspor laporan HTML offline dengan ringkasan, konfigurasi, preview gambar, detail bounding box, dan catatan keterbatasan. Buka file HTML di browser dan gunakan Ctrl+P → Save as PDF jika memerlukan file PDF siap cetak. Preview laporan dibatasi 1200 px; unduh PNG hasil untuk resolusi penuh.

Diagnostik overlap menandai pasangan prediksi berbeda kelas dengan IoU ≥ 0,50 (maksimal 200 pasangan ditampilkan per gambar). Prediksi tidak dihapus atau diganti otomatis; perlu verifikasi visual. Pada sliced comparison, waktu proses pertama dapat mencakup warm-up GPU, sehingga ulangi beberapa kali bila ingin mengukur latensi.

Cara update: hentikan Streamlit, ekstrak paket V4 pada project V3, jalankan unit test, lalu jalankan kembali Streamlit. Checkpoint dan dependensi tidak diubah.
