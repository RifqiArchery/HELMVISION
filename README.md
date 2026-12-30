# HELMVISION

**Sistem pemantau helm pengendara motor secara real-time.** HELMVISION membaca webcam, IP camera, atau CCTV RTSP, mendeteksi pengendara tanpa helm dengan YOLOv5, menyimpan foto buktinya, dan langsung memberi alert di dashboard.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-custom%20model-00B2FF)
![FastAPI](https://img.shields.io/badge/FastAPI-0.170-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)

![Dashboard HELMVISION](docs/images/dashboard.jpg)

Semua berjalan di komputer Anda sendiri. Tidak ada video atau foto yang dikirim ke cloud.

**Isi:** [Fitur](#fitur) · [Instalasi](#instalasi) · [Cara pakai](#cara-pakai) · [Cara kerja](#cara-kerja) · [Panduan belajar kode](#panduan-belajar-kode) · [Pengaturan](#pengaturan) · [API](#api) · [Performa dan akurasi](#performa-dan-akurasi) · [Batasan](#batasan) · [Masalah umum](#masalah-umum) · [Rencana](#rencana) · [Kredit dan lisensi](#kredit-dan-lisensi)

## Fitur

- **Deteksi tiga kelas:** pakai helm, tanpa helm, dan motor beserta pengendaranya.
- **Banyak kamera sekaligus:** webcam USB, IP camera (HTTP), RTSP, dan file video. Kamera yang terputus disambung ulang otomatis.
- **Satu motor, satu pelanggaran:** setiap motor dilacak dengan ID, jadi motor yang sama tidak dicatat berulang kali.
- **Bukti lengkap:** foto asli, foto dengan kotak deteksi, waktu, kamera, tingkat keyakinan, dan nomor seperti `VIO-20261230-0001`.
- **Alert langsung:** kotak merah dengan foto pelanggar, bunyi, dan riwayat notifikasi lewat WebSocket.
- **Dashboard:** jumlah motor, helm, dan pelanggaran, serta grafik per jam, harian, mingguan, dan bulanan. Semua angkanya dihitung dari database.
- **GPU atau CPU:** CUDA dipakai otomatis kalau tersedia.

![Hasil deteksi](docs/images/deteksi.jpg)

## Instalasi

Yang dibutuhkan:

- Python 3.12 dan Git
- Internet saat pertama kali dijalankan, karena kode YOLOv5 diunduh sekali dari GitHub
- Opsional: GPU NVIDIA, supaya deteksi jauh lebih cepat

Diuji di Windows 11. Kodenya juga ditulis untuk Linux, tetapi belum diuji di sana.

**1. Unduh proyek**

```bash
git clone https://github.com/RifqiArchery/HELMVISION.git
cd HELMVISION
```

**2. Buat dan aktifkan virtual environment**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Khusus GPU NVIDIA: pasang PyTorch versi CUDA lebih dulu**

```bash
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
```

Lewati langkah ini kalau hanya memakai CPU.

**4. Pasang paket lainnya**

```bash
pip install -r requirements.txt
```

**5. Jalankan**

```bash
python run.py
```

Buka **http://localhost:8010**. Tekan Ctrl+C di terminal untuk berhenti.

Untuk memastikan model dan GPU terbaca:

```bash
python scripts/test_model.py info
```

## Cara pakai

1. Buka **Live Monitoring**, lalu klik **Tambah kamera**.
2. Pilih jenis kamera dan isi sumbernya:

   | Jenis | Contoh sumber |
   | --- | --- |
   | Webcam USB | `0` (kamera kedua: `1`) |
   | RTSP | `rtsp://user:password@192.168.1.10/stream1` |
   | IP camera (HTTP) | `http://192.168.1.10:8080/video` |
   | File video | `C:\video\jalan.mp4` |

3. Klik **Simpan dan nyalakan**.
4. Klik tombol **Suara** sekali. Browser memblokir bunyi sebelum halaman diklik.
5. Buka **Dashboard** untuk melihat alert, pelanggaran terbaru, dan grafik.

Kamera yang sedang menyala akan menyala lagi saat aplikasi dijalankan ulang.

![Live Monitoring](docs/images/live.jpg)

*Kedua tangkapan layar aplikasi memakai foto uji yang digerakkan sebagai video. Alert di gambar ini adalah alarm palsu: semua pengendara yang terlihat jelas memakai helm. Karena itu setiap pelanggaran perlu diperiksa orang.*

### Tanpa dashboard

```bash
# deteksi pada foto atau folder foto
python scripts/test_model.py image --source tests/media/images

# beberapa kamera di satu jendela, tekan q untuk keluar
python scripts/monitor.py 0 "rtsp://user:password@192.168.1.10/stream1" --show

# sekaligus menyimpan pelanggaran ke database
python scripts/monitor.py 0 --show --record
```

## Cara kerja

```mermaid
flowchart LR
    A[Kamera 1] --> S1[Frame terbaru]
    B[Kamera 2] --> S2[Frame terbaru]
    S1 --> AI[Thread AI<br>YOLOv5]
    S2 --> AI
    AI --> V[Pelacakan dan<br>analisis pelanggaran]
    AI --> J[Gambar kotak<br>dan JPEG]
    V --> Q[Antrean]
    Q --> D[(SQLite dan foto)]
    D --> W[Alert WebSocket]
    J --> UI[Browser]
    W --> UI
```

Setiap tahap berjalan di thread terpisah, jadi AI atau disk yang lambat tidak membuat kamera macet.

**Hanya frame terbaru yang disimpan.** Kalau AI lebih lambat dari kamera, frame lama dilewati. Video tidak makin tertinggal dan memori tidak menumpuk.

**Pelanggaran tidak diputuskan dari satu frame.** Motor baru dicatat kalau semua syarat ini terpenuhi:

1. Kepala tanpa helm berada di atas motor yang terdeteksi, jadi pejalan kaki tidak ikut dihitung.
2. "No Helmet" terbaca di minimal 5 frame, dan di minimal 60% dari 15 pengamatan terakhir.
3. Pengamatannya berlangsung minimal 0,3 detik dan keyakinan tertingginya minimal 50%.

Kalau motor sempat tertutup lalu muncul lagi di tempat yang sama dalam 10 detik dengan warna yang mirip, itu dianggap kejadian yang sama.

## Panduan belajar kode

```text
app/
  config.py                    semua pengaturan
  main.py                      server FastAPI
  ai/
    model_loader.py            memuat model YOLOv5
    detector.py                deteksi satu frame dan menggambar kotak
    tracker.py                 memberi ID tetap ke setiap motor
    violation_analyzer.py      aturan pelanggaran
  camera/
    slot.py                    penyimpan satu frame terbaru
    camera_worker.py           membaca kamera dan menyambung ulang
    inference_worker.py        satu thread AI untuk semua kamera
    stream_handler.py          gambar JPEG untuk browser
    camera_manager.py          menyalakan dan memantau kamera
  services/                    penyimpanan, foto, statistik, perangkai aplikasi
  database/                    skema dan query SQLite
  api/                         endpoint HTTP dan WebSocket
  websocket/                   siaran kejadian ke semua browser
frontend/                      HTML, CSS, dan JavaScript tanpa proses build
models/helm_v2.pt              model deteksi
scripts/                       uji model, monitor terminal, dataset, evaluasi
tests/                         tes otomatis
```

Urutan membaca yang disarankan:

1. `app/ai/detector.py`: dari gambar menjadi daftar deteksi.
2. `app/camera/slot.py` lalu `camera_worker.py`: membaca kamera tanpa menumpuk frame.
3. `app/camera/inference_worker.py`: membagi satu GPU untuk banyak kamera.
4. `app/ai/tracker.py` lalu `violation_analyzer.py`: dari deteksi menjadi satu pelanggaran.
5. `app/services/monitoring_service.py`: merangkai semuanya.
6. `app/api/realtime.py` dan `frontend/static/js/video.js`: mengirim video ke browser.

`tests/test_violations.py` juga enak dibaca, karena setiap tes adalah satu skenario jalan raya. Jalankan semua tes (tidak butuh kamera atau GPU):

```bash
python -m unittest discover -s tests -t .
```

## Pengaturan

Batas keyakinan dan suara diatur dari dashboard dan tersimpan di database. Pengaturan lain memakai environment variable:

| Variabel | Bawaan | Kegunaan |
| --- | --- | --- |
| `SHM_PORT` | `8010` | Port aplikasi |
| `SHM_HOST` | `127.0.0.1` | Alamat server, lihat [Batasan](#batasan) sebelum mengubahnya |
| `SHM_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Nama host yang diterima server |
| `SHM_MODEL_PATH` | `models/helm_v2.pt` | Model YOLOv5 lain |
| `SHM_DEVICE` | `auto` | `cpu`, `cuda:0`, atau `auto` |
| `SHM_IMG_SIZE` | `960` | Ukuran input AI; `640` lebih cepat |
| `SHM_CONF` | `0.4` | Batas keyakinan awal |
| `SHM_IOU` | `0.45` | Batas tumpang tindih kotak (NMS) |
| `SHM_CAMERA_WIDTH`, `SHM_CAMERA_HEIGHT` | `1280`, `720` | Resolusi webcam |
| `SHM_MAX_FPS` | `25` | Batas FPS per kamera |
| `SHM_COOLDOWN` | `10` | Detik sebelum kejadian di tempat yang sama dianggap baru |
| `SHM_REQUIRE_MOTORCYCLE` | `1` | `0` = kepala tanpa motor ikut dihitung |
| `SHM_DATABASE` | `database/app.db` | Lokasi database |
| `SHM_SNAPSHOT_DIR` | `storage/violations` | Folder foto bukti |
| `SHM_YOLOV5_REPO` | kosong | Folder kode YOLOv5 lokal, untuk komputer tanpa internet |

Contoh untuk komputer tanpa GPU di PowerShell:

```powershell
$env:SHM_IMG_SIZE = "640"
python run.py
```

Di Linux: `SHM_IMG_SIZE=640 python run.py`

## API

Dokumentasi interaktifnya ada di `http://localhost:8010/docs` saat aplikasi berjalan.

| Endpoint | Kegunaan |
| --- | --- |
| `GET /api/dashboard/summary` | Ringkasan jumlah |
| `GET /api/dashboard/chart?period=hour` | Data grafik: `hour`, `day`, `week`, `month` |
| `GET`, `POST /api/cameras` | Daftar dan tambah kamera |
| `POST /api/cameras/{id}/start`, `/stop` | Nyalakan atau matikan |
| `DELETE /api/cameras/{id}` | Hapus kamera |
| `GET /api/violations/recent` | Pelanggaran terbaru |
| `GET /api/violations/{id}/image/{jenis}` | Foto: `original`, `annotated`, `crop` |
| `GET`, `PATCH /api/settings` | Baca dan ubah pengaturan |
| `WS /ws/events` | Status kamera dan alert |
| `WS /ws/video/{id}` | Video JPEG |

## Performa dan akurasi

Kecepatan deteksi per gambar di laptop RTX 3050 (4 GB) dan Core i7-11800H:

| Perangkat | Input 640 | Input 960 |
| --- | --- | --- |
| GPU | 9,4 ms | 18,1 ms |
| CPU | 82 ms | belum diukur |

Dengan GPU, satu webcam 720p berjalan 25 FPS sesuai batas bawaan, dan tiga sumber sekaligus mendapat 10–16 FPS deteksi per sumber. Uji 10 menit dengan tiga sumber dan koneksi yang sengaja diputus berjalan tanpa galat AI, tanpa kenaikan memori, dan selalu tersambung lagi.

Model `helm_v2.pt` adalah YOLOv5s yang dilatih 60 epoch dengan 3.117 gambar. Hasil pada 555 gambar uji (input 640, batas keyakinan 0,4):

| Kelas | Precision | Recall |
| --- | --- | --- |
| Helmet | 0,82 | 0,84 |
| No Helmet | 0,78 | 0,78 |
| Motorcycle | 0,85 | 0,93 |
| No Helmet, kamera CCTV yang tidak ikut dilatih | 0,68 | 0,74 |

Pada rekaman pendek dari kamera CCTV yang sama, sistem lengkap menangkap 6 dari 9 pelanggaran, dan 2 dari 8 laporannya tidak cocok dengan label.

### Melatih ulang

Hasil terbaik didapat kalau model dilatih lagi dengan 200–500 foto dari kamera Anda sendiri. `scripts/prepare_dataset.py` menunjukkan cara dataset ini disusun dan [datasets/SOURCES.md](datasets/SOURCES.md) memuat sumbernya. Datasetnya tidak disertakan karena ukuran dan hak cipta sebagian fotonya. Pelatihannya memakai `train.py` dari [YOLOv5](https://github.com/ultralytics/yolov5):

```bash
python train.py --img 640 --epochs 60 --data datasets/helm/data.yaml --weights yolov5s.pt
```

## Batasan

- **Jangan dipakai untuk menindak secara otomatis.** Deteksi masih bisa salah, jadi setiap pelanggaran berstatus `pending` sampai diperiksa orang.
- Helm gelap yang terlihat dari belakang kadang dibaca tanpa helm. Pengendara yang kecil atau buram bisa terlewat.
- Data latihnya belum memuat jalanan Indonesia secara khusus.
- **Belum ada login.** Server hanya bisa dibuka dari komputer yang sama. Jangan mengubah `SHM_HOST` di jaringan yang tidak Anda percaya.
- Alamat kamera, termasuk password RTSP, disimpan tanpa enkripsi di `database/app.db`. Jangan bagikan file itu.
- RTSP belum diuji dengan kamera sungguhan. Yang sudah diuji adalah stream H.264 lewat HTTP.
- Rekaman orang adalah data pribadi. Pastikan pemasangan kamera dan penyimpanan fotonya sesuai aturan setempat.

## Masalah umum

| Gejala | Solusi |
| --- | --- |
| `Port 8010 sudah dipakai program lain` | Ganti port. PowerShell: `$env:SHM_PORT = "8020"`, lalu `python run.py` |
| Webcam tidak terbuka | Tutup aplikasi lain yang memakai kamera (Zoom, Teams), atau coba sumber `1` |
| FPS rendah | Cek `python scripts/test_model.py info`. Kalau tertulis `cpu`, pasang PyTorch CUDA (langkah 3) atau pakai `SHM_IMG_SIZE=640` |
| Kamera RTSP terus menyambung ulang | Coba alamatnya di VLC dulu, lalu periksa user, password, dan jaringan |
| Alert tidak berbunyi | Klik tombol **Suara** sampai tertulis "Suara nyala" |
| `Activate.ps1` diblokir | Jalankan `Set-ExecutionPolicy -Scope Process RemoteSigned` di jendela PowerShell itu |

## Rencana

- [x] Deteksi helm, pelacakan, dan pencatatan pelanggaran
- [x] Banyak kamera dengan sambung ulang otomatis
- [x] Dashboard, video langsung, dan alert
- [ ] Riwayat pelanggaran dengan pencarian, filter, dan verifikasi
- [ ] Ekspor CSV dan PDF
- [ ] Edit dan tes koneksi kamera dari dashboard
- [ ] Halaman pengaturan lengkap

## Kredit dan lisensi

- [YOLOv5](https://github.com/ultralytics/yolov5) oleh Ultralytics, AGPL-3.0. Model `helm_v2.pt` dilatih dari bobot YOLOv5s, jadi periksa syarat AGPL-3.0 sebelum memakainya di produk tertutup.
- [Chart.js](https://www.chartjs.org) dan [Bootstrap](https://getbootstrap.com), MIT.
- Data latih: lihat [datasets/SOURCES.md](datasets/SOURCES.md).
- Foto uji dari Wikimedia Commons: lihat [tests/media/SOURCES.md](tests/media/SOURCES.md).
- Gambar di halaman ini dibuat dari [A motorcycle in Maroua](https://commons.wikimedia.org/wiki/File:A_motorcycle_in_Maroua.jpg) oleh Minette Lontsie dan [Persimpangan Arundina](https://commons.wikimedia.org/wiki/File:Persimpangan_Arundina.jpg) oleh Ilhamajipratomo, keduanya CC BY-SA 4.0. Fotonya dipotong dan diberi kotak deteksi, dan hasilnya memakai lisensi yang sama.
