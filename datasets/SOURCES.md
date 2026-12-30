# Sumber dataset helm

Dibangun dengan `python scripts/prepare_dataset.py`.

| Kode | Dataset | Lisensi | Perubahan |
| --- | --- | --- | --- |
| edge | [EdgeVision, Mendeley Data](https://data.mendeley.com/datasets/j82bnw7gsr) (via mirror Kaggle afiamahpara/edgevision12) | CC BY 4.0 | id kelas dipetakan ulang, gambar diperkecil |
| cctv | [helmet-nohelmet-bike](https://www.kaggle.com/datasets/uzairahmad1434/helmet-nohelmet-bike) | CC BY 4.0 (Roboflow) / Apache 2.0 (Kaggle) | tiap 3 frame, kotak motor diperluas mencakup pengendara |
| plate | [Rider, With Helmet, Without Helmet, Number Plate](https://www.kaggle.com/datasets/aneesarom/rider-with-helmet-without-helmet-number-plate) | Apache 2.0 | kelas plat dibuang |
| bikes | [Helmet Detection Dataset (YOLO Format)](https://www.kaggle.com/datasets/mobeenfatimah/helmet-detection-dataset-yolo-format) | CC BY-SA 4.0 | motor dilabeli otomatis dengan YOLOv5x, label kembar yang bertentangan dibuang |

Lisensi di atas adalah yang dicantumkan pengunggah. Sebagian foto web memuat watermark agensi foto,
jadi jangan sebarkan ulang gambarnya tanpa memeriksa haknya.
