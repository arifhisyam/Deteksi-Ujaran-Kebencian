# Deteksi Ujaran Kebencian Bahasa Indonesia

Klasifikasi tweet berbahasa Indonesia menjadi **ujaran kebencian (hate speech)** atau bukan,
membandingkan baseline klasik (**TF-IDF + Logistic Regression**) dengan **fine-tuning IndoBERT**,
lengkap dengan analisis kesalahan dan demo web interaktif.

> 🔗 **Demo: https://ujarankebencian.streamlit.app/** _(tambahkan link Hugging Face Spaces di sini setelah deploy)_

## Kenapa proyek ini

Ujaran kebencian di media sosial sulit dipantau secara manual. Proyek ini mengeksplorasi seberapa jauh
model NLP bisa membantu mendeteksinya pada **bahasa Indonesia informal** (slang, singkatan, campur bahasa
daerah), dan, yang tak kalah penting, di mana model gagal.

## Dataset

Ibrohim & Budi (2019), *Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter*.

| | |
|---|---|
| Sumber | [okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection](https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection) |
| Ukuran asli | 13.169 tweet |
| Setelah pembersihan + buang duplikat | **12.846 tweet** |
| Label yang dipakai | `HS` (1 = ujaran kebencian). Proporsi kelas positif **42,3%** |
| Lisensi data | CC BY-NC-SA 4.0 (non-komersial). Proyek ini hanya untuk pembelajaran |

Data **tidak** disertakan di repo; diunduh otomatis oleh kode (lihat [`data/README.md`](data/README.md)).

## Pendekatan

1. **Pembersihan data.** Artefak seperti emoji rusak (`\xf0\x9f...`), `&amp;`, serta token `USER`/`URL`/`RT`
   dibuang. Duplikat dan *near-duplicate* (retweet, beda huruf besar/tanda baca) dibuang **sebelum** split.
   Tanpa langkah ini, tweet yang sama bisa muncul di train dan test sehingga skor tampak lebih tinggi dari kenyataan.
   (Saat pengembangan, dedup yang kurang ketat memberi F1 macro baseline ~0,87; setelah diperketat
   menjadi ~0,84. Skor awal terlalu optimis karena kebocoran data.)
2. **Pembagian data.** 80% train / 10% validasi / 10% test, *stratified*, `seed=42`.
   Pembagian yang sama dipakai semua model agar perbandingan adil. Test set hanya dipakai sekali di akhir.
3. **Baseline.** TF-IDF (unigram+bigram) dengan normalisasi slang memakai kamus alay,
   lalu Logistic Regression (`class_weight="balanced"`). Parameter `C` dipilih di data validasi.
4. **IndoBERT.** Fine-tuning `indobenchmark/indobert-base-p1` (3 epoch, lr 2e-5, batch 16),
   model terbaik dipilih berdasarkan F1 macro di validasi.
5. **Evaluasi.** Precision, recall, F1 (kelas HS dan macro), confusion matrix, dan analisis kesalahan manual.

## Hasil (data test, 1.285 tweet)

| Model | Accuracy | Precision (HS) | Recall (HS) | F1 (HS) | F1 macro |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,840 | 0,808 | 0,814 | 0,811 | 0,836 |
| IndoBERT (fine-tuned) | _isi setelah training_ | | | | |

<!-- TODO: isi baris IndoBERT dari results/indobert_metrics.json (lihat notebook 03, bagian 6). -->

![Confusion matrix baseline](results/baseline_confusion_matrix.png)

> Catatan: satu kali run dengan satu seed pada test set ~1.300 tweet. Selisih di bawah sekitar 1-2 poin
> F1 sebaiknya tidak dianggap bukti kuat. Untuk klaim yang lebih kokoh, ulangi dengan beberapa seed.

## Temuan dari eksplorasi data

Detail dan grafik di [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

- **Kelas cukup seimbang** (42% HS), jadi F1 lebih informatif daripada accuracy.
- **HS dan bahasa kasar tumpang-tindih tetapi tidak identik:** sekitar 59% tweet HS juga abusive, sedangkan
  23% tweet non-HS pun mengandung bahasa kasar. Model harus membedakan "kasar" dari "kebencian".
- **Risiko bias topik.** Kata paling khas kelas HS didominasi istilah politik (mis. *cebong*, *lengserkan*),
  sedangkan kata paling khas non-HS banyak berupa nama daerah dan topik tertentu (mis. Banten, Baduy).
  Model bisa saja belajar *topik*, bukan *kebencian*.
- Pada tweet HS, target terbanyak adalah **individu (64%)** dan kategori "lainnya" (67%);
  agama (14%) dan ras (10%) jauh lebih sedikit sehingga lebih sulit dipelajari.

## Analisis kesalahan (baseline)

Dari 206 kesalahan di data test (105 *false positive*, 101 *false negative*); daftar lengkap di
[`results/baseline_errors.csv`](results/baseline_errors.csv).

- **False positive: topik politik dianggap kebencian.** Tweet yang memuat tagar atau istilah politik
  (mis. `#2019GantiPresiden`, nama tokoh) sering diberi probabilitas HS sangat tinggi. Dengan daftar kata kunci
  sederhana (*cebong, kampret, jokowi, prabowo, 2019, presiden, rezim, pilpres, ahok*), **30%** false positive
  memuat kata tersebut, padahal hanya **12%** dari seluruh tweet non-HS yang memuatnya. Ini mendukung dugaan
  bias topik di atas.
- **False positive: bahasa kasar tanpa kebencian.** **36%** false positive mengandung bahasa kasar
  (abusive), dibanding 23% pada seluruh tweet non-HS. Model cenderung menyamakan "kasar" dengan "kebencian".
- **False negative: hinaan tanpa kata kasar eksplisit,** serta teks berbahasa daerah/Melayu dan
  sindiran halus yang tidak dikenali model (contoh ada di file kesalahan).

<!-- TODO: tambahkan analisis kesalahan IndoBERT dan bandingkan: apa yang berhasil diperbaiki, apa yang masih salah? -->

## Keterbatasan dan catatan etika

- Data berasal dari tweet sekitar masa pemilu 2018-2019, sehingga topik dan istilahnya khas periode itu.
  Performa pada platform/periode lain kemungkinan lebih rendah.
- Label dibuat oleh annotator manusia dan sebagian bersifat subjektif.
- Kamus slang kadang salah mengganti kata (contoh: sebuah singkatan daerah bisa berubah menjadi nama institusi).
- Model **tidak boleh menjadi satu-satunya dasar moderasi konten**. Kesalahan bisa membungkam pengguna
  yang tidak bersalah atau meloloskan konten berbahaya.

## Struktur repo

```
hate-speech-id/
├── app.py                 # demo web (Gradio)
├── notebooks/
│   ├── 01_eda.ipynb              # eksplorasi data
│   ├── 02_baseline.ipynb         # TF-IDF + model klasik
│   └── 03_finetune_indobert.ipynb  # fine-tuning IndoBERT (Colab GPU)
├── src/
│   ├── data_utils.py      # unduh, bersihkan, bagi data
│   ├── evaluation.py      # metrik, confusion matrix, tabel kesalahan
│   ├── train_baseline.py  # python -m src.train_baseline
│   └── predict.py         # memuat model untuk demo
├── tests/                 # unit test preprocessing
├── results/               # metrik, gambar, daftar kesalahan
├── models/                # (model IndoBERT tidak di-commit)
└── data/                  # (data diunduh otomatis)
```

## Cara menjalankan

**Opsi A: Google Colab (disarankan untuk IndoBERT).** Buka `notebooks/03_finetune_indobert.ipynb` di Colab,
aktifkan GPU (T4), ganti `USERNAME_KAMU` di sel setup, lalu jalankan semua sel.

**Opsi B: lokal.**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                 # jalankan unit test
python -m src.train_baseline     # latih baseline, hasil ke models/ dan results/
python app.py                    # buka demo di http://127.0.0.1:7860
```

Demo memakai IndoBERT jika tersedia di `models/indobert_hs/` (atau lewat variabel `HF_MODEL_ID`),
jika tidak, memakai baseline.

## Pengembangan selanjutnya

- Klasifikasi **multi-label** penuh (target, kategori, tingkat keparahan), bukan hanya HS biner.
- Uji ketahanan pada data dari platform/periode lain (*out-of-domain*).
- Mitigasi bias topik (mis. evaluasi per-topik, *data augmentation*).
- Gabungkan dengan deteksi hoaks dan RAG untuk sistem "cek fakta".

## Sitasi dan lisensi

Kode: MIT (lihat `LICENSE`). Data: CC BY-NC-SA 4.0, wajib mencantumkan:

> Muhammad Okky Ibrohim and Indra Budi. 2019. *Multi-label Hate Speech and Abusive Language Detection in
> Indonesian Twitter*. In ALW3: 3rd Workshop on Abusive Language Online, 46-57.
> https://aclanthology.org/W19-3506/
