# Data

File data **tidak di-commit** ke repo ini. Data diunduh otomatis saat kamu menjalankan
notebook atau `python -m src.train_baseline`, atau manual:

```bash
python -c "from src.data_utils import download_data; download_data()"
```

## Sumber

Muhammad Okky Ibrohim dan Indra Budi (2019), *Multi-label Hate Speech and Abusive
Language Detection in Indonesian Twitter*, ALW3.
Repo asli: https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection

| File | Isi |
|---|---|
| `re_dataset.csv` | 13.169 tweet berbahasa Indonesia dengan 12 label (HS, Abusive, target, kategori, tingkat) |
| `new_kamusalay.csv` | Kamus slang/typo -> kata baku, dipakai untuk normalisasi teks |

Lisensi data: **CC BY-NC-SA 4.0** (non-komersial, wajib atribusi, bagi-serupa).
Proyek ini hanya untuk pembelajaran/portofolio non-komersial.

Kolom label yang dipakai di proyek ini: `HS` (1 = ujaran kebencian, 0 = bukan).
