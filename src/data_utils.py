"""Fungsi bantu: unduh data, bersihkan teks, dan bagi data (train/val/test).

Modul ini dipakai bersama oleh notebook, script training, dan aplikasi demo,
sehingga semuanya memakai preprocessing dan pembagian data yang SAMA.
Itu penting agar perbandingan baseline vs IndoBERT adil.
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

# Dataset: Ibrohim & Budi (2019), lisensi CC BY-NC-SA 4.0
BASE_URL = (
    "https://raw.githubusercontent.com/okkyibrohim/"
    "id-multi-label-hate-speech-and-abusive-language-detection/master"
)
DATA_FILES = ["re_dataset.csv", "new_kamusalay.csv"]

TARGET = "HS"  # label utama: 1 = ujaran kebencian, 0 = bukan
SEED = 42

# ---------------------------------------------------------------------------
# Pola regex untuk membersihkan teks
# ---------------------------------------------------------------------------
_URL = re.compile(r"https?://\S+|www\.\S+")
# Emoji pada data asli rusak menjadi teks literal seperti "\xf0\x9f\x98\x84"
_BYTE_ESCAPE = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")
# "\n" yang tertulis sebagai dua karakter (garis miring + n), bukan baris baru asli
_LITERAL_NEWLINE = re.compile(r"\\n")
# Token anonimisasi bawaan dataset + penanda retweet
_TWITTER_TOKEN = re.compile(r"\b(?:USER|URL|RT)\b:?")  # termasuk titik dua di "RT USER:"
_SPACES = re.compile(r"\s+")
_REPEATED_CHARS = re.compile(r"(.)\1{2,}")  # "bangeeet" -> "banget"
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")


def download_data(data_dir: Path | str = DATA_DIR, files: list[str] | None = None) -> Path:
    """Unduh file dataset dari GitHub peneliti (hanya jika belum ada).

    `files` = daftar nama file yang diunduh; default semua file di DATA_FILES."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in files or DATA_FILES:
        dest = data_dir / name
        if not dest.exists():
            print(f"Mengunduh {name} ...")
            urlretrieve(f"{BASE_URL}/{name}", dest)
    return data_dir


def basic_clean(text: str) -> str:
    """Pembersihan RINGAN: buang artefak data, tapi pertahankan huruf besar/kecil
    dan kata apa adanya. Cocok untuk IndoBERT (tokenizer-nya sudah pintar)."""
    text = str(text)
    text = _LITERAL_NEWLINE.sub(" ", text)
    text = _BYTE_ESCAPE.sub(" ", text)
    text = html.unescape(html.unescape(text))  # "&amp;" -> "&" (dua kali: ada yang ter-escape ganda)
    text = _URL.sub(" ", text)
    text = _TWITTER_TOKEN.sub(" ", text)
    text = _SPACES.sub(" ", text)
    return text.strip(" '\"")


def load_slang_dict(data_dir: Path | str = DATA_DIR) -> dict[str, str]:
    """Kamus slang/typo -> kata baku (new_kamusalay.csv), mis. 'jgn' -> 'jangan'."""
    path = Path(data_dir) / "new_kamusalay.csv"
    if not path.exists():
        download_data(data_dir, files=["new_kamusalay.csv"])  # hanya kamus, bukan seluruh dataset
    kamus = pd.read_csv(
        path, encoding="ISO-8859-1", header=None, names=["slang", "formal"]
    ).dropna()
    return dict(zip(kamus["slang"].str.lower(), kamus["formal"].str.lower()))


def normalize_text(text: str, slang: dict[str, str] | None = None) -> str:
    """Pembersihan PENUH untuk model klasik (TF-IDF): huruf kecil, buang tanda
    baca, rapikan huruf berulang, lalu ganti kata slang ke bentuk baku."""
    text = basic_clean(text).lower()
    text = _REPEATED_CHARS.sub(r"\1", text)
    text = _NON_ALNUM.sub(" ", text)
    words = text.split()
    if slang:
        words = [slang.get(w, w) for w in words]
    return " ".join(words)


def load_dataset(data_dir: Path | str = DATA_DIR, verbose: bool = True) -> pd.DataFrame:
    """Muat dataset, bersihkan, dan buang duplikat.

    Kolom hasil: 'text' (asli), 'text_clean' (hasil basic_clean), dan kolom label.
    Duplikat (termasuk yang hanya beda huruf besar/tanda baca) dibuang SEBELUM
    split supaya tweet yang sama tidak muncul di train sekaligus test
    (data leakage yang membuat skor tampak lebih bagus dari kenyataan).
    """
    path = Path(data_dir) / "re_dataset.csv"
    if not path.exists():
        download_data(data_dir)

    df = pd.read_csv(path, encoding="ISO-8859-1").rename(columns={"Tweet": "text"})
    df["text_clean"] = df["text"].map(basic_clean)

    n_awal = len(df)
    df = df[df["text_clean"].str.len() > 0].copy()
    # Kunci duplikat: huruf kecil + tanpa tanda baca, supaya retweet/salinan yang hanya
    # beda huruf besar atau tanda baca ikut terdeteksi sebagai duplikat.
    df["_key"] = df["text_clean"].map(normalize_text)
    df = df.drop_duplicates(subset="_key", keep="first").drop(columns="_key")
    df = df.reset_index(drop=True)
    if verbose:
        print(f"Data awal: {n_awal} | setelah buang kosong/duplikat: {len(df)}")
    return df


def get_splits(
    df: pd.DataFrame, target: str = TARGET, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bagi data 80% train / 10% validasi / 10% test, proporsi kelas dijaga (stratified).

    - train: untuk melatih model
    - validasi: untuk memilih pengaturan/hyperparameter
    - test: disentuh SEKALI di akhir untuk melaporkan hasil akhir
    """
    train_df, temp_df = train_test_split(
        df, test_size=0.2, stratify=df[target], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df[target], random_state=seed
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
