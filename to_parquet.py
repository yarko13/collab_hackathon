"""Конвертация очищенных CSV (разделитель ;) в .parquet.

  python to_parquet.py offers_clean.csv uplift_by_cat_rate.csv
Результат: рядом с каждым CSV появится одноимённый .parquet (сжатие snappy).
Нужен pyarrow:  pip install pyarrow
"""
import sys
from pathlib import Path
import pandas as pd


def convert(path: Path) -> Path:
    df = pd.read_csv(path, sep=";")
    if "month" in df.columns:
        df["month"] = pd.to_datetime(df["month"], errors="coerce")
    out = path.with_suffix(".parquet")
    df.to_parquet(out, index=False, engine="pyarrow", compression="snappy")
    back = pd.read_parquet(out)                      # проверка: читается и совпадает по размеру
    assert back.shape == df.shape, f"{out}: размеры не совпали"
    print(f"{path.name} -> {out.name}: {df.shape[0]} строк, {df.shape[1]} колонок")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Укажите хотя бы один CSV: python to_parquet.py offers_clean.csv")
    for p in sys.argv[1:]:
        convert(Path(p))
