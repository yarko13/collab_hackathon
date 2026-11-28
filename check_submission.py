import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("submission")
parser.add_argument("--data", default=".")
args = parser.parse_args()

data = Path(args.data)
cats = pd.read_csv(data / "categories.csv", sep=";")
rules = json.loads((data / "offer_rules.json").read_text(encoding="utf-8"))
el = cats[cats["eligible"] == 1].set_index("category_id")
users = pd.read_csv(data / "users.csv", sep=";", usecols=["user_id"])
tx = pd.read_csv(data / "transactions.csv", sep=";", usecols=["user_id", "ts", "amount_rub", "category_id"], dtype={"user_id": "int32", "ts": "string", "amount_rub": "float64", "category_id": "float64"})
tx["month"] = tx["ts"].str.slice(0, 7)
t0 = tx[(tx["ts"] < "2025-01-01") & (tx["amount_rub"] > 0) & tx["category_id"].isin(el.index)]
s0 = (t0.groupby(["user_id", "category_id"])["amount_rub"].sum() / 12.0).rename("s0")
s0.index = s0.index.set_levels(s0.index.levels[1].astype(int), level=1)
budget = rules["budget_share_of_organic_spend"] * 3 * float(s0.sum())

sub = pd.read_csv(args.submission, sep=None, engine="python")
errors = []
need = {"user_id", "category_id", "rate_pct"}
if not need <= set(sub.columns):
    errors.append(f"нужны колонки {sorted(need)}")
else:
    if sub.duplicated(["user_id", "category_id"]).any():
        errors.append("повторяются пары user_id, category_id")
    if (sub.groupby("user_id").size() > rules["max_categories_per_client_month"]).any():
        errors.append("у клиента больше трёх категорий")
    if not sub["user_id"].isin(users["user_id"]).all():
        errors.append("неизвестный user_id")
    if not sub["category_id"].isin(el.index).all():
        errors.append("категория не участвует в кэшбеке")
    if not sub["rate_pct"].isin(rules["rate_grid_pct"]).all():
        errors.append(f"ставка должна быть из {rules['rate_grid_pct']}")
    if not errors and (sub["rate_pct"].to_numpy() > el.loc[sub["category_id"], "r_max_pct"].to_numpy()).any():
        errors.append("ставка выше максимальной для категории")
if errors:
    print("ОШИБКА:", "; ".join(errors))
    sys.exit(1)
d = sub.merge(s0.reset_index(), on=["user_id", "category_id"], how="left").fillna({"s0": 0.0})
cost = float((d["rate_pct"].to_numpy() / 100.0 * 3 * d["s0"].to_numpy()).sum())
print(f"предложений: {len(d)}, клиентов: {d['user_id'].nunique()}, бюджет использован на {100 * cost / budget:.1f}%")
if cost > budget * (1 + 1e-9):
    print("ОШИБКА: бюджет превышен")
    sys.exit(1)
print("формат и бюджет в порядке")
