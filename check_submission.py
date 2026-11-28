"""Проверка submission.csv по правилам кейса.

  python check_submission.py submission.csv --data папка_с_данными
В папке data ожидаются: categories.csv, transactions.csv (для бюджета), опционально users.csv.
Названия колонок задаются в CFG ниже — поправьте под реальные.
"""
import argparse, sys, os
import numpy as np
import pandas as pd

CFG = dict(
    cat_id="category_id", cat_eligible="eligible", cat_maxrate=None,  # None = искать колонку с 'max' в названии
    tx_user="user_id", tx_cat="category_id", tx_amount="amount", tx_date="date",
)
RATES = {1, 2, 3, 5, 7, 10}
MAX_CATS_PER_USER = 3
BUDGET_SHARE = 0.0025  # 0,25% базового оборота за 3 месяца


def read(path):
    return pd.read_csv(path, sep=None, engine="python", dtype=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--data", default=".")
    a = ap.parse_args()
    errs, warns = [], []

    sub = read(a.submission)
    sub.columns = [c.strip() for c in sub.columns]
    need = ["user_id", "category_id", "rate_pct"]
    if list(sub.columns) != need:
        errs.append(f"колонки должны быть {need}, найдено {list(sub.columns)}")
        return finish(errs, warns)
    for c in need:
        sub[c] = sub[c].str.strip()
    if sub[need].isna().any().any() or (sub[need] == "").any().any():
        errs.append("есть пустые значения")
    sub["rate"] = pd.to_numeric(sub.rate_pct.str.replace("%", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    if sub.rate.isna().any():
        errs.append(f"нечисловые ставки: {sub[sub.rate.isna()].head(3).values.tolist()}")
    bad_rate = sub[~sub.rate.isin(RATES) & sub.rate.notna()]
    if len(bad_rate):
        errs.append(f"ставки вне набора {sorted(RATES)}: {len(bad_rate)} строк, напр. {bad_rate.rate.unique()[:5].tolist()}")
    dup = sub.duplicated(["user_id", "category_id"], keep=False)
    if dup.any():
        errs.append(f"повторяются пары клиент–категория: {int(dup.sum())} строк")
    per_user = sub.groupby("user_id").category_id.nunique()
    if (per_user > MAX_CATS_PER_USER).any():
        errs.append(f"у {int((per_user > MAX_CATS_PER_USER).sum())} клиентов больше {MAX_CATS_PER_USER} категорий")

    # категории: eligible и лимит ставки
    cpath = os.path.join(a.data, "categories.csv")
    if os.path.exists(cpath):
        cats = read(cpath)
        cats.columns = [c.strip() for c in cats.columns]
        ci = CFG["cat_id"]
        mr = CFG["cat_maxrate"] or next((c for c in cats.columns if "max" in c.lower()), None)
        for c in cats.columns:
            pass
        unknown = set(sub.category_id) - set(cats[ci].str.strip())
        if unknown:
            errs.append(f"категории нет в справочнике: {sorted(unknown)[:10]}")
        if CFG["cat_eligible"] in cats.columns:
            ok = set(cats.loc[cats[CFG["cat_eligible"]].str.strip() == "1", ci].str.strip())
            noel = set(sub.category_id) - ok - unknown
            if noel:
                errs.append(f"категории с eligible != 1: {sorted(noel)[:10]}")
        else:
            warns.append("колонка eligible не найдена — проверка пропущена")
        if mr:
            lim = pd.to_numeric(cats[mr].str.replace(",", ".", regex=False), errors="coerce")
            if lim.max() <= 1:
                lim = lim * 100   # доли -> проценты
            limits = dict(zip(cats[ci].str.strip(), lim))
            over = sub[sub.apply(lambda r: r.rate > limits.get(r.category_id, np.inf), axis=1)]
            if len(over):
                errs.append(f"ставка выше лимита категории: {len(over)} строк, напр. {over.head(3)[['category_id','rate']].values.tolist()}")
        else:
            warns.append("колонка с макс. ставкой не найдена — проверка лимитов пропущена (укажите CFG['cat_maxrate'])")
    else:
        warns.append(f"нет {cpath} — проверки категорий пропущены")
        cats = None

    # бюджет
    tpath = os.path.join(a.data, "transactions.csv")
    if os.path.exists(tpath) and cats is not None and CFG["cat_eligible"] in cats.columns:
        tx = pd.read_csv(tpath, dtype={CFG["tx_user"]: str, CFG["tx_cat"]: str})
        tx[CFG["tx_user"]] = tx[CFG["tx_user"]].str.strip()
        tx[CFG["tx_cat"]] = tx[CFG["tx_cat"]].str.strip().str.lower()
        tx[CFG["tx_date"]] = pd.to_datetime(tx[CFG["tx_date"]], errors="coerce")
        t24 = tx[(tx[CFG["tx_date"]].dt.year == 2024) & (tx[CFG["tx_amount"]] > 0)]
        monthly = (t24.groupby([CFG["tx_user"], CFG["tx_cat"]])[CFG["tx_amount"]].sum() / 12).rename("m").reset_index()
        monthly.columns = ["user_id", "category_id", "m"]
        elig = set(cats.loc[cats[CFG["cat_eligible"]].str.strip() == "1", CFG["cat_id"]].str.strip().str.lower())
        base = monthly[monthly.category_id.isin(elig)].m.sum() * 3
        budget = BUDGET_SHARE * base
        s2 = sub.assign(category_id=sub.category_id.str.lower()).merge(monthly, how="left", on=["user_id", "category_id"])
        cost = (s2.m.fillna(0) * s2.rate / 100 * 3).sum()
        print(f"Бюджет: {budget:,.0f} руб., стоимость предложений: {cost:,.0f} руб. ({cost / budget:.1%} бюджета)")
        if cost > budget:
            errs.append(f"превышен бюджет на {cost - budget:,.0f} руб.")
    else:
        warns.append("бюджет не проверен (нужны transactions.csv и categories.csv в --data)")

    upath = os.path.join(a.data, "users.csv")
    if os.path.exists(upath):
        users = set(read(upath).iloc[:, 0].str.strip())
        unk = set(sub.user_id) - users
        if unk:
            errs.append(f"user_id нет в users.csv: {len(unk)}")
    print(f"Строк: {len(sub)}, клиентов: {sub.user_id.nunique()}, категорий: {sub.category_id.nunique()}")
    return finish(errs, warns)


def finish(errs, warns):
    for w in warns: print("ПРЕДУПРЕЖДЕНИЕ:", w)
    for e in errs: print("ОШИБКА:", e)
    print("ИТОГ:", "не пройдена" if errs else "все проверки пройдены")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
