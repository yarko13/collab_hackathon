from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
OUTPUT_DIR = BASE_DIR / "data" / "output"

PIPELINE_STEPS: list[tuple[str, Path, bool]] = [
    ("01. Очистка данных и расчёт бюджета", SRC_DIR / "01_clean.py", True),
    ("02. ML-сегментация клиентов", SRC_DIR / "02_segment.py", False),
    ("03. ML-оценка отклика и оптимизация кешбэка", SRC_DIR / "03_optimize.py", False),
    ("04. Валидация offer_rules.json и экспорт submission.csv", SRC_DIR / "04_validate.py", False),
]


def run_step(title: str, script_path: Path, optional: bool = False) -> bool:
    """Запускает один шаг пайплайна текущим интерпретатором Python."""
    if not script_path.exists():
        if optional:
            print(f"[SKIP] {title} — файл {script_path.relative_to(BASE_DIR)} не найден, используем уже очищенные данные.")
            return True
        print(f"[ERROR] Не найден обязательный скрипт: {script_path.relative_to(BASE_DIR)}")
        return False

    print(f"\n{'=' * 65}")
    print(f">>> {title} ({script_path.relative_to(BASE_DIR)})")
    print(f"{'=' * 65}")

    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, str(script_path)], cwd=str(BASE_DIR))
    elapsed = time.perf_counter() - t0

    if result.returncode != 0:
        print(f"\n[FAIL] Шаг '{title}' завершился с кодом {result.returncode} ({elapsed:.1f} с).")
        return False

    print(f"[DONE] Шаг '{title}' завершён за {elapsed:.1f} с.")
    return True


def print_final_summary() -> None:
    """Выводит краткую сводку по итогам валидации и готовым артефактам."""
    report_path = OUTPUT_DIR / "validation_report.json"
    sub_path = OUTPUT_DIR / "submission.csv"

    print(f"\n{'#' * 65}")
    print("  ПАЙПЛАЙН УСПЕШНО ЗАВЕРШЁН")
    print(f"{'#' * 65}")

    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        summary = report.get("summary", {})
        print(f"  Статус валидации : {'PASS (все проверки пройдены)' if report.get('valid') else 'FAIL'}")
        print(f"  Строк в сабмите  : {summary.get('rows_count', 0):,}")
        print(f"  Клиентов охвачено: {summary.get('unique_users', 0):,}")
        print(
            f"  Бюджет           : {summary.get('budget_used_rub', 0):,.2f} ₽ "
            f"/ {summary.get('budget_limit_rub', 0):,.2f} ₽ "
            f"({summary.get('budget_utilization_pct', 0):.2f}%)"
        )

    if sub_path.exists():
        print(f"  Итоговый файл    : {sub_path.relative_to(BASE_DIR)}")
    print(f"{'#' * 65}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Единая точка запуска пайплайна персонализации кешбэка"
    )
    parser.add_argument(
        "--skip-clean",
        action="store_true",
        help="Пропустить шаг 01_clean.py (если data/clean и data/processed уже собраны)",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="После завершения пайплайна автоматически запустить Streamlit-дашборд (app.py)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    total_start = time.perf_counter()

    for title, script_path, is_optional in PIPELINE_STEPS:
        if args.skip_clean and script_path.name == "01_clean.py":
            print(f"[SKIP] {title} (передан флаг --skip-clean)")
            continue
        if not run_step(title, script_path, optional=is_optional):
            print("\nОстановка пайплайна из-за ошибки.")
            return 1

    print_final_summary()
    print(f"Общее время работы пайплайна: {time.perf_counter() - total_start:.1f} с.")

    if args.dashboard:
        app_path = BASE_DIR / "app.py"
        if not app_path.exists():
            print(f"[WARN] Дашборд {app_path.name} не найден в корне проекта.")
            return 0
        print("\n>>> Запуск Streamlit-дашборда (app.py)...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], cwd=str(BASE_DIR))

    return 0


if __name__ == "__main__":
    sys.exit(main())
