from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# ============================================================
# 1) Project root (override by --base)
# ============================================================
BASE = r""

# ============================================================
# 2) Active system configuration
# ============================================================
CASES: List[Dict[str, str]] = [
    {
        "category": "Modeling",
        "log_subdir": r"Modeling\log files",
        "xlsx": r"Modeling\list.xlsx",
        "target": "dG",
    },
]

# ============================================================
# Global constraints (apply to ALL cases)
# ============================================================
GLOBAL_ENV = {
    "PAIR_ONLY_AR": "1",
    "PAIR_ENGINEERED": "0",
}

# Per-dataset overrides
CASE_ENV_OVERRIDES = {
    "azoarene": {
        "GAUSS_LUMO_MODE": "lastblock_first",
        "REGRESSOR": "svr_rbf",
        "SVR_C": "10.0",
        "SVR_EPSILON": "0.1",
        "SVR_GAMMA": "scale",
    }
}

# We want plots for k = 3/4/5
K_LIST = [3, 4, 5]

# Results layout
RESULTS_DIRNAME = "results"
TOP_N_MODELS = 5


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


def _norm_rel(path_str: str) -> Path:
    """Normalize a relative path that might use Windows backslashes."""
    s = str(path_str).strip()
    if not s:
        return Path("")
    s = s.replace("\\", "/")
    parts = [p for p in s.split("/") if p]
    return Path(*parts)


def _ensure_import_local_modules(base: Path) -> None:
    """
    Make sure we can import extractor_regr_paper_descriptors.py even if BASE != cwd.
    Priority:
      1) BASE
      2) this script folder
    """
    base_str = str(base)
    script_str = str(_script_dir())
    if base_str not in sys.path:
        sys.path.insert(0, base_str)
    if script_str not in sys.path:
        sys.path.insert(0, script_str)


def run_mapping_extraction(base: Path) -> None:
    """
    呼叫 extract_abcefg_from_logs.py 來產生對應的 CSV 檔案：
      BASE/{category}_mapping.csv
    """
    # 1. 尋找外部解析腳本 (extract_abcefg_from_logs.py)
    # 優先在傳入的 base 目錄中尋找，若找不到則改到目前腳本所在的目錄尋找
    extractor = base / "extract_abcefg_from_logs.py"
    if not extractor.exists():
        extractor = _script_dir() / "extract_abcefg_from_logs.py"

    # 若兩個路徑都找不到腳本，則拋出 FileNotFoundError 並中止執行
    if not extractor.exists():
        raise FileNotFoundError(
            f"Cannot find extract_abcefg_from_logs.py under BASE or script dir.\n"
            f"  BASE      : {base}\n"
            f"  script dir: {_script_dir()}"
        )

    # 2. 逐一處理全域設定 CASES 中的每一個測試案例/分類
    for case in CASES:
        category = case["category"]
        # 組合 log 目錄路徑與輸出的 CSV 檔案路徑
        logdir = base / _norm_rel(case["log_subdir"])
        out_csv = base / f"{category}_mapping.csv"

        # 印出目前處理進度與路徑資訊
        print("=" * 80)
        print(f"=== Running mapping for {category} ===")
        print(f"  logdir : {logdir}")
        print(f"  output : {out_csv}")

        # 檢查 log 目錄是否存在，若不存在則印出警告並跳過此分類
        if not logdir.is_dir():
            print(f"  [WARN] logdir not found, skip: {logdir}")
            continue

        # 確保輸出檔案的父目錄存在（若不存在則自動建立）
        out_csv.parent.mkdir(parents=True, exist_ok=True)

        # 3. 執行外部腳本，並將其標準輸出 (stdout) 與錯誤輸出 (stderr) 一併寫入 CSV 檔
        with open(out_csv, "w", encoding="utf-8") as f:
            subprocess.run(
                [sys.executable, str(extractor), str(logdir), category],
                stdout=f,                 # 將執行結果導向輸出檔案
                stderr=subprocess.STDOUT, # 將錯誤訊息合併至 stdout 一起寫入
                check=False,              # 即使子程序回傳非 0 狀態碼也不拋出例外，繼續處理下一個案例
            )
        print(f"  -> mapping CSV written: {out_csv}")

    print("\n=== Mapping for all categories finished. ===\n")


def _load_top_models(top_models_csv: Path, top_n: int) -> List[Dict[str, str]]:
    """Load top models (across all k) from *_top_models_by_k.csv."""
    import pandas as pd

    if not top_models_csv.exists():
        return []

    df = pd.read_csv(top_models_csv)
    if df.empty:
        return []

    df = df.sort_values(["Q2", "R2", "RMSE"], ascending=[False, False, True]).head(top_n)
    return [r._asdict() for r in df.itertuples(index=False)]


def _make_and_save_plot(
    *,
    merged_csv: Path,
    target: str,
    category: str,
    features: List[str],
    out_html: Path,
    title_suffix: str,
) -> Tuple[float, float, str, str]:
    """Refit a model for a given feature set and write a Plotly HTML regression plot."""
    import math

    import numpy as np
    import pandas as pd

    try:
        import plotly.graph_objects as go
    except Exception as e:
        raise ImportError("Plotly is required: pip install plotly") from e

    from sklearn.metrics import mean_squared_error, r2_score

    from extractor_regr_paper_descriptors import (  # type: ignore
        _compute_q2_cv,
        _equation_pretty,
        _fit_pipeline,
        _orig_unit_coeffs,
    )

    df = pd.read_csv(merged_csv)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {merged_csv}")

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in merged table: {missing}")

    X = df[features]
    y = pd.to_numeric(df[target], errors="coerce")

    model = _fit_pipeline(X, y)
    yhat = model.predict(X)

    r2 = float(r2_score(y, yhat))
    rmse = float(math.sqrt(mean_squared_error(y, yhat)))
    q2, cv_name = _compute_q2_cv(model, X, y)

    coef_orig, intercept_orig = _orig_unit_coeffs(model)
    decimals = int(os.environ.get("FORMULA_DECIMALS", "2"))
    equation_pretty = _equation_pretty(features, coef_orig, intercept_orig, target, decimals=decimals)

    x = np.asarray(y, dtype=float)
    ypred = np.asarray(yhat, dtype=float)
    mask = np.isfinite(x) & np.isfinite(ypred)
    x = x[mask]
    ypred = ypred[mask]

    if len(x) < 2:
        raise ValueError("Not enough valid points to plot.")

    m_line, b_line = np.polyfit(x, ypred, 1)
    xs = np.linspace(float(x.min()), float(x.max()), 200)
    ys = m_line * xs + b_line

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=ypred,
            mode="markers",
            name="Points",
            hovertemplate="Actual=%{x}<br>Pred=%{y}<extra></extra>",
        )
    )
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Fit line (Pred vs Actual)"))
    fig.add_trace(go.Scatter(x=xs, y=xs, mode="lines", name="y = x"))

    fig.update_layout(
        title=f"{category} | Actual vs Predicted | {title_suffix}",
        xaxis_title="Actual",
        yaxis_title="Predicted",
    )

    best_model_str = "[" + ", ".join(features) + "]"
    metrics_text = (
        f"Model: {best_model_str} | Q²={q2:.3f} | R²={r2:.3f}<br>"
        f"Regression Formula: {equation_pretty}<br>"
        f"RMSE={rmse:.3g} | CV={cv_name}"
    )
    fig.add_annotation(
        x=0.02,
        y=0.98,
        xref="paper",
        yref="paper",
        text=metrics_text,
        showarrow=False,
        align="left",
        bordercolor="rgba(0,0,0,0.2)",
        borderwidth=1,
        bgcolor="rgba(255,255,255,0.85)",
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")

    sidecar = {
        "category": category,
        "target": target,
        "features": features,
        "metrics": {"r2": r2, "q2": q2, "cv": cv_name, "rmse": rmse},
        "equation_pretty": equation_pretty,
        "plot_html": str(out_html.name),
    }
    out_html.with_suffix(".json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return r2, q2, cv_name, equation_pretty


def run_all_regressions(base: Path, open_plots: bool = False) -> None:
    """
    舊版完整流程 (Legacy full pipeline)：
      mapping -> 特徵擷取 (feature extraction) -> 回歸分析 (regression) -> 繪圖 (plots)
    保留此函式以維持向下相容性。
    """
    # 確保能正確匯入位於 base 或專案內的本地模組
    _ensure_import_local_modules(base)

    from extractor_regr_paper_descriptors import run_regression_from_mapping  # type: ignore

    # 1. 設定全域環境變數（控制繪圖行為與特徵篩選條件）
    os.environ["OPEN_PLOTS"] = "1" if open_plots else "0"
    os.environ["ATOM_ONLY"] = "1"
    os.environ["PAIR_ONLY_AR"] = "1"
    os.environ["PAIR_ENGINEERED"] = "0"

    # 套用全域環境變數設定 (GLOBAL_ENV)
    for k_env, v_env in GLOBAL_ENV.items():
        os.environ[k_env] = str(v_env)

    # 建立存放所有回歸結果的根目錄
    results_root = base / RESULTS_DIRNAME
    results_root.mkdir(parents=True, exist_ok=True)

    # 暫存原本的 FORCE_K 環境變數，並設定本次要測試的特徵數清單 (K_LIST)
    prev_force_k = os.environ.get("FORCE_K")
    os.environ["FORCE_K"] = ",".join(str(k) for k in K_LIST)

    # 用於收集所有分類的總結資訊，最後輸出成總表
    overall_rows = []

    # 2. 逐一處理 CASES 中的每一個分類/案例
    for case in CASES:
        category = case["category"]
        log_folder = base / _norm_rel(case["log_subdir"])
        mapping_csv = base / f"{category}_mapping.csv"
        xlsx_path = base / _norm_rel(case["xlsx"])
        target = case["target"]

        # 建立該分類專屬的結果輸出目錄與檔名前綴
        case_dir = results_root / category
        case_dir.mkdir(parents=True, exist_ok=True)
        out_prefix = case_dir / category

        # 印出目前執行的分類與相關路徑資訊
        print("=" * 80)
        print(f"=== Running regressions for {category} ===")
        print(f"  mapping : {mapping_csv}")
        print(f"  log     : {log_folder}")
        print(f"  xlsx    : {xlsx_path}")
        print(f"  target  : {target}")
        print(f"  results : {case_dir}")
        case_t0 = time.time()  # 記錄此分類開始執行的時間

        # 備份並套用該分類專屬的環境變數覆寫設定 (CASE_ENV_OVERRIDES)
        prev_env: Dict[str, str] = {}
        overrides = CASE_ENV_OVERRIDES.get(category, {})
        for k_env, v_env in overrides.items():
            if k_env in os.environ:
                prev_env[k_env] = os.environ[k_env]
            os.environ[k_env] = str(v_env)

        try:
            # 檢查必要檔案 (mapping CSV 與目標數據 xlsx) 是否存在，缺少則跳過
            if not mapping_csv.exists():
                print(f"  [WARN] mapping CSV not found, skip regression: {mapping_csv}")
                continue
            if not xlsx_path.exists():
                print(f"  [WARN] kinetics xlsx not found, skip regression: {xlsx_path}")
                continue

            # 3. 執行核心回歸流程（讀取 mapping、擷取特徵並建立回歸模型）
            run_regression_from_mapping(
                mapping_csv=str(mapping_csv),
                log_folder=str(log_folder),
                xlsx_path=str(xlsx_path),
                target=target,
                max_features=max(3, max(K_LIST)),
                output_prefix=str(out_prefix),
                category_name=category,
            )

            # 定義回歸流程產出的檔案路徑
            top_models_csv = Path(f"{out_prefix}_top_models_by_k.csv")
            merged_csv = Path(f"{out_prefix}_features.csv")
            report_json = Path(f"{out_prefix}_regression_report.json")

            # 讀取表現最好的前 TOP_N_MODELS 個模型
            top_rows = _load_top_models(top_models_csv, TOP_N_MODELS)
            if not top_rows:
                print(f"  [WARN] No rows found in: {top_models_csv}")
                continue

            # 4. 為前 N 名模型逐一繪製回歸圖 (HTML) 並整理指標
            summary_rows = []
            for rank, row in enumerate(top_rows, start=1):
                k = int(row.get("k"))
                feats = str(row.get("features", "")).split("|")
                feats = [f for f in feats if f]  # 過濾空字串

                plot_name = f"top{rank}_k{k}_Regression_Plot.html"
                plot_path = case_dir / plot_name

                # 繪製並儲存互動式回歸圖，同時取得 R2, Q2, CV 方法與回歸方程式
                r2, q2, cv_name, eq = _make_and_save_plot(
                    merged_csv=merged_csv,
                    target=target,
                    category=category,
                    features=feats,
                    out_html=plot_path,
                    title_suffix=f"Top {rank} (k={k})",
                )

                summary_rows.append(
                    {
                        "rank": rank,
                        "k": k,
                        "features": "|".join(feats),
                        "R2": r2,
                        "Q2": q2,
                        "CV": cv_name,
                        "equation": eq,
                        "plot_html": plot_name,
                    }
                )

            # 將該分類的 Top-N 模型摘要存成 CSV
            try:
                import pandas as pd
                pd.DataFrame(summary_rows).to_csv(
                    case_dir / f"{category}_top{TOP_N_MODELS}_models.csv",
                    index=False,
                )
            except Exception as e:
                print(f"  [WARN] Failed to write top-N summary CSV: {e}")

            # 5. 整理此分類的執行時間與最佳模型報告摘要
            case_elapsed = round(time.time() - case_t0, 6)
            case_model = overrides.get("REGRESSOR", os.environ.get("REGRESSOR", "ols"))
            summary = {
                "category": category,
                "target": target,
                "model": case_model,
                "elapsed_seconds_batch_runner": case_elapsed,
                "top_models_csv": str(top_models_csv),
                "regression_report_json": str(report_json),
            }
            # 若回歸報告 JSON 存在，則補充最佳 R2、Q2、RMSE 與特徵等資訊
            if report_json.exists():
                try:
                    report = json.loads(report_json.read_text(encoding="utf-8"))
                    summary.update(
                        {
                            "best_r2": report.get("metrics", {}).get("r2"),
                            "best_q2": report.get("metrics", {}).get("q2"),
                            "best_rmse": report.get("metrics", {}).get("rmse"),
                            "best_features": "|".join(report.get("best_features", [])),
                            "total_case_seconds_pipeline": report.get("timing_seconds", {}).get("total_case_seconds"),
                        }
                    )
                except Exception as e:
                    print(f"  [WARN] Failed to read report JSON for summary: {e}")

            # 加入總表清單，並將單一分類的摘要存成 JSON
            overall_rows.append(summary)
            Path(case_dir / f"{category}_timing_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        finally:
            # 無論成功或發生錯誤，皆還原此分類覆寫過的環境變數，避免影響下一個分類
            for k_env in overrides.keys():
                if k_env in prev_env:
                    os.environ[k_env] = prev_env[k_env]
                else:
                    os.environ.pop(k_env, None)

        print()

    # 6. 還原全域的 FORCE_K 環境變數
    if prev_force_k is None:
        os.environ.pop("FORCE_K", None)
    else:
        os.environ["FORCE_K"] = prev_force_k

    # 7. 將所有分類的執行結果彙整輸出成 all_cases_summary.csv
    if overall_rows:
        try:
            import pandas as pd
            pd.DataFrame(overall_rows).to_csv(
                results_root / "all_cases_summary.csv",
                index=False,
                encoding="utf-8-sig",  # 使用 utf-8-sig 確保 Excel 開啟時中文不亂碼
            )
        except Exception as e:
            print(f"[WARN] Failed to write all_cases_summary.csv: {e}")

    print("=== All regressions finished. ===")


def run_all_features(base: Path) -> None:
    """Only extract features CSV for all four cases."""
    _ensure_import_local_modules(base)
    from extractor_regr_paper_descriptors import build_features_from_mapping  # type: ignore

    os.environ["ATOM_ONLY"] = "1"
    os.environ["PAIR_ONLY_AR"] = "1"
    os.environ["PAIR_ENGINEERED"] = "0"

    for k_env, v_env in GLOBAL_ENV.items():
        os.environ[k_env] = str(v_env)

    results_root = base / RESULTS_DIRNAME
    results_root.mkdir(parents=True, exist_ok=True)

    for case in CASES:
        category = case["category"]
        log_folder = base / _norm_rel(case["log_subdir"])
        mapping_csv = base / f"{category}_mapping.csv"
        xlsx_path = base / _norm_rel(case["xlsx"])
        target = case["target"]

        case_dir = results_root / category
        case_dir.mkdir(parents=True, exist_ok=True)
        out_prefix = case_dir / category

        print("=" * 80)
        print(f"=== Extracting features for {category} ===")
        print(f"  mapping_csv: {mapping_csv}")
        print(f"  log_folder : {log_folder}")
        print(f"  xlsx_path  : {xlsx_path}")

        if not mapping_csv.exists():
            print(f"  [WARN] mapping CSV not found: {mapping_csv}")
            continue
        if not xlsx_path.exists():
            print(f"  [WARN] kinetics xlsx not found: {xlsx_path}")
            continue

        overrides = CASE_ENV_OVERRIDES.get(category, {})
        prev_env = {k: os.environ.get(k) for k in overrides.keys()}

        try:
            for k_env, v_env in overrides.items():
                os.environ[k_env] = str(v_env)

            build_features_from_mapping(
                mapping_csv=str(mapping_csv),
                log_folder=str(log_folder),
                xlsx_path=str(xlsx_path),
                target=target,
                output_prefix=str(out_prefix),
                category_name=category,
            )
        finally:
            for k_env in overrides.keys():
                if prev_env[k_env] is None:
                    os.environ.pop(k_env, None)
                else:
                    os.environ[k_env] = prev_env[k_env]

        print()

    print("=== All feature extraction finished. ===")


def run_all_models(base: Path, open_plots: bool = False) -> None:
    """Only fit models from existing *_features.csv files."""
    _ensure_import_local_modules(base)
    from extractor_regr_paper_descriptors import run_regression_from_features_csv  # type: ignore

    results_root = base / RESULTS_DIRNAME
    results_root.mkdir(parents=True, exist_ok=True)

    if open_plots:
        os.environ["OPEN_PLOTS"] = "1"

    prev_force_k = os.environ.get("FORCE_K")
    os.environ["FORCE_K"] = ",".join(str(k) for k in K_LIST)

    overall_rows = []

    for case in CASES:
        case_t0 = time.time()
        category = case["category"]
        target = case["target"]
        case_dir = results_root / category
        features_csv = case_dir / f"{category}_features.csv"
        out_prefix = case_dir / category

        print("=" * 80)
        print(f"=== Running model for {category} from existing features ===")
        print(f"  features_csv: {features_csv}")

        if not features_csv.exists():
            print(f"  [WARN] features CSV not found: {features_csv}")
            continue

        overrides = CASE_ENV_OVERRIDES.get(category, {})
        prev_env = {k: os.environ.get(k) for k in overrides.keys()}

        try:
            for k_env, v_env in overrides.items():
                os.environ[k_env] = str(v_env)

            run_regression_from_features_csv(
                features_csv=str(features_csv),
                target=target,
                max_features=max(3, max(K_LIST)),
                output_prefix=str(out_prefix),
                category_name=category,
                open_browser=open_plots,
            )

            report_json = case_dir / f"{category}_regression_report.json"
            top_models_csv = case_dir / f"{category}_top_models_by_k.csv"
            summary = {
                "category": category,
                "target": target,
                "elapsed_seconds_batch_runner": round(time.time() - case_t0, 6),
                "features_csv": str(features_csv),
                "top_models_csv": str(top_models_csv),
                "regression_report_json": str(report_json),
            }
            if report_json.exists():
                try:
                    report = json.loads(report_json.read_text(encoding="utf-8"))
                    summary.update(
                        {
                            "best_r2": report.get("metrics", {}).get("r2"),
                            "best_q2": report.get("metrics", {}).get("q2"),
                            "best_rmse": report.get("metrics", {}).get("rmse"),
                            "best_features": "|".join(report.get("best_features", [])),
                        }
                    )
                except Exception as e:
                    print(f"  [WARN] Failed to read report JSON for summary: {e}")

            overall_rows.append(summary)

        finally:
            for k_env in overrides.keys():
                if prev_env[k_env] is None:
                    os.environ.pop(k_env, None)
                else:
                    os.environ[k_env] = prev_env[k_env]

        print()

    if prev_force_k is None:
        os.environ.pop("FORCE_K", None)
    else:
        os.environ["FORCE_K"] = prev_force_k

    if overall_rows:
        try:
            import pandas as pd
            pd.DataFrame(overall_rows).to_csv(
                results_root / "all_cases_summary.csv",
                index=False,
                encoding="utf-8-sig",
            )
        except Exception as e:
            print(f"[WARN] Failed to write all_cases_summary.csv: {e}")

    print("=== All model fitting finished. ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE, help="Project root folder")
    parser.add_argument("--skip-mapping", action="store_true", help="Skip Step 1 mapping extraction")
    parser.add_argument("--skip-regression", action="store_true", help="Skip regression/model fitting step")
    parser.add_argument("--features-only", action="store_true", help="Only extract *_features.csv, do not fit models")
    parser.add_argument("--model-only", action="store_true", help="Only fit models from existing *_features.csv")
    parser.add_argument(
        "--features-then-model",
        action="store_true",
        help="Extract features for all cases and then fit models from the generated feature CSVs.",
    )
    parser.add_argument("--open-plots", action="store_true", help="Auto-open Plotly HTML in browser")
    args = parser.parse_args()

    start_time = time.time()

    if args.features_only and args.model_only:
        raise SystemExit("--features-only and --model-only cannot be used together.")
    if args.features_only and args.features_then_model:
        raise SystemExit("--features-only and --features-then-model cannot be used together.")
    if args.model_only and args.features_then_model:
        raise SystemExit("--model-only and --features-then-model cannot be used together.")

    base = Path(args.base).expanduser().resolve()
    print(f"[INFO] BASE = {base}")

    if not args.skip_mapping and not args.model_only:
        run_mapping_extraction(base)

    if args.features_only:
        run_all_features(base)
    elif args.model_only:
        run_all_models(base, open_plots=args.open_plots)
    elif args.features_then_model:
        run_all_features(base)
        run_all_models(base, open_plots=args.open_plots)
    elif not args.skip_regression:
        run_all_features(base)
        print("\n[INFO] Feature CSVs are ready. Compare the four cases first, then run with --model-only when you are satisfied.\n")

    elapsed = time.time() - start_time
    print("\n>>> All done. <<<")
    print(f"Total elapsed time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
