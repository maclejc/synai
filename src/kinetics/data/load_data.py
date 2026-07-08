import pandas as pd
import numpy as np
from openpyxl import load_workbook
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils.paths import resolve

def load_dmps(path: str = str(resolve("data", "raw", "kinetics", "all_data.xlsx"))) -> pd.DataFrame:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb['DMPS']
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    data_rows = rows[1:]

    records = []
    col_counts = {}
    col_info = []

    for i, col_name in enumerate(header[1:], start=1):
        if col_name is None:
            continue
        key = col_name
        col_counts[key] = col_counts.get(key, 0) + 1
        rep_idx = col_counts[key]

        parts = str(col_name).split('_')
        asyn_uM = float(parts[0])
        dmps_uM = float(parts[3])

        excluded = (asyn_uM == 5 and dmps_uM == 100 and rep_idx == 1)
        col_info.append((i, asyn_uM, dmps_uM, rep_idx, excluded))

    for row in data_rows:
        t = row[0]
        if t is None:
            continue
        for (col_idx, asyn, dmps, rep, excluded) in col_info:
            val = row[col_idx]
            if val is None:
                continue
            outlier = False
            if isinstance(val, str) and '*' in val:
                val = float(val.replace('*', ''))
                outlier = True
            records.append({
                'time': float(t),
                'asyn_uM': asyn,
                'dmps_uM': dmps,
                'replicate': rep,
                'ThT': float(val),
                'outlier_flag': outlier,
                'excluded': excluded,
                'sheet': 'DMPS'
            })

    wb.close()
    return pd.DataFrame(records)


def load_dmps_dmpc(path: str = str(resolve("data", "raw", "kinetics", "all_data.xlsx"))) -> pd.DataFrame:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb['DMPS_DMPC ']
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    data_rows = rows[1:]

    records = []
    col_counts = {}
    col_info = []

    for i, col_name in enumerate(header[1:], start=1):
        if col_name is None:
            continue
        col_counts[col_name] = col_counts.get(col_name, 0) + 1
        rep_idx = col_counts[col_name]

        outlier_flag_col = 'outlier' in str(col_name).lower()

        if 'aS ratio' in str(col_name) or 'DMPS control' in str(col_name):
            exp_group = 'aS_ratio'
            if 'DMPS control' in str(col_name):
                ratio_val = 0.0
            else:
                ratio_val = float(str(col_name).split('aS ratio ')[-1])
            condition_label = col_name
        elif 'lipids ratio' in str(col_name):
            exp_group = 'lipids_ratio'
            ratio_val = float(str(col_name).replace('lipids ratio ', '').replace(' outlier', ''))
            condition_label = col_name
        else:
            continue

        col_info.append((i, exp_group, condition_label, ratio_val, rep_idx, outlier_flag_col))

    for row in data_rows:
        t = row[0]
        if t is None:
            continue
        for (col_idx, exp_group, cond_label, ratio_val, rep, outlier_col) in col_info:
            val = row[col_idx]
            if val is None:
                continue
            records.append({
                'time': float(t),
                'exp_group': exp_group,
                'condition_label': cond_label,
                'ratio_value': ratio_val,
                'replicate': rep,
                'ThT': float(val),
                'outlier_flag': outlier_col,
                'sheet': 'DMPS_DMPC'
            })

    wb.close()
    return pd.DataFrame(records)


if __name__ == "__main__":
    print("Loading DMPS sheet...")
    df_dmps = load_dmps()
    print(f"  Loaded {len(df_dmps)} records from DMPS")
    print(f"  Time range: {df_dmps['time'].min():.2f} - {df_dmps['time'].max():.2f} hours")
    print(f"  Unique conditions: {df_dmps.groupby(['asyn_uM', 'dmps_uM']).ngroups}")

    print("\nLoading DMPS_DMPC sheet...")
    df_dmpc = load_dmps_dmpc()
    print(f"  Loaded {len(df_dmpc)} records from DMPS_DMPC")
    print(f"  Time range: {df_dmpc['time'].min():.2f} - {df_dmpc['time'].max():.2f} hours")
    print(f"  Unique conditions: {df_dmpc.groupby(['exp_group', 'ratio_value']).ngroups}")

    df_dmps.to_csv(str(resolve("data", "processed", "kinetics", "dmps_curves.csv")), index=False)
    df_dmpc.to_csv(str(resolve("data", "processed", "kinetics", "dmps_dmpc_curves.csv")), index=False)
    print("\n✓ Saved to data/processed/kinetics/")
