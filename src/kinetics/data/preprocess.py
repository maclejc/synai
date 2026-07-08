import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils.paths import resolve

def normalize_curves(df: pd.DataFrame, method: str = 'minmax_per_curve') -> pd.DataFrame:
    df = df.copy()
    df['ThT_norm'] = np.nan
    df['ThT_min'] = np.nan
    df['ThT_max'] = np.nan

    if method == 'minmax_per_curve':
        group_cols = ['sheet', 'replicate']
        if 'asyn_uM' in df.columns:
            group_cols += ['asyn_uM', 'dmps_uM']
        else:
            group_cols += ['exp_group', 'ratio_value']

        for keys, grp in df.groupby(group_cols):
            vmin = grp['ThT'].min()
            vmax = grp['ThT'].max()
            norm = (grp['ThT'] - vmin) / (vmax - vmin + 1e-8)
            df.loc[grp.index, 'ThT_norm'] = norm
            df.loc[grp.index, 'ThT_min'] = vmin
            df.loc[grp.index, 'ThT_max'] = vmax

    elif method == 'zscore_per_sheet':
        for sheet, grp in df.groupby('sheet'):
            mu = grp['ThT'].mean()
            sigma = grp['ThT'].std()
            df.loc[grp.index, 'ThT_norm'] = (grp['ThT'] - mu) / sigma

    return df


def build_curve_meta(df_dmps: pd.DataFrame, df_dmpc: pd.DataFrame) -> pd.DataFrame:
    records = []
    cid = 0

    for (asyn, dmps, rep), grp in df_dmps.groupby(['asyn_uM', 'dmps_uM', 'replicate']):
        records.append({
            'curve_id': cid,
            'sheet': 'DMPS',
            'asyn_uM': asyn,
            'dmps_uM': dmps,
            'ratio_value': asyn / dmps,
            'exp_group': 'concentration',
            'replicate': rep,
            'n_points': len(grp),
            'ThT_min': grp['ThT'].min(),
            'ThT_max': grp['ThT'].max(),
            'excluded': grp['excluded'].any(),
            'outlier_flag': grp['outlier_flag'].any()
        })
        cid += 1

    for (eg, rv, rep), grp in df_dmpc.groupby(['exp_group', 'ratio_value', 'replicate']):
        records.append({
            'curve_id': cid,
            'sheet': 'DMPS_DMPC',
            'asyn_uM': None,
            'dmps_uM': None,
            'ratio_value': rv,
            'exp_group': eg,
            'replicate': rep,
            'n_points': len(grp),
            'ThT_min': grp['ThT'].min(),
            'ThT_max': grp['ThT'].max(),
            'excluded': False,
            'outlier_flag': grp['outlier_flag'].any()
        })
        cid += 1

    return pd.DataFrame(records)


if __name__ == "__main__":
    print("Loading processed curves...")
    df_dmps = pd.read_csv(str(resolve("data", "processed", "kinetics", "dmps_curves.csv")))
    df_dmpc = pd.read_csv(str(resolve("data", "processed", "kinetics", "dmps_dmpc_curves.csv")))

    print("Normalizing DMPS curves...")
    df_dmps = normalize_curves(df_dmps)

    print("Normalizing DMPS_DMPC curves...")
    df_dmpc = normalize_curves(df_dmpc)

    print("Building curve metadata...")
    meta = build_curve_meta(df_dmps, df_dmpc)
    print(f"  Total curves: {len(meta)}")
    print(f"  DMPS curves: {len(meta[meta['sheet']=='DMPS'])}")
    print(f"  DMPS_DMPC curves: {len(meta[meta['sheet']=='DMPS_DMPC'])}")
    print(f"  Excluded curves: {meta['excluded'].sum()}")

    df_dmps['curve_id'] = -1
    df_dmpc['curve_id'] = -1

    for _, row in meta.iterrows():
        cid = row['curve_id']
        if row['sheet'] == 'DMPS':
            mask = ((df_dmps['asyn_uM'] == row['asyn_uM']) &
                    (df_dmps['dmps_uM'] == row['dmps_uM']) &
                    (df_dmps['replicate'] == row['replicate']))
            df_dmps.loc[mask, 'curve_id'] = cid
        else:
            mask = ((df_dmpc['exp_group'] == row['exp_group']) &
                    (df_dmpc['ratio_value'] == row['ratio_value']) &
                    (df_dmpc['replicate'] == row['replicate']))
            df_dmpc.loc[mask, 'curve_id'] = cid

    all_curves = pd.concat([df_dmps, df_dmpc], ignore_index=True)

    all_curves.to_csv(str(resolve("data", "processed", "kinetics", "all_curves_long.csv")), index=False)
    meta.to_csv(str(resolve("data", "processed", "kinetics", "all_curves_meta.csv")), index=False)

    print("\n✓ Saved:")
    print("  - data/processed/kinetics/all_curves_long.csv")
    print("  - data/processed/kinetics/all_curves_meta.csv")
