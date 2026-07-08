import pandas as pd
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils.paths import resolve

def label_phases(df: pd.DataFrame, params_df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['phase'] = -1
    df['t_transition_lag2growth'] = np.nan
    df['t_transition_growth2plateau'] = np.nan

    for _, prow in params_df.iterrows():
        cid = prow['curve_id']
        mask = (df['curve_id'] == cid)

        if prow['fit_quality'] == 'failed':
            continue
        elif prow['fit_quality'] == 'poor':
            sub = df[mask]
            df.loc[mask & (df['ThT_norm'] < 0.05), 'phase'] = 0
            df.loc[mask & (df['ThT_norm'] >= 0.05) & (df['ThT_norm'] < 0.85), 'phase'] = 1
            df.loc[mask & (df['ThT_norm'] >= 0.85), 'phase'] = 2
        else:
            t_lag = prow['t_lag']
            t_plat = prow['t_plateau']
            df.loc[mask & (df['time'] < t_lag), 'phase'] = 0
            df.loc[mask & (df['time'] >= t_lag) & (df['time'] < t_plat), 'phase'] = 1
            df.loc[mask & (df['time'] >= t_plat), 'phase'] = 2
            df.loc[mask, 't_transition_lag2growth'] = t_lag
            df.loc[mask, 't_transition_growth2plateau'] = t_plat

    df.to_csv(str(resolve("data", "processed", "kinetics", "phase_labels.csv")), index=False)
    return df


if __name__ == "__main__":
    print("Loading data...")
    df = pd.read_csv(str(resolve("data", "processed", "kinetics", "all_curves_long.csv")))
    params = pd.read_csv(str(resolve("data", "processed", "kinetics", "kinetic_params.csv")))

    print("Labeling phases...")
    df = label_phases(df, params)

    phase_counts = df[df['phase'] >= 0]['phase'].value_counts().sort_index()
    total = len(df[df['phase'] >= 0])

    print(f"\nPhase distribution:")
    print(f"  Lag (0):     {phase_counts.get(0, 0):6d} ({phase_counts.get(0, 0)/total*100:5.1f}%)")
    print(f"  Growth (1):  {phase_counts.get(1, 0):6d} ({phase_counts.get(1, 0)/total*100:5.1f}%)")
    print(f"  Plateau (2): {phase_counts.get(2, 0):6d} ({phase_counts.get(2, 0)/total*100:5.1f}%)")
    print(f"  Failed (-1): {(df['phase'] == -1).sum():6d}")

    print("\n✓ Saved to data/processed/kinetics/phase_labels.csv")
