import os

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

def sigmoid_model(t, F_min, F_max, k, t_half):
    """
    四参数Sigmoid模型: F(t) = F_min + (F_max - F_min) / (1 + exp(-k*(t - t_half)))
    参数:
      F_min   - 基线荧光（聚集前）
      F_max   - 平台荧光（聚集完成）
      k       - 速率常数（控制曲线陡峭程度）
      t_half  - 半最大时间（荧光达到F_min和F_max中点的时刻）
    """
    return F_min + (F_max - F_min) / (1 + np.exp(-k * (t - t_half)))

def fit_curve(time: np.ndarray, ThT: np.ndarray) -> dict:
    """
    对单条ThT荧光动力学曲线进行Sigmoid拟合

    参数:
      time - 时间点数组（小时）
      ThT  - 对应的ThT荧光强度数组

    返回:
      包含拟合参数(F_min, F_max, k, t_half)、拟合质量(r_squared, fit_quality)
      以及衍生指标(t_lag延滞期, t_plateau平台期)的字典
    """
    # 第一步：Savitzky-Golay滤波平滑，去除高频噪声（窗口51，3阶多项式）
    if len(ThT) > 51:
        ThT_smooth = savgol_filter(ThT, window_length=51, polyorder=3)
    else:
        ThT_smooth = ThT.copy()

    # 第二步：估计初始参数，为curve_fit提供合理的起点
    F_min_init = np.mean(ThT_smooth[:10])      # 前10个点的均值作为基线估计
    F_max_init = np.mean(ThT_smooth[-20:])      # 后20个点的均值作为平台估计
    grad = np.gradient(ThT_smooth, time)         # 计算荧光变化率（梯度）
    t_half_init = time[np.argmax(grad)]          # 梯度最大处对应的时间作为t_half初值
    k_init = 4.0 / max(t_half_init * 0.3, 1.0)  # 根据t_half估算速率常数初值

    # 第三步：设置参数搜索边界，防止拟合发散
    p0 = [F_min_init, F_max_init, k_init, t_half_init]
    bounds = (
        [0, F_min_init, 0, time.min()],           # 下界
        [F_min_init * 2, ThT_smooth.max() * 1.5, 10, time.max()]  # 上界
    )

    try:
        # 第四步：非线性最小二乘拟合（Levenberg-Marquardt带边界）
        popt, _ = curve_fit(sigmoid_model, time, ThT_smooth,
                            p0=p0, bounds=bounds, maxfev=10000)
        F_min, F_max, k, t_half = popt
        ThT_pred = sigmoid_model(time, *popt)

        # 第五步：计算R²评估拟合质量
        ss_res = np.sum((ThT_smooth - ThT_pred) ** 2)        # 残差平方和
        ss_tot = np.sum((ThT_smooth - ThT_smooth.mean()) ** 2)  # 总平方和
        r2 = 1 - ss_res / (ss_tot + 1e-10)

        # 第六步：从Sigmoid参数推导延滞期和平台期
        # 定义：曲线偏离基线2/k的时刻为lag起点，接近平台2/k的时刻为plateau终点
        t_lag = t_half - 2.0 / k
        t_plateau = t_half + 2.0 / k

        return {
            'F_min': F_min, 'F_max': F_max, 'k': k, 't_half': t_half,
            'r_squared': r2,
            'fit_quality': 'good' if r2 >= 0.85 else 'poor',  # R²≥0.85视为良好拟合
            't_lag': max(t_lag, 0.0),
            't_plateau': min(t_plateau, time.max())
        }
    except Exception as e:
        # 拟合失败时返回NaN，不中断批量处理
        return {
            'F_min': np.nan, 'F_max': np.nan, 'k': np.nan, 't_half': np.nan,
            'r_squared': np.nan, 'fit_quality': 'failed',
            't_lag': np.nan, 't_plateau': np.nan
        }

def fit_all_curves(df: pd.DataFrame, meta: pd.DataFrame, save_path: str | None = None) -> pd.DataFrame:
    """
    批量拟合所有动力学曲线

    参数:
      df        - 包含所有曲线数据的DataFrame（curve_id, time, ThT列）
      meta      - 曲线元数据DataFrame（curve_id, excluded等列）
      save_path - 拟合结果CSV保存路径；为None时不保存文件

    返回:
      包含所有曲线拟合参数的DataFrame
    """
    results = []
    for _, row in meta.iterrows():
        # 跳过被标记为异常的曲线
        if row['excluded']:
            results.append({'curve_id': row['curve_id'], **{k: np.nan for k in
                ['F_min','F_max','k','t_half','r_squared','fit_quality','t_lag','t_plateau']}})
            continue

        # 提取单条曲线数据并按时间排序
        mask = (df['curve_id'] == row['curve_id'])
        sub = df[mask].sort_values('time')
        params = fit_curve(sub['time'].values, sub['ThT'].values)
        results.append({'curve_id': row['curve_id'], **params})

    params_df = pd.DataFrame(results)

    # 仅在传入save_path时保存，并自动创建父目录
    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        params_df.to_csv(save_path, index=False)

    return params_df


if __name__ == "__main__":
    # 获取当前脚本所在的目录
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # 向上退 3 级（models -> kinetics -> src -> project根目录），然后再进入 data 文件夹
    project_root = os.path.normpath(os.path.join(BASE_DIR, '..', '..', '..'))
    data_path = os.path.join(project_root, 'data', 'processed', 'kinetics')
    curves_file = os.path.join(data_path, 'all_curves_long.csv')
    meta_file = os.path.join(data_path, 'all_curves_meta.csv')
    output_file = os.path.join(data_path, 'kinetic_params.csv')

    print(f"Project root: {project_root}")
    print(f"Loading curve data from {data_path} ...")
    df = pd.read_csv(curves_file)
    meta = pd.read_csv(meta_file)

    print(f"Fitting {len(meta)} curves...")
    params = fit_all_curves(df, meta, save_path=output_file)

    good = (params['fit_quality'] == 'good').sum()
    poor = (params['fit_quality'] == 'poor').sum()
    failed = (params['fit_quality'] == 'failed').sum()
    mean_r2 = params[params['fit_quality'] == 'good']['r_squared'].mean()

    print(f"\nFitting results:")
    print(f"  Good fits (R^2>=0.85): {good}")
    print(f"  Poor fits: {poor}")
    print(f"  Failed: {failed}")
    print(f"  Mean R^2 (good fits): {mean_r2:.3f}")

    print(f"\nSaved to {output_file}")
