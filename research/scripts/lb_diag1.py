import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
from celeris.panel import get_panel
from celeris import config as C
from celeris.models import lb_gbm, lb_level as LV
p = get_panel()
H = 19
lab = LV.group_labels(p, "fampt")
Yu = p.Yu
rows_out = []
for o in C.BACKTEST_ORIGINS:
    T = p.mpos[o]
    F = lb_gbm.base_forecast(p, T, H)
    hmax = min(H, p.T_end - T)
    for g in np.unique(lab):
        rows = np.flatnonzero(lab == g)
        fam = g.split("|")[0]
        model = LV.fit_growth_model(p, T, rows, fam)
        if model is None:
            continue
        path, M = LV.group_path(p, T, H, rows, model, "raw")
        if len(M) < 8:
            continue
        act = np.nansum(Yu[M, T + 1:T + 1 + hmax], 0)
        gb = F[M, :hmax].sum(0)
        Yi, ok = LV._hist(p, T)
        trail = Yi[M, T - 11:T + 1].sum()
        # realised yoy growth over the horizon vs predicted
        ts = np.arange(T + 1, T + 1 + hmax)
        gr_pred = LV.predicted_growth(p, model, ts)
        rows_out.append(dict(o=o, g=g[:24], nM=len(M), term=f"{model['terms'][0][0][:8]}@{model['terms'][0][1]}", b=model["coef"][1],
                             a=model["coef"][0], r2=model["r2"], act_trail=act.sum() / trail * 12 / hmax,
                             gbm_trail=gb.sum() / trail * 12 / hmax, path_trail=path[:hmax].sum() / trail * 12 / hmax,
                             gr_pred12=gr_pred[:12].mean()))
D = pd.DataFrame(rows_out)
print(D.round(3).to_string())
D["e_gbm"] = np.log(D.gbm_trail / D.act_trail); D["e_path"] = np.log(D.path_trail / D.act_trail)
print(D.groupby("o")[["e_gbm", "e_path"]].agg(lambda x: np.sqrt((x ** 2).mean())).round(3))
print("overall rmse", np.sqrt((D.e_gbm ** 2).mean()).round(4), np.sqrt((D.e_path ** 2).mean()).round(4))
