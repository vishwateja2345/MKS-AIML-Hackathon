import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from celeris.backtest import load_preds, compare
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
res = load_preds(["gbm_v2", "ei_tw"])
print(compare(res, ["gbm_v2", "ei_tw"]).round(4).to_string())
