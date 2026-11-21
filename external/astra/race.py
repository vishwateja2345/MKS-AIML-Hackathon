"""Train-first model tournament and forecast API. See docs/selection-protocol.md."""
from pathlib import Path
import json
import pandas as pd,numpy as np
from evaluate import KEY,DIMS,BASE,structural_zero,make_baselines
from model import predict
from panel import panel_predict
from benchmarks import extra_bench
from bands import pick_interval
DEV=('2022-01','2023-08'); CHECK='2025-03'; STRESS='2020-06'; LAST='2026-10';
BENCH=BASE+['Calendar_median_3yr','Holt_damped','TSB','ADIDA','Zero']; LEG=['ML','Prediction','Structural','Driver_panel','Ensemble']; PL=['CrossRegion','CrossRegionTrend','Unrestricted_cross','Unrestricted_trend','WithinContract','WithinContractTrend','DriverBank','AdaptiveCalendar','DynamicFactors','Lab_Mixed','Lab_DirectHGB','Lab_Blend']; ATOM=BENCH+LEG+PL
BLENDS={}
for a,b in [('ML','Lab_DirectHGB'),('DynamicFactors','Lab_DirectHGB'),('DynamicFactors','WithinContractTrend'),('AdaptiveCalendar','Lab_Blend')]:
    for w in [.25,.50,.75]:BLENDS[f'{a}_{int(100*(1-w))}_{b}_{int(100*w)}']={a:1-w,b:w}
BLENDS.update({'Factors_Tree_Within':{'DynamicFactors':.50,'Lab_DirectHGB':.25,'WithinContractTrend':.25},'Balanced_four':{'DynamicFactors':.5,'Lab_DirectHGB':.2,'WithinContractTrend':.15,'Lab_Mixed':.15},'Calendar_consensus':{'AdaptiveCalendar':.50,'ML':.25,'Lab_Blend':.25}})
CAND=ATOM+list(BLENDS)

def assembled(d,names):
    for c in names:
        if c in BLENDS:d[c]=sum(w*d[n] for n,w in BLENDS[c].items())
    return d

def fit(h,f,m,x,e,o,names=CAND,diag=True):
    need=set(names)-set(BLENDS)
    for c in names:
        if c in BLENDS:need.update(BLENDS[c]);
    res=f[KEY+DIMS].copy().reset_index(drop=True)
    def take(p,c):
        for j in c:res[j]=p[j].to_numpy()
    if need.intersection(BASE):take(make_baselines(h,f,m,o),set(BASE)&need)
    extra=need.intersection(BENCH)-set(BASE)
    if extra:take(extra_bench(h,f,m,o),extra)
    if diag or need.intersection(LEG):
        p=predict(h,f,m,x,e,o);others=['Scale','Cadence','Order_Probability','Cold_Start','Event_Factor'] if diag else [];take(p,others+list(set(['ML','Structural','Prediction'])&need));
        if need&{'Driver_panel','Ensemble'}:
            z=panel_predict(h,f,m,x,e,o,p.Prediction.to_numpy());
            if 'Driver_panel' in need:res['Driver_panel']=z
            if 'Ensemble' in need:res['Ensemble']=(p.Prediction.to_numpy()+z)*.5
    if need&{'CrossRegion','CrossRegionTrend'}:
        from structural_plus import predict_plus
        take(predict_plus(h,f,m,x,e,o),need&{'CrossRegion','CrossRegionTrend'})
    if need&{'Unrestricted_cross','Unrestricted_trend'}:
        from cross_unrestricted import predict_plus
        take(predict_plus(h,f,m,x,e,o).rename(columns={'CrossRegion':'Unrestricted_cross','CrossRegionTrend':'Unrestricted_trend'}),need&{'Unrestricted_cross','Unrestricted_trend'})
    if need&{'WithinContract','WithinContractTrend'}:
        from transport import predict_transport
        take(predict_transport(h,f,m,x,e,o),need&{'WithinContract','WithinContractTrend'})
    if 'DriverBank' in need:
        from driverbank import predict_bank
        take(predict_bank(h,f,m,x,e,o),['DriverBank'])
    if 'AdaptiveCalendar' in need:
        from adaptive import predict_adaptive
        take(predict_adaptive(h,f,m,x,e,o),['AdaptiveCalendar'])
    if 'DynamicFactors' in need:
        from factors import predict_factor
        take(predict_factor(h,f,m,x,e,o),['DynamicFactors'])
    if need.intersection({'Lab_Mixed','Lab_DirectHGB','Lab_Blend'}):
        from lab_model import predict as lab
        p=lab(h,f,m,e,x,o);pd.testing.assert_frame_equal(f[KEY].reset_index(drop=True),p[KEY].reset_index(drop=True));take(p,need&{'Lab_Mixed','Lab_DirectHGB','Lab_Blend'})
    assembled(res,names); z=structural_zero(f,m);res['Structural_zero']=z; res['Horizon']=pd.PeriodIndex(f.Date,freq='M').asi8-pd.Period(o,'M').ordinal;res['Origin']=o;used=list(dict.fromkeys([*sorted(need),*names]));res[used]=res[used].clip(lower=0);res.loc[z,used]=0;assert np.isfinite(res[used]).all().all() and not res.duplicated(KEY).any();return res

def metric(d,c):
    y=d.Actual.to_numpy();err=np.rint(d[c].to_numpy())-y;den=y.sum();return dict(Rows=len(d),Actual_units=int(den),Absolute_error=float(np.abs(err).sum()),Signed_error=float(err.sum()),WAPE=float(abs(err).sum()/den),Bias=float(err.sum()/den),MAE=float(np.abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))))

def freeze(frames,out):
    scores=[]
    for o,d in zip(DEV,frames):
        for c in CAND:scores.append(dict(Origin=o,Method=c,**metric(d,c)))
    scores=pd.DataFrame(scores);p=scores.groupby('Method',sort=False)[['Absolute_error','Signed_error','Actual_units','Rows']].sum();p['Pooled_WAPE']=p.Absolute_error/p.Actual_units;p['Pooled_bias']=p.Signed_error/p.Actual_units;wide=scores.pivot(index='Method',columns='Origin',values='WAPE');p=p.join(wide);comp=(p.loc['ML','Pooled_WAPE']-p.Pooled_WAPE>=.003)&((p[list(DEV)]-p.loc['ML',list(DEV)].astype(float)).max(1)<=.0025);comp.loc['ML']=True;p['Promotion_eligible']=comp;p=p.sort_values('Pooled_WAPE');winner=p[comp.reindex(p.index)].index[0];q,qs=pick_interval(frames[0],frames[1],winner);rec={'incumbent':'ML','selected':winner,'weights':BLENDS.get(winner,{winner:1.}),'dev_origins':DEV,'selection_wape':p.Pooled_WAPE.to_dict(),'selection_rows':int(p.loc[winner,'Rows']),'candidates':len(CAND),'baselines':len(BENCH),'named_atomic_specifications':len(ATOM),'additional_fixed_blends':len(BLENDS),'dev_promotion_min_pp':.30,'dev_max_fold_deterioration_pp':.25,'calibration':q,'calibration_selection_scores':qs,'selection_information':'Only the two development origins used. Prior incumbent check score was already public. This revision does not tune on check or stress windows.'};(out/'frozen_selection.json').write_text(json.dumps(rec,indent=2));p.to_csv(out/'development_leaderboard.csv',index_label='Method');return rec,scores
