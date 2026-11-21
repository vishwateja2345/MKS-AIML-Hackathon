"""Run the locked, verified experiments. No external observations or network calls."""
from pathlib import Path
import json,sys,subprocess,tempfile
import numpy as np,pandas as pd
from race import *
from bands import intervals,interval_metrics,portfolio,paired_blocks
from evaluate import price_forecast,verify_submission
COLS=KEY+DIMS+['Demand','Score_Eligible','Units_Sold','Unit_Price_USD','Revenue_USD']
def global_input(raw,out):
    return pd.read_csv(out/'history.csv.gz',usecols=COLS),pd.read_csv(raw/'test.csv'),pd.read_csv(out/'master.csv'),pd.read_csv(out/'macro.csv'),pd.read_csv(raw/'events_calendar.csv')
def vint(raw,o):
    close=str((pd.Period(o,'M')+1).start_time.date());
    with tempfile.TemporaryDirectory(prefix='celeris-vintage-') as folder:
        d=Path(folder);subprocess.run([sys.executable,str(Path(__file__).with_name('clean.py')),'--input',str(raw),'--out',folder,'--through',o,'--as-of',close],check=True);return pd.read_csv(d/'history.csv.gz',usecols=COLS),pd.read_csv(d/'master.csv'),pd.read_csv(d/'macro.csv')
def roster(full,m,o):
    v=full[full.Date.between(str(pd.Period(o,'M')+1),str(pd.Period(o,'M')+19))].reset_index(drop=True);f=v[KEY+DIMS].copy();f['Year']=f.Date.str[:4].astype(int);f['Month']=f.Date.str[5:].astype(int);f['SKU_Description']=f.SKU_ID.map(m.set_index('SKU_ID').SKU_Description);return f,v.Demand.where(v.Score_Eligible.eq(1)).to_numpy(float)
def run_models(raw,out):
    hist,test,m,x,e=global_input(raw,out);dev=[]
    def simulate(o,names):
        h,fm,fx=vint(raw,o);f,y=roster(hist,fm,o);assert h.Date.max()<=o and f.Date.min()>o;v=fit(h,f,fm,fx,e,o,names);v['Actual']=y;return v.loc[np.isfinite(y)].reset_index(drop=True)
    for o in DEV:
        print('Development fit:',o,flush=True); dev.append(simulate(o,CAND))
    rec,ds=freeze(dev,out);print('Locked selection:',rec['selected'],rec['calibration'],flush=True);choice=rec['selected'];names=list(dict.fromkeys(BENCH+['ML',choice]));hold=simulate(CHECK,names);stress=simulate(STRESS,names);final=fit(hist,test,m,x,e,LAST,names);finish(out,hist,test,m,e,dev,rec,hold,stress,final)

def finish(out,hist,test,master,events,dev,rec,hold,stress,final):
    choice=rec['selected'];kind=rec['calibration'];dv=pd.concat(dev,ignore_index=True);cv=pd.concat([dv,hold],ignore_index=True); fnames=[x for x in CAND if x in final]; detail=final.copy();
    for frame,train in [(hold,dv),(detail,cv)]:
        q=intervals(train,frame,choice,kind);frame[['P10','P50','P90']]=q
    hold['Covered']=(hold.Actual>=hold.P10)&(hold.Actual<=hold.P90);hold.to_csv(out/'holdout.csv.gz',index=False,float_format='%.8g');info=metric(hold,choice);iscores=[];summ=[]
    for zone,rows,names in [('development',dev[0],CAND),('development',dev[1],CAND),('check',hold,[k for k in CAND if k in hold]),('early_stress',stress,[k for k in CAND if k in stress])]:
        o=rows.Origin.iloc[0];
        for c in list(dict.fromkeys(names)):summ.append(dict(Origin=o,Start=str(pd.Period(o,'M')+1),End=str(pd.Period(o,'M')+19),Method=c,Role=zone,**metric(rows,c)))
    scores=pd.DataFrame(summ);scores.to_csv(out/'model_comparison.csv',index=False);tbl=[]
    for k in ('Product_Family','Region','Horizon','Sales_Channel','Cadence','Cold_Start'):
        for val,grp in hold.groupby(k,dropna=False):tbl.append(dict(Dimension=k,Level=val,**metric(grp,choice),Interval_coverage=float(grp.Covered.mean())))
    pd.DataFrame(tbl).to_csv(out/'accuracy_by_segment.csv',index=False)
    for alg in ['Legacy','OrderRegime']:
        for phase,tr,app in [('Development_2',dev[0],dev[1]),('Check',dv,hold)]:iscores.append(dict(Period=phase,Method=alg,Selected=(alg==kind),**interval_metrics(app.Actual,intervals(tr,app,choice,alg))))
    pd.DataFrame(iscores).to_csv(out/'interval_diagnostics.csv',index=False);comp=paired_blocks(hold,choice);(out/'paired_uncertainty.json').write_text(json.dumps(comp,indent=2));
    Port=portfolio(cv,detail,choice);ph=portfolio(dv,hold,choice);ph['Covered']=(ph.Lower_scenario<=ph.Actual)&(ph.Actual<=ph.Upper_scenario);Port.to_csv(out/'portfolio_scenarios.csv',index=False);ph.to_csv(out/'portfolio_check.csv',index=False)
    detail=detail.merge(test[KEY+['SKU_Description']],on=KEY,how='left',validate='one_to_one',sort=False);detail=price_forecast(detail,hist,master,events);detail.to_csv(out/'forecast_detail.csv.gz',index=False,float_format='%.10g');sub=detail[KEY+['P50']].rename(columns={'P50':'Units_Sold_Forecast'});sub.to_csv(out/'submission.csv',index=False);verify_submission(sub,test,master,detail);levels=[]
    for label,k in [('Company',[]),('Business unit',['Business_Unit']),('Family',['Business_Unit','Product_Family']),('Region',['Region']),('Family / Region',['Product_Family','Region']),('SKU',['SKU_ID'])]:
        g=detail.groupby(['Date']+k,as_index=False)[['P50','P90','Revenue_Forecast_USD']].sum().rename(columns={'P50':'Point_units','P90':'Sum_leaf_P90_capacity'});g['Level']=label;levels.append(g)
    pd.concat(levels,ignore_index=True).to_csv(out/'reconciled_plan.csv.gz',index=False,float_format='%.2f');
    card=dict(selected=choice,selection_wape=rec['selection_wape'],calibration=kind,holdout_origin=CHECK,holdout_wape=info['WAPE'],holdout_bias=info['Bias'],holdout_coverage=float(hold.Covered.mean()),holdout_mae=info['MAE'],holdout_rmse=info['RMSE'],holdout_rows=len(hold),holdout_actual_units=info['Actual_units'],point_units=int(sub.Units_Sold_Forecast.sum()),forecast_rows=len(sub),sku_regions=sub.groupby(['SKU_ID','Region']).ngroups,structural_zero_rows=int(final.Structural_zero.sum()),estimated_revenue=float(detail.Revenue_Forecast_USD.sum()),origins=[*DEV,CHECK],stress_origin=STRESS,stress_wape=metric(stress,choice)['WAPE'],portfolio_months_covered=int(ph.Covered.sum()),n_candidates=rec['candidates'],n_benchmarks=len(BENCH));(out/'scorecard.json').write_text(json.dumps(card,indent=2));print('check WAPE, bias, planned units:',card['holdout_wape'],card['holdout_bias'],card['point_units'],flush=True)

def replay(raw,out,scenarios=False):
    from hashlib import sha256
    h,f,m,x,e=global_input(raw,out);rec=json.loads((out/'frozen_selection.json').read_text());c=rec['selected'];ref=pd.read_csv(out/'submission.csv');
    def run(a,b):
        p=fit(h,f,m,a,b,LAST,[c],diag=False);pd.testing.assert_frame_equal(p[KEY],f[KEY]);v=np.rint(p[c]).astype('int64');assert np.isfinite(v).all() and v.ge(0).all() and (v[structural_zero(f,m)]==0).all();return v
    sub=f[KEY].copy();sub['Units_Sold_Forecast']=run(x,e);sa=sha256(sub.to_csv(index=False,lineterminator='\n').encode()).hexdigest();sb=sha256((out/'submission.csv').read_bytes()).hexdigest();assert sa==sb and sub.equals(ref),(sa,sb);receipt={'selected_method':c,'rows':len(f),'all_predictions_match':True,'submission_byte_identical':True,'submission_sha256':sa};(out/'forecast_replay.json').write_text(json.dumps(receipt,indent=2));print('Independent final refit matched submission bytes.',flush=True)
    if not scenarios:return
    s=sub.rename(columns={'Units_Sold_Forecast':'Base'});active=f.Customer_Name.eq('Orion Driveline')&f.Region.eq('North America')&f.Date.between('2027-07','2027-08');target=(e.Scope_Type.eq('Customer')&e.Scope_Value.eq('Orion Driveline | North America')&e.Start_Date.eq('2027-07'));assert target.sum()==1
    for lab,delta in [('PMI_lower',-3),('PMI_higher',3)]:
        mc=x.copy();take=mc.Date>LAST;mc.loc[take,'ISM_Manufacturing_PMI']+=delta;s[lab]=run(mc,e);print('Scenario:',lab,int(s[lab].sum()),flush=True)
    alt=run(x,e.loc[~target].reset_index(drop=True));s['Orion_open']=np.where(active,alt,s.Base);assert (s.loc[~active,'Orion_open']==s.Base[~active]).all() and s.loc[active,'Orion_open'].sum()>s.Base[active].sum();s.to_csv(out/'what_if.csv.gz',index=False);result={'metric':'whole-run unit totals; one input changed at a time','rows':len(s),'base':int(s.Base.sum()),'PMI_minus3':int(s.PMI_lower.sum()),'PMI_plus3':int(s.PMI_higher.sum()),'Orion_without_shutdown':int(s.Orion_open.sum()),'Orion_scoped_rows':int(active.sum()),'Orion_diff_outside_scope':int((s.Orion_open[~active]!=s.Base[~active]).sum())};(out/'what_if_checks.json').write_text(json.dumps(result,indent=2));print('What-if check:',result,flush=True)
