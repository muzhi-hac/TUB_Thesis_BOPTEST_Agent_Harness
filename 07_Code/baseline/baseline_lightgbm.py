import sys, numpy as np, pandas as pd, lightgbm as lgb
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error as MAE, mean_pinball_loss as PB
df=pd.read_csv(sys.argv[1]).iloc[8760:].reset_index(drop=True).copy()
df["dt"]=pd.to_datetime(df.timestamp_model_local)
f=pd.DataFrame({"T":df.outdoor_temperature_c,"sol":df.global_horizontal_solar_w_m2,"rh":df.outdoor_relative_humidity_pct,"wind":df.wind_speed_m_s,
 "hour":df.dt.dt.hour,"occ":df[[c for c in df if c.startswith("Occupancy[")]].sum(1),
 "heaSet":df["LowerSetp[cor]"],"T6":df.outdoor_temperature_c.rolling(6,min_periods=1).mean(),
 "T24":df.outdoor_temperature_c.rolling(24,min_periods=1).mean(),"sol6":df.global_horizontal_solar_w_m2.rolling(6,min_periods=1).mean()})
doy=df.dt.dt.dayofyear; f["doy_s"]=np.sin(2*np.pi*doy/365); f["doy_c"]=np.cos(2*np.pi*doy/365)
wk=np.arange(len(df))//168; pos=np.arange(len(df))%168
tr=(wk%4<3)&~((wk%4==2)&(pos>=144)); te=(wk%4==3)&(pos>=24)   # 1-day gap before test week
sets={"weather+schedule":[c for c in f if not c.startswith("doy")],"+day-of-year":list(f.columns)}
rows=[]; keep={}
for name,feat in sets.items():
  for tg in ["heating_kw","cooling_kw","hvac_electric_kw"]:
    y=df[tg].values; P={}
    for q in (0.1,0.5,0.9):
        m=lgb.LGBMRegressor(objective="quantile",alpha=q,n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=20,verbose=-1,random_state=0)
        P[q]=np.clip(m.fit(f.loc[tr,feat],y[tr]).predict(f.loc[te,feat]),0,None)
    P[0.1],P[0.5],P[0.9]=np.sort(np.vstack([P[0.1],P[0.5],P[0.9]]),0)
    yt=y[te]; act=yt>0.5
    rmse=lambda a,b: np.sqrt(np.mean((a-b)**2))
    rows.append(dict(features=name,target=tg,MAE=MAE(yt,P[0.5]),CVRMSE_all=100*rmse(yt,P[0.5])/yt.mean(),
      CVRMSE_active=100*rmse(yt[act],P[0.5][act])/yt[act].mean(),active_share=act.mean()*100,
      pinball=np.mean([PB(yt,P[q],alpha=q) for q in (0.1,0.5,0.9)]),cov=100*np.mean((yt>=P[0.1])&(yt<=P[0.9]))))
    if name=="weather+schedule": keep[tg]=(df.dt[te].values,yt,P)
r=pd.DataFrame(rows).round(2); print(r.to_string(index=False))
fig,ax=plt.subplots(3,1,figsize=(11,8),dpi=110)
for a,(tg,mo) in zip(ax,[("heating_kw",1),("cooling_kw",7),("hvac_electric_kw",7)]):
    t,yt,P=keep[tg]; i=np.where(pd.to_datetime(t).month==mo)[0][:120]
    a.plot(t[i],yt[i],"k",lw=1.4,label="actual"); a.plot(t[i],P[0.5][i],"--",lw=1.2,label="P50")
    a.fill_between(t[i],P[0.1][i],P[0.9][i],alpha=.25,label="P10–P90"); a.set_title(f"{tg} – test days (month {mo})"); a.legend(fontsize=8); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(sys.argv[2]); print("saved")
