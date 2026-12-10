import sys, pandas as pd, numpy as np
t=pd.read_csv(sys.argv[1]); d=pd.read_csv(sys.argv[2])
t['ts']=pd.to_datetime(t.timestamp_model_local)
print("time range", t.ts.min(), t.ts.max(), "step uniq", t.sim_time_s.diff().dropna().unique()[:5])
L=['heating_kw','cooling_kw','hvac_electric_kw','outdoor_temperature_c','global_horizontal_solar_w_m2']
print(t[L].describe().round(3).to_string())
t['m']=t.ts.dt.to_period('M')
print(t.groupby('m')[['heating_kw','cooling_kw','hvac_electric_kw','outdoor_temperature_c']].mean().round(2).to_string())
for c in ['heating_kw','cooling_kw','hvac_electric_kw']:
    print(c,"neg:",(t[c]<0).sum(),"~zero(<0.01):",(t[c].abs()<0.01).mean().round(3))
# controls / schedules variability
ctrl=[c for c in t.columns if c.endswith('_u')]
v=t[ctrl].nunique().sort_values(); print("\ncontrols nunique:\n", v.to_string())
sch=[c for c in t.columns if c.startswith(('Occupancy','LowerSetp','UpperSetp'))]
print(t[sch].nunique().to_string())
print("occupancy values cor:", sorted(t['Occupancy[cor]'].round(2).unique())[:10])
print("LowerSetp cor:", sorted((t['LowerSetp[cor]']-273.15).round(2).unique()))
print("UpperSetp cor:", sorted((t['UpperSetp[cor]']-273.15).round(2).unique()))
# weekday pattern of electric
t['hour']=t.ts.dt.hour; t['dow']=t.ts.dt.dayofweek
print(t.pivot_table(index='hour',columns='dow',values='hvac_electric_kw',aggfunc='mean').round(1).iloc[::3].to_string())
# year-over-year
t['y']=t.ts.dt.year
print(t.groupby('y')[['heating_kw','cooling_kw','hvac_electric_kw','outdoor_temperature_c']].mean().round(3).to_string())
# check daily consistency
t2=t.copy(); t2['day']=((t2.sim_time_s-1)//86400)
dm=t2.groupby('day').heating_kw.mean().values
print("daily mean match:", np.allclose(dm, d.sample_mean_heating_kw.values, atol=1e-6))
# zone temps vs setpoints violation
for z in ['Cor','Nor']:
    tz=t[f'hvac_reaZon{z}_TZon_y']-273.15
    print(z, "TZon range", tz.min().round(1), tz.max().round(1))
# AHU supply temp setpoint
print("TSupSet unique", sorted((t.hvac_oveAhu_TSupSet_u-273.15).round(2).unique())[:10])
# correlations
print(t[['heating_kw','cooling_kw','hvac_electric_kw','outdoor_temperature_c','global_horizontal_solar_w_m2']].corr().round(2).to_string())
