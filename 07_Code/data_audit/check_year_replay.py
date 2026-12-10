import sys, pandas as pd, numpy as np
t=pd.read_csv(sys.argv[1])
Y=365*86400
a=t[t.sim_time_s<=Y].set_index(t.sim_time_s[t.sim_time_s<=Y])
b=t[t.sim_time_s>Y].copy(); b.index=b.sim_time_s-Y
j=a.index.intersection(b.index); a=a.loc[j]; b=b.loc[j]
print(len(j))
print("weather identical:", np.allclose(a.outdoor_temperature_c,b.outdoor_temperature_c), np.allclose(a.global_horizontal_solar_w_m2,b.global_horizontal_solar_w_m2))
print("occ identical:", np.allclose(a['Occupancy[cor]'],b['Occupancy[cor]']))
for c in ['heating_kw','cooling_kw','hvac_electric_kw']:
    d=(a[c]-b[c]).abs(); print(c,"max",d.max().round(4),"mean",d.mean().round(5),"rel to mean", (d.mean()/a[c].mean()).round(5), "corr",np.corrcoef(a[c],b[c])[0,1].round(6))
