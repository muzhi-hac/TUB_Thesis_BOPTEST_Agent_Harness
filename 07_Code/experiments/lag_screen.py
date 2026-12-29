"""Exploratory OLS screen on training blocks ONLY. No claim about detection."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'src'))
from features import build_features
from splits import make_split_labels

def screen(data):
    groups={'none':[], 'lag1':[1], 'lag123':[1,2,3], 'lag1_24':[1,24],
            'lag123_24':[1,2,3,24], 'all24':list(range(1,25))}
    for b in ['office','residential']:
        df=pd.read_csv(next(data.glob(b+'_*/timeseries.csv')))
        if not df.sim_time_s.diff().dropna().eq(3600).all():
            raise ValueError('Need contiguous hourly observations')
        x=build_features(df)[['T_out','solar','hour','occupancy']].to_numpy()
        day=((df.sim_time_s-3600)//86400-365).to_numpy()
        train=(make_split_labels(df.sim_time_s)=='train').to_numpy()
        ix=np.flatnonzero(train & (day%28>=2))
        assert train[ix[:,None]-np.arange(25)].all()
        for load in ['heating_kw','cooling_kw','hvac_electric_kw']:
            if df[load].isna().all():continue
            y=df[load].to_numpy().clip(min=0)
            row=dict(building=b,load=load)
            for name,lags in groups.items():
                X=np.column_stack([x[ix]]+[y[ix-k] for k in lags])
                errs=[]
                for cut in [5,7,9,11]:
                    tr=day[ix]//28<cut
                    va=(day[ix]//28>=cut)&(day[ix]//28<cut+2)
                    pred=LinearRegression().fit(X[tr],y[ix[tr]]).predict(X[va]).clip(min=0)
                    errs.extend(abs(pred-y[ix[va]]))
                row['hours']=len(errs)
                row[name]=float(np.mean(errs))
            yield row

if __name__=='__main__':
    print(pd.DataFrame(screen(CODE.parent/'06_Data')).to_csv(index=False,float_format='%.4f'),end='')
