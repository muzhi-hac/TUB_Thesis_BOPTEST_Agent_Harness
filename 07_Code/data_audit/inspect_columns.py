import sys, pandas as pd, numpy as np
d=pd.read_csv(sys.argv[1]); t=pd.read_csv(sys.argv[2])
print("DAILY", d.shape); print(d.columns.tolist()); print(d.head(3).to_string()); print(d.tail(2).to_string())
print(d.isna().sum()[d.isna().sum()>0])
print("\nTS", t.shape); print(len(t.columns)); print(t.columns.tolist())
print(t.head(3).T.head(25).to_string())
na=t.isna().sum(); print("cols with NA:", na[na>0].to_dict())
