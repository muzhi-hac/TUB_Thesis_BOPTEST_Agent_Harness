import pandas as pd
path = "~/Desktop/MA_Thesis_BuildingEnergy_LLM/06_Data/residential_bestest_hydronic_heat_pump/timeseries.csv"
d = pd.read_csv(path, usecols=["sim_time_s", "timestamp_model_local", "LowerSetp[1]", "heating_kw"])

# print(d.head())
# n=len(d.iloc[8760:])
# a=d.iloc[8760:][d.columns[0]]
y2 = d.iloc[8760:].copy()
y2["day"]=(y2["sim_time_s"]-3600)//86400
y2["weekday"]=y2["day"]%7
y2["hour"]=(y2["sim_time_s"]-3600)//3600%24
noon=y2[y2["hour"]==12]
result=noon.groupby("weekday")["LowerSetp[1]"].mean()-273.15
y2["ts_weekday"] = pd.to_datetime(y2["timestamp_model_local"]).dt.day_name()

noon = y2[y2["hour"] == 12]
result_ts = noon.groupby("ts_weekday")["LowerSetp[1]"].mean() - 273.15
print(result_ts)
# print(len(result))
# print(result)
# print(y2["day"])
# print(y2["weekday"])
# print(y2["hour"])

#     print(((a.iloc[i])/3600)//24-365, (((a.iloc[i])/3600)//24-365)%7)
# # print(n,n//168,n%168)

# count = 0
# for i in range(len(a)//24):

#     n+=a.iloc[24*i+12].LowerSetp[1]-273.15
#     count+=1
#     print(count,a.iloc[24*i+12].LowerSetp[1]-273.15)
#     if count == 7:
#         print(n/7)
#         count = 0
#         n = 0
