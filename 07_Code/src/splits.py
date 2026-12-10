import pandas as pd
DAYS_YEAR1 = 365      # 第一年天数
CYCLE_DAYS = 28        # 4 周一个周期
def make_split_labels(sim_time_s):
    """sim_time_s: 每行的仿真时间（秒，记的是这一小时结束的时刻）。
      返回同长度的标签 Series。"""
    s = pd.Series(sim_time_s)
      # 第 1 步：算出 day（第二年的第几天，第二年第一天 = 0）
    # print("sim_time_s",s.min(),s.max())
    y2_day=(s-86400*365-3600)//86400
    # print("y2_day",y2_day.min(),y2_day.max())    
    cycle_day=y2_day%28
    # print("cycle_day",cycle_day.min(),cycle_day.max())
    labels=pd.Series("buffer",index=s.index)
    labels.loc[(cycle_day >= 1) & (cycle_day <= 12)] = "train"   # ② 训练
    labels.loc[ (cycle_day >=14) & (cycle_day<=19) ] = "val"                                 #    验证：哪几天？
    labels.loc[ (cycle_day >=21) & (cycle_day<=27) ] = "test"                                #    测试：哪几天？
    # labels.loc[ (cycle_day ==0) | (cycle_day==13)|  (cycle_day==20) ] = "unused" 
    labels.loc[y2_day < 0] = "unused"
    return labels
                     # ③ 第一年：第一年不进入任何集合（负数取余会落进0–27，必须覆盖）。
if __name__ == "__main__":
    path = "~/Desktop/MA_Thesis_BuildingEnergy_LLM/06_Data/residential_bestest_hydronic_heat_pump/timeseries.csv"
    d = pd.read_csv(path, usecols=["sim_time_s"])

      # 先在这里调用你的计算，打印 day 的最小值和最大值
    labels=make_split_labels(d["sim_time_s"])
    print(labels.value_counts())