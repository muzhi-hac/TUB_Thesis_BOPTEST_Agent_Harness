from analyze import rows,out,json,Counter,csv,st
for r in rows:
    g=r["group"];i=r["i"];a=r["input_tokens"]
    r["tool_default_equivalent"]=None
    if g=="wp3":
        eq=r["correct"]
        if not eq and len(r["calls"])==1 and r["calls"][0][0]==r["expected"]:
            try:
                obj=json.loads(r["calls"][0][1])
                day=f"Apr {i+1:02}"
                if i%4==0:eq=obj==dict(date=day,days_before=7)
                if i%4==3:eq=obj==dict(load="heating_kw",start=day+" 00:00",end=day+" 23:00",top_k=5)
            except Exception:pass
        r["tool_default_equivalent"]=bool(eq)
    r["large_input_screen"]=bool(a and ((g in ("short","repeat") and a>1000) or (g=="length" and a>int(r["source"])+1000) or (g=="wp3" and a>1500)))
for g in ["short","repeat","length","wp2","wp3"]:
    t=[r for r in rows if r["group"]==g]
    print(g,"large",sum(r["large_input_screen"] for r in t),"cache",dict(Counter(r["cached_tokens"] for r in t)),"sum_in",sum(r["input_tokens"] or 0 for r in t),"sum_out",sum(r["output_tokens"] or 0 for r in t))
print("wp3 strict / equivalent",sum(r["correct"] is True for r in rows if r["group"]=="wp3"),sum(r["tool_default_equivalent"] is True for r in rows))
print("types",Counter(tuple(r["types"]) for r in rows))
print("wp2",[(r["i"],r["input_tokens"],r["cached_tokens"]) for r in rows if r["group"]=="wp2"])
if len(rows)==100:
    cols=[k for k in rows[0] if k not in ('answer','calls','types')]
    with (out/'screen.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        w.writeheader();w.writerows(rows)
