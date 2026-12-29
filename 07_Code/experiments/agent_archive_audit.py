"""Offline WP3 process audit. Uses the original verdict export, not a fresh judge."""
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
from offline_audit import WP3, detector
import harness

OUT=WP3.parents[2]/'09_Thesis'/'audit'
DECISIONS={'NO_ANOMALY':'dismiss','NORMAL_EXPLAINED':'dismiss','EQUIPMENT_SUSPECTED':'retain'}


def trace_stats(doc):
    calls=[e for e in doc['log'] if e.get('type')=='tool']
    used={e['name'] for e in calls if e.get('ok')}
    params=[(e['name'],json.dumps(e.get('args'),sort_keys=True)) for e in calls]
    # A list of sensors without measurements does not count as examining sensor data.
    measured=any(e.get('ok') and e['name']=='get_hvac_signals' and
                 bool(e['output'].get('signals')) for e in calls)
    obs=re.search(r'^\W*Observations[^\n]*\n(.*?)^\W*Alternative explanations',doc['final'],re.I|re.M|re.S)
    bullets=re.findall(r'^\s*[-*•]\s+(.+)$',obs[1],re.M) if obs else []
    cited=[set(re.findall(r'\[([a-z_]+)\]',b)) for b in bullets]
    return dict(missing_detector='detect_anomalies' not in used,missing_predict='predict_load' not in used,
                missing_hvac=not measured,missing_shap='get_shap_evidence' not in used,
                repeated_calls=len(params)-len(set(params)),tool_errors=sum(not e.get('ok') for e in calls),
                observation_bullets=len(bullets),linked_bullets=sum(bool(c) and c<=used for c in cited),
                format_pass=harness.check_h2(doc['final'],doc['log']) is None)


def collect():
    d=pd.read_csv(WP3/'runs_all.csv')
    if len(d)!=100 or d.duplicated(['case_id','config']).any() or d.case_id.nunique()!=25:
        raise ValueError('Expected 25 development cases x four conditions')
    records=[]
    flags={}
    for r in d.itertuples():
        doc=json.loads((WP3/r.config/(r.case_id+'.json')).read_text())
        if (doc['stop'],doc['n_tool_calls'],doc['n_llm_calls'])!=(r.stop,r.n_tool_calls,r.n_llm_calls):
            raise ValueError('Run metadata mismatch')
        if any(doc['usage'][k]!=getattr(r,k) for k in ('input_tokens','output_tokens')):
            raise ValueError('Token counts differ from raw log')
        flag=detector(r,doc['log'])
        if flag is not None and flags.setdefault(r.case_id,flag)!=flag:
            raise ValueError('Inconsistent detector across identical tasks')
        action=DECISIONS.get(r.verdict,'review') if r.stop=='answered' else 'review'
        records.append(dict(config=r.config,case=r.case_id,positive=r.stratum=='synthetic_fault',
                            answered=r.stop=='answered',action=action,tool_calls=r.n_tool_calls,
                            tokens=r.input_tokens+r.output_tokens,wall_s=r.wall_s,
                            **trace_stats(doc)))
    x=pd.DataFrame(records)
    x['alarm']=x.case.map(flags)
    if x.alarm.isna().any():
        raise ValueError('No matching detector result')
    x['correct']=(x.action!='review') & (x.action.eq('retain')==x.positive)
    x['unsupported_escalation_proxy']=x.action.eq('retain') & x.missing_hvac
    x['wrong_escalation']=x.action.eq('retain') & ~x.positive
    x['missed_fault']=x.action.eq('dismiss') & x.positive
    return x


def summarize(x):
    results=[]
    for name,g in x.groupby('config'):
        alerted=g[g.alarm]
        tp=alerted[alerted.positive]
        fp=alerted[~alerted.positive]
        answered=g[g.answered]
        structured=name in ('All','H2')
        bullets=answered.observation_bullets.sum()
        results.append(dict(config=name,attempts=len(g),answered=len(answered),
            judge_or_agent_failure=int(g.action.eq('review').sum()),correct_decisions=int(g.correct.sum()),
            missing_detector=int(answered.missing_detector.sum()),missing_predict=int(answered.missing_predict.sum()),
            missing_shap=int(answered.missing_shap.sum()),missing_hvac=int(answered.missing_hvac.sum()),
            repeated_request_tasks=int((answered.repeated_calls>0).sum()),tool_errors=int(g.tool_errors.sum()),
            escalated_without_hvac=int(g.unsupported_escalation_proxy.sum()),
            wrong_escalation=int(g.wrong_escalation.sum()),missed_synthetic=int(g.missed_fault.sum()),
            format_pass=int(g.format_pass.sum()) if structured else np.nan,
            observation_bullets=bullets if structured else np.nan,
            linked_bullets=answered.linked_bullets.sum() if structured else np.nan,
            escalated_true=int(tp.action.ne('dismiss').sum()),true_alerts=len(tp),
            escalated_false=int(fp.action.ne('dismiss').sum()),false_alerts=len(fp),
            total_faults=int(g.positive.sum()),tokens_mean=g.tokens.mean(),tokens_total=g.tokens.sum(),
            tools_mean=g.tool_calls.mean(),latency_mean_s=g.wall_s.mean(),latency_p50_s=g.wall_s.median()))
    return pd.DataFrame(results)


def paired_delta(x):
    """Case-paired changes. No resampling across the four configurations."""
    data=[]
    for cfg in ['H1','H2','All']:
        ref=x[x.config=='vanilla'].set_index('case')
        model=x[x.config==cfg].set_index('case').loc[ref.index]
        for subset,mask in [('all',np.ones(len(ref),bool)),('alarm',ref.alarm)]:
            a,b=ref[mask],model[mask]
            data.append(dict(config=cfg,subset=subset,n=len(a),gains=int((b.correct&~a.correct).sum()),
                losses=int((a.correct&~b.correct).sum()),both_correct=int((a.correct&b.correct).sum()),
                neither_correct=int((~a.correct&~b.correct).sum()),
                tokens_diff=(b.tokens-a.tokens).mean(),seconds_diff=(b.wall_s-a.wall_s).mean(),
                calls_diff=(b.tool_calls-a.tool_calls).mean()))
    return pd.DataFrame(data)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    x=collect()
    for name,t in [('agent_process',summarize(x)),('agent_paired',paired_delta(x))]:
        t.to_csv(OUT/(name+'.csv'),index=False)
        print(t.round(3).to_string(index=False))
