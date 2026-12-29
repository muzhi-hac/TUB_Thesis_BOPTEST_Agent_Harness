"""Numerical Fidelity (WP2/WP3): are the numbers an explanation cites supported by the evidence?

Deterministic and conservative:
- normalizes Unicode minus signs and thousands separators first,
- extracts numbers that carry a unit (kW, kWh, K, degC/°C, %, h) or a decimal point,
- a number is supported if it matches any numeric value in the evidence bundle
  (or in the context files) within a relative tolerance of 2 % or an absolute
  tolerance of 0.05; K <-> degC conversions are accepted,
- time labels like "Feb 19 06:00" must occur in the bundle.

Directions of change and causal claims are judged by the blind rubric, not here.
"""
import json
import re

NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:[.,]\d+)?)\s*(kWh|kW|°C|degC|K\b|%|h\b|hours?)?", re.IGNORECASE)
TIME = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (\d{2}) (\d{2}:\d{2})")


def _numbers_in(obj, acc):
    if isinstance(obj, dict):
        for v in obj.values():
            _numbers_in(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _numbers_in(v, acc)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        acc.append(float(obj))
    elif isinstance(obj, str):
        acc.extend(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", obj))
    return acc


def _supported(x, pool):
    cands = [x, x + 273.15, x - 273.15]
    return any(abs(c - p) <= max(0.05, 0.02 * abs(p)) for c in cands for p in pool)


def normalize(text):
    """Unicode minus/dashes -> '-', drop thousands separators (2,253.4 -> 2253.4)."""
    text = text.replace("\u2212", "-").replace("\u2013", "-")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def check(text, *sources):
    text = normalize(text)
    pool = []
    for s in sources:
        _numbers_in(s, pool)
    bundle_text = json.dumps(sources[0])
    claims = []
    for m in NUMBER.finditer(text):
        value, unit = m.group(1).replace(",", "."), m.group(2)
        if unit is None and "." not in value:
            continue                       # bare integers (list numbering, "4 sections") are skipped
        claims.append({"text": m.group(0).strip(), "supported": _supported(float(value), pool)})
    times = [{"text": " ".join(t), "supported": f"{t[0]} {t[1]} {t[2]}" in bundle_text}
             for t in TIME.findall(text)]
    all_claims = claims + times
    n = len(all_claims)
    ok = sum(c["supported"] for c in all_claims)
    return {"n_claims": n, "n_supported": ok, "fidelity": ok / n if n else None,
            "unsupported": [c["text"] for c in all_claims if not c["supported"]]}


def evidence_index(bundle):
    """Stable IDs bind each numerical observation to one variable, clock and unit."""
    index = {}
    for n, hour in enumerate(bundle["hourly"]):
        for field in ("observed","p10","p50","p90","z"):
            cid = f"H{n:03d}.{field}"
            index[cid] = dict(variable=bundle['load']+'.'+field, time=hour['time'],
                              unit='1' if field=='z' else bundle['unit'], value=hour[field])
    return index


def check_citations(bundle, claims):
    """Explicit citations only; do not interpret uncited narrative as correct."""
    import math
    index = evidence_index(bundle)
    results, seen = [], set()
    for c in claims:
        cid = c.get('id') if isinstance(c, dict) else None
        ref = index.get(cid) if isinstance(cid,str) else None
        if not ref:
            results.append(['unknown_id'])
            continue
        errors = [k for k in ('time','variable','unit') if c.get(k)!=ref[k]]
        value = c.get('value')
        if type(value) not in (int,float) or not math.isfinite(value) or not math.isclose(
                value, ref['value'], abs_tol=0.0005, rel_tol=0):
            errors.append('value')
        row = bundle['hourly'][int(cid[1:4])]
        if cid.endswith('.observed'):
            delta = row['observed']-row['p50']
            expected = 'above' if delta>0 else 'below' if delta<0 else 'equal'
            if c.get('vs_p50')!=expected:
                errors.append('direction')
        if cid in seen:
            errors.append('duplicate')
        seen.add(cid)
        results.append(errors)
    count = sum(not r for r in results)
    return dict(n=len(results), correct=count, precision=count/len(results) if results else None, errors=results)


def cited_answer(bundle, response):
    """Keep textual reference coverage distinct from the correctness of supplied rows."""
    if not isinstance(response,dict) or not isinstance(response.get('citations'),list) or not isinstance(response.get('explanation'),str):
        raise ValueError('Expected explanation and citations')
    rows=response['citations']
    report=check_citations(bundle,rows)
    mentioned=set(re.findall(r'\bH\d{3}\.(?:observed|p10|p50|p90|z)\b',response['explanation']))
    valid={r['id'] for r,errors in zip(rows,report['errors']) if not errors}
    supported=mentioned & valid
    report['matched_observed_median']=any(i.endswith('.observed') and i.split('.')[0]+'.p50' in supported for i in supported)
    report['reference_coverage']=len(supported)/len(mentioned) if mentioned else None
    report['unreferenced_rows']=len(valid-mentioned)
    return report
