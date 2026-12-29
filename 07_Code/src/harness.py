"""WP3 harness mechanisms (designed on validation cases, frozen before any test case is used).

Failure mode 1 (validation, 11.12.2026): the vanilla agent defers to the detector — every detector-flagged
day of the fault-free data was reported as unusual and most answers sent the operator to inspect equipment.
Failure mode 2: evidence misread or missing (comfort bound vs. setpoint, hour windows, units, weekday).

H1  "track record"  : new tool get_model_track_record + rule: before naming an equipment or control
                      problem, check how the model usually deviates under similar conditions.
                      Check: an answer that suspects equipment without having called the tool is sent back.
H2  "structured answer": fixed sections incl. a verdict from a closed set, observations tagged with their
                      source tool, and alternative explanations incl. model error.
                      Check: missing sections, an invalid verdict or untagged observations are sent back.
All = H1 + H2.
"""
import re

from agent_tools import TOOL_SPECS, TRACK_RECORD_SPEC

VERDICTS = ["no anomaly", "deviation explained by normal operation or model error",
            "possible equipment or control problem"]

H1_RULE = ("Before you attribute a deviation to an equipment or control problem, call get_model_track_record "
           "for the hours of the deviation and state whether a deviation of this size is typical for the model "
           "under similar conditions.")

H2_FORMAT = ("Answer with exactly these sections, in this order:\n"
             "Verdict: one of \"" + "\" | \"".join(VERDICTS) + "\"\n"
             "Observations: bullet points; end each with the tool it comes from in brackets, e.g. [detect_anomalies]\n"
             "Alternative explanations: what else could explain the observations, including the prediction model being wrong\n"
             "Uncertainty: what the evidence cannot show\n"
             "Recommended checks: bullet points")

EQUIPMENT_WORDS = re.compile(r"\b(stuck|leak\w*|fail\w*|malfunction\w*|faulty|broken|defect\w*|"
                             r"equipment or control problem)\b", re.I)


def _called(log, name):
    return any(e["type"] == "tool" and e["name"] == name and e.get("ok",True) for e in log)


def check_h1(final, log):
    if EQUIPMENT_WORDS.search(final) and not _called(log, "get_model_track_record"):
        return ("Your answer suggests an equipment or control problem, but you have not checked the model's "
                "track record. " + H1_RULE + " Then revise your answer.")
    return None


def parse_verdict(final):
    m = re.search(r"^\W*verdict\W*:?\s*(.+)$", final, re.I | re.M)
    if not m:
        return None
    text = m.group(1).strip().strip("*\"' .").lower()
    return next((v for v in VERDICTS + ["insufficient evidence"] if v == text), None)


def check_h2(final, log):
    problems = []
    for sec in ("Verdict", "Observations", "Alternative explanations", "Uncertainty", "Recommended checks"):
        if not re.search(rf"^\W*{sec}\W*:?", final, re.I | re.M):
            problems.append(f"the section '{sec}' is missing")
    if parse_verdict(final) is None:
        problems.append("the verdict must be exactly one of: " + "; ".join(VERDICTS))
    obs = re.search(r"^\W*Observations[^\n]*\n(.*?)^\W*Alternative explanations", final, re.I | re.M | re.S)
    if obs:
        bullets = [b for b in re.findall(r"^\s*[-*•]\s+(.+)$", obs.group(1), re.M)]
        untagged = [b for b in bullets if not re.search(r"\[[a-z_]+\]\W*$", b.strip())]
        if not bullets:
            problems.append("list the observations as bullet points")
        elif untagged:
            problems.append(f"{len(untagged)} observation(s) do not end with their source tool in brackets")
    if problems:
        return "Please revise the format of your answer: " + "; ".join(problems) + ".\n" + H2_FORMAT
    return None


CONFIGS = {
    "vanilla": {"tools": TOOL_SPECS, "system_extra": "", "checks": []},
    "H1": {"tools": TOOL_SPECS + [TRACK_RECORD_SPEC], "system_extra": H1_RULE, "checks": [check_h1]},
    "H2": {"tools": TOOL_SPECS, "system_extra": H2_FORMAT, "checks": [check_h2]},
    "All": {"tools": TOOL_SPECS + [TRACK_RECORD_SPEC], "system_extra": H1_RULE + "\n" + H2_FORMAT,
            "checks": [check_h1, check_h2]},
}

TRIAGE = (
    "Review the alarm and read the observed and predicted loads first. Compare schedule, weather "
    "and plausible model error against relevant HVAC measurements before a diagnosis. "
    "Do not infer component failure from an excursion alone. If the available evidence is insufficient "
    "say so explicitly, and name the missing measurement. Use the verdict 'insufficient evidence' "
    "where appropriate. Cite only tools that returned successfully.\n"
)


def check_triage(final, log):
    successful = {r.get("name") for r in log if r.get("type")=="tool" and r.get("ok") is True}
    for required in ("detect_anomalies","predict_load"):
        if required not in successful:
            return "First establish the observed deviation using "+required+"."
    if parse_verdict(final) == VERDICTS[2]:
        traces=[r for r in log if r.get('name')=='get_hvac_signals' and r.get('ok')
                and r.get('output',{}).get('signals')]
        if not traces:
            return "Read actual HVAC measurements or state insufficient evidence."
    cited=set(re.findall(r"\[([a-z_]+)\]",final))
    if cited-successful:
        return "Remove unverified tool citations or retrieve evidence successfully."
    return check_h2(final,log)


for name, history in (('Triage',False),('H1+Triage',True)):
    CONFIGS[name] = {
        "tools": TOOL_SPECS + ([TRACK_RECORD_SPEC] if history else []),
        "system_extra": TRIAGE + (H1_RULE+'\n' if history else '') +
            H2_FORMAT.replace('"possible equipment or control problem"',
                              '"possible equipment or control problem" | "insufficient evidence"'),
        "checks": ([check_h1] if history else []) + [check_triage]}
