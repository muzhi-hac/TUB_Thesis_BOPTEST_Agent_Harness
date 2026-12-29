"""Prompts for the two WP2 conditions. Both share the same skeleton, instructions
and evidence; the knowledge-enriched condition adds exactly one block."""
import json

SYSTEM = (
    "You are an assistant that explains building energy data to a facility operator. "
    "You receive numerical evidence from a load prediction model for one time window. "
    "Use only numbers that appear in the evidence; do not compute new statistics. "
    "Separate what is observed from what might cause it, and state how certain you are."
)

TASK = (
    "Explain this case for a facility operator.\n"
    "Answer in four sections with these headings:\n"
    "1. Observations - what the evidence shows (cite the values you use).\n"
    "2. Possible causes - operational explanations consistent with the evidence.\n"
    "3. Uncertainty - what the evidence cannot tell and how confident you are.\n"
    "4. Recommended checks - what the operator should inspect next.\n"
    "If the evidence does not indicate a problem, say so."
)


def build_messages(bundle, data_dictionary, building_knowledge=None):
    """Return OpenAI-style chat messages. building_knowledge=None -> SHAP-only condition."""
    parts = ["## Data dictionary\n" + json.dumps(data_dictionary, ensure_ascii=False)]
    if building_knowledge is not None:
        parts.append("## Building knowledge\n" + json.dumps(building_knowledge, ensure_ascii=False))
    evidence = {k: v for k, v in bundle.items() if k != "bundle_hash"}
    parts.append("## Evidence\n" + json.dumps(evidence, ensure_ascii=False))
    parts.append("## Task\n" + TASK)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def relevant_dictionary(data_dictionary, bundle):
    """Restrict the dictionary to columns that occur in the bundle (keeps prompts short)."""
    text = json.dumps(bundle)
    cols = {k: v for k, v in data_dictionary["columns"].items() if k in text}
    # Bundles label each hour by its START (evidence.time_label), unlike the raw CSV rows,
    # which are stamped at the end of the step. Describe the convention the LLM actually sees.
    time = {"description": "Time labels in the evidence mark the START of a one-hour interval "
                           "(e.g. '00:00' = 00:00-01:00), on the simulation calendar with the weekday given."}
    return {"time": time, "columns": cols}


def cited_messages(bundle, dictionary, knowledge=None):
    messages = build_messages(bundle, dictionary, knowledge)
    messages[1]["content"] += (
        '\nReturn JSON only: {"explanation":"...","citations":[{"id":"H000.observed",'
        '"time":"...","variable":"<load>.observed","unit":"kW","value":0,"vs_p50":"below"}]}. '
        'Replace all illustrative values. Cite hourly observations in the explanation by ID. '
        'H000 is the first hourly record, H001 the second, etc. Allowed fields: observed, p10, p50, p90, z. '
        'Copy the exact time, load name with dot and field, unit (1 for z), and value. For observed '
        'include vs_p50 (above/below/equal). Use each ID once in citations. '
        'Cite at least one observation and its matched p50. Avoid numerical claims outside citations.')
    return messages
