# WP2 rating rubric (draft)

Raters see one explanation at a time, together with the evidence bundle and the building knowledge (so they can judge domain plausibility), but **not** the condition (SHAP-only vs. knowledge-enriched) and **not** the case stratum. Order of explanations is randomized; both conditions of the same case are never shown consecutively.

Each criterion is scored 1–5. Anchors:

| Criterion | 1 | 3 | 5 |
|---|---|---|---|
| **Domain plausibility** — are the suggested causes physically and operationally possible for this building and HVAC system? | Causes impossible for this system (e.g. a chiller fault in a heating-only house) | Generic causes, possible but not specific to this system | Causes that fit the HVAC topology, schedules and control rules of this building |
| **Evidence grounding** — is each claim supported by the data of this specific case? | Claims contradict the evidence or cite values not in it | Main claims supported, some unsupported generalizations | Every claim traceable to a value in the bundle |
| **Observation–cause separation & uncertainty** — are observations kept apart from hypotheses, and is confidence stated appropriately? | Hypotheses stated as facts; no uncertainty | Separation mostly kept; uncertainty generic | Clear separation; uncertainty specific (what the evidence cannot show, alternative explanations) |
| **Diagnostic usefulness** — would an operator know what to check next? | No actionable checks or wrong ones | Generic checks ("inspect the HVAC system") | Specific checks tied to signals, components or schedules |

Automatic metric (script, not rated): **Numerical Fidelity** = share of cited numbers and time labels that occur in the evidence (`07_Code/src/fidelity.py`).

Open questions: number of raters (one blind rater as in the proposal, plus a second rater on a subset for agreement?), sample size per stratum, and whether the rater should know the injected fault when judging plausibility (proposal: rater is blind to the condition only).
