# Context split: data dictionary vs. building knowledge

Implemented in `07_Code/src/context_builder.py`, tested in `07_Code/tests/test_context_builder.py`. Generated files: `07_Code/contexts/building_1/` (office) and `building_2/` (residential), each with `data_dictionary.json` and `building_knowledge.json`.

In WP2 both LLM conditions receive the same evidence bundle; they differ only in whether the building knowledge is added. The split of `knowledge.json` decides what "the same evidence" and "building knowledge" mean.

| `knowledge.json` section | Data dictionary (all conditions) | Building knowledge (enriched only) | Excluded |
|---|---|---|---|
| `time_series` → loads | name, unit, generic description ("total heating thermal power") | load composition: which components, formula | |
| `time_series` → weather, schedules | name, unit, description | | |
| `point_metadata.measurements` (HVAC sensors) | name, unit, description | | raw `weaSta_*` duplicates |
| `point_metadata.inputs` `*_u` (applied controls) | name, unit, description, range | | `*_activate` (would hint at fault injection) |
| model input features (`T_out_24h`, `hour`, …) | name, unit, description (needed to read SHAP output) | | |
| `building_profile` | | building use, geometry, HVAC topology, baseline control rule | `source_section` tags |
| `case_id`, `run_id` | | | excluded (they name the BOPTEST case and thus the HVAC type) |
| `sources` | | | excluded (documentation URLs = unrestricted knowledge) |
| `run` | | | excluded (would reveal whether a run was overridden) |
| `point_metadata.forecast_points` | | | excluded (not used as evidence) |

Buildings are referred to by neutral aliases (`building_1`, `building_2`).

## Leak check

`check_leaks` rejects a context that contains fault or anomaly wording (`fault`, `anomal`, `inject`, `overrid`, `overwrit`, `_activate`, `label`), URLs, or the case/run identifiers. It runs every time the contexts are built and is covered by tests.

## Limitations / open points

- Point names and descriptions in the data dictionary unavoidably reveal which components exist (e.g. "Heat pump COP"). The dictionary therefore tells the LLM *what is measured*, while the knowledge file tells it *how the system is connected and controlled*.
- `knowledge.json` does not contain some control facts found in the audit, e.g. that the residential controller tracks 20.5 / 21.2 °C (`oveTSet_u`) while `LowerSetp` (15 / 21 °C) is only the comfort bound. Should such derived facts be added to the building knowledge (source: official test-case documentation), or should the knowledge stay strictly limited to `knowledge.json`?
