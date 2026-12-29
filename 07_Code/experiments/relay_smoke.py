"""Bounded connectivity check, using only invented measurements. No project data loaded."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import agent
import fidelity
import harness
import llm_client
import prompts


def synthetic():
    rows=[dict(time=f'Jan 08 {h:02}:00',observed=0,p10=3,p50=4,p90=5,z=-2) for h in range(4)]
    return dict(load='heating_kw',unit='kW',hourly=rows,
                shap_top_features_for_p50=[dict(feature='outdoor temperature',mean_contribution_kw=1.5)])


KNOWLEDGE={'system':'Single-zone electric heater with a timer. No independent power meter.'}


class InventedTools:
    def predict_load(self,**kw):
        return synthetic()

    def detect_anomalies(self,**kw):
        return {'events':[dict(start='Jan 08 00:00',end='Jan 08 03:00',duration_h=4)]}

    def get_model_track_record(self,**kw):
        return dict(reference_hours=110,median_hourly_abs_z_percentile=96.)

    def get_hvac_signals(self,signals=None,**kw):
        if not signals:
            return dict(available_signals=['room_temp_c','target_c'])
        return {'signals':[dict(name='room_temp_c',start=20,end=18),dict(name='target_c',value=21)]}

    def get_daily_overview(self,**kw):
        return {'message':'Only the first four hours are available.'}

    def get_shap_evidence(self,**kw):
        return synthetic()['shap_top_features_for_p50']

    def get_building_context(self,**kw):
        return KNOWLEDGE


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not args.live:
        print('Dry run: no requests. Two WP2 conditions plus vanilla and H1+Triage, artificial data only.')
        return
    key=os.getenv("LLM_API_KEY")
    if not key:
        raise ValueError('Missing relay credential')
    os.environ.update(LLM_BASE_URL=os.environ['LLM_BASE_URL'],LLM_MODEL='gpt-6.1-sol',
                      LLM_API_KEY=key,LLM_WIRE_API='responses',LLM_STREAM='1')
    args.out.mkdir(parents=True,exist_ok=False)
    bundle=synthetic()
    for name,k in [('A',None),('B',KNOWLEDGE)]:
        reply=llm_client.chat(prompts.cited_messages(bundle,{'heating_kw':'heating power in kW'},k),
                              max_tokens=700,timeout=90)
        try:
            grade=fidelity.cited_answer(bundle,json.loads(reply['text']))
        except (ValueError,TypeError):
            grade={'invalid_json_or_schema':True}
        (args.out/(name+'.json')).write_text(json.dumps(dict(grade=grade,usage=reply['usage'])))
        print(name,grade)
    for config in ('vanilla','H1+Triage'):
        result=agent.run('Check heating_kw on Jan 08 00:00 to Jan 08 03:00. What should the operator inspect?',
                         InventedTools(), config=harness.CONFIGS[config],max_output_tokens=700,
                         limits={'max_llm_calls':4,'max_tool_calls':7,'max_wall_s':160},max_revisions=1)
        fields={k:result[k] for k in ('stop','usage','n_llm_calls','n_tool_calls','revisions')}
        fields['verdict']=harness.parse_verdict(result['final'])
        (args.out/(config+'.json')).write_text(json.dumps(fields))
        print(config,fields)


if __name__=='__main__':
    main()
