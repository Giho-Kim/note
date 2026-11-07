"""Download ICLR_PROBE TD-JEPA Walker 10M best checkpoints (tilt on/off) with provenance.

Runs may still be training; the snapshot records each run's state and logged step.
Usage: python tools/download_probe_jepa_best.py --seeds 42 43
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_iclr_walker_best as d
from fetch_iclr_best import graphql, ENTITY

PROJECT = 'ICLR_PROBE'
ROOT = Path('downloads/ICLR_PROBE_JEPA')
d.PROJECT = PROJECT
LIST = '''query($e:String!,$p:String!){project(name:$p,entityName:$e){runs(first:100){edges{node{
  id:name name:displayName state config summaryMetrics}}}}}'''

def main():
    p = argparse.ArgumentParser(); p.add_argument('--seeds', nargs='+', type=int, required=True)
    seeds = set(p.parse_args().seeds)
    runs = []
    for e in graphql(LIST, dict(e=ENTITY, p=PROJECT))['project']['runs']['edges']:
        r = e['node']; raw = json.loads(r.pop('config'))
        r['config'] = {k: v.get('value') if isinstance(v, dict) and 'value' in v else v for k, v in raw.items()}
        r['summary'] = json.loads(r.pop('summaryMetrics') or '{}')
        c = r['config']
        if c.get('algorithm') == 'td_jepa' and c.get('domain_name') == 'walker' \
                and c.get('dataset_transitions') == 10_000_000 and c.get('seed') in seeds:
            runs.append(r)
    records = []
    # d.ROOT is module-global, so download serially to keep folders correct.
    for r in sorted(runs, key=lambda r: (r['config']['tilt'], r['config']['seed'])):
        d.ROOT = ROOT / ('tilt_on' if r['config']['tilt'] else 'tilt_off')
        rec = d.fetch(r)
        rec.update(state=r['state'], summary_step=r['summary'].get('step'),
                   summary_eval={k: v for k, v in r['summary'].items() if k.startswith('eval/')})
        records.append(rec)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'walker_10000000_manifest.json').write_text(json.dumps(records, indent=2))
    print('Complete:', len(records))

if __name__ == '__main__':
    main()
