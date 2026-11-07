"""Read-only W&B checkpoint downloader; credentials come from the environment."""
import base64
import json
import os
import urllib.request
from pathlib import Path

ENTITY='chicioue512-seoul-national-university'
PROJECT='ICLR'

def graphql(query, variables=None):
    auth=base64.b64encode(('api:'+os.environ['WANDB_API_KEY']).encode()).decode()
    request=urllib.request.Request('https://api.wandb.ai/graphql', data=json.dumps({'query':query,'variables':variables or {}}).encode(),headers={'Content-Type':'application/json','Authorization':'Basic '+auth})
    with urllib.request.urlopen(request,timeout=60) as response:
        result=json.load(response)
    if result.get('errors'):
        raise RuntimeError(result['errors'])
    return result['data']

if __name__=='__main__':
    rows=[]; cursor=None
    while True:
        data=graphql('''query($entity:String!, $project:String!, $cursor:String) {
          project(name:$project, entityName:$entity) {
            runs(first:100, after:$cursor) {
              edges { cursor node { name displayName state config } }
              pageInfo { hasNextPage endCursor }
            }
          }
        }''',dict(entity=ENTITY,project=PROJECT,cursor=cursor))['project']['runs']
        for edge in data['edges']:
            run=edge['node']; raw=json.loads(run.pop('config'))
            run['config']={k:v.get('value') if isinstance(v,dict) and 'value' in v else v for k,v in raw.items()}
            rows.append(run)
        print('Fetched',len(rows),flush=True)
        if not data['pageInfo']['hasNextPage']:break
        cursor=data['pageInfo']['endCursor']
    Path('/tmp/iclr_runs.json').write_text(json.dumps(rows,indent=2))
    from collections import Counter
    print(Counter((r['config'].get('algorithm'),r['config'].get('domain_name'),r['config'].get('dataset_transitions'),r['config'].get('tilt')) for r in rows))
