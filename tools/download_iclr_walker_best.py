"""Download verified ICLR Walker 100K best checkpoints, retaining run provenance."""
import base64
import hashlib
import json
import os
from pathlib import Path
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from fetch_iclr_best import graphql, ENTITY, PROJECT

ROOT=Path('downloads/ICLR_selected')
QUERY='''query($entity:String!,$project:String!,$run:String!){project(name:$project,entityName:$entity){run(name:$run){files(first:1000){edges{node{name sizeBytes md5 url directUrl}}}}}}'''

def fetch(run):
    c=run['config']
    folder=ROOT/c['algorithm']/f'walker_{c.get("dataset_transitions", 100000)}'/str(c['seed'])
    folder.mkdir(parents=True,exist_ok=True)
    files=[x['node'] for x in graphql(QUERY,dict(entity=ENTITY,project=PROJECT,run=run['id']))['project']['run']['files']['edges']]
    best=[f for f in files if f['name']=='best.pickle']
    assert len(best)==1, f"Missing/ambiguous best for {run['id']}"
    remote=best[0]
    dest=folder/'best.pickle'
    partial=folder/'best.pickle.partial'
    url=remote.get('directUrl') or remote['url']
    request=urllib.request.Request(url)
    # Signed cloud URLs are fetched without sending W&B credentials.
    if urllib.parse.urlparse(url).hostname=='api.wandb.ai':
        auth=base64.b64encode(('api:'+os.environ['WANDB_API_KEY']).encode()).decode()
        request.add_header('Authorization','Basic '+auth)
    sha=hashlib.sha256();md5=hashlib.md5();size=0
    with urllib.request.urlopen(request,timeout=180) as response,partial.open('wb') as out:
        while chunk:=response.read(4*1024*1024):
            out.write(chunk);sha.update(chunk);md5.update(chunk);size+=len(chunk)
    assert size==int(remote['sizeBytes']),f'Size mismatch {run["id"]}'
    expected=remote.get('md5')
    if expected:
        assert expected in (md5.hexdigest(),base64.b64encode(md5.digest()).decode()),f'MD5 mismatch {run["id"]}'
    partial.replace(dest)
    record={'run_id':run['id'],'run_name':run['name'],'run_url':f'https://wandb.ai/{ENTITY}/{PROJECT}/runs/{run["id"]}',
            'checkpoint':str(dest),'remote_file':'best.pickle','size_bytes':size,'sha256':sha.hexdigest(),'md5':md5.hexdigest(),
            'config':c}
    (folder/'config.json').write_text(json.dumps(c,indent=2))
    (folder/'provenance.json').write_text(json.dumps(record,indent=2))
    print(f"Downloaded {c['algorithm']} seed {c['seed']}: {size:,} bytes (verified)",flush=True)
    return record

def main():
    runs=json.loads(Path('/tmp/iclr_checkpoint_candidates.json').read_text())
    candidates=[r for r in runs if r['config']['domain_name']=='walker']
    selected=[r for r in candidates if any(f['name']=='best.pickle' for f in r['files'])]
    assert len(selected)==6
    with ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(fetch,selected))
    missing=[{'run_id':r['id'],'algorithm':r['config']['algorithm'],'seed':r['config']['seed'],'reason':'No best checkpoint in run files or logged model artifacts'} for r in candidates if r not in selected]
    (ROOT/'walker_100000_manifest.json').write_text(json.dumps({'domain':'walker','dataset_transitions':100000,'downloaded':records,'missing':missing},indent=2))
    print('Complete:',len(records),'checkpoints;',len(missing),'missing JEPA checkpoints',flush=True)

if __name__=='__main__':main()
