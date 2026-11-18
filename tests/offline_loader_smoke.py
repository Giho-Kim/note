"""Standalone replay-loader regression check; requires numpy and torch."""
import ast, tempfile, pathlib, types
import numpy as np,torch
logger=types.SimpleNamespace(info=lambda *a: None)
def tqdm(x, **kwargs): return x
s=(pathlib.Path(__file__).resolve().parents[1] / 'agents/base.py').read_text();tree=ast.parse(s)
cls=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='OfflineReplayBuffer' and any(isinstance(f,ast.FunctionDef) and f.name=='load_offline_dataset' for f in c.body))
f=next(f for f in cls.body if isinstance(f,ast.FunctionDef) and f.name=='load_offline_dataset');f.returns=None
for a in f.args.args:a.annotation=None
ns=dict(np=np,torch=torch,logger=logger,tqdm=tqdm);exec(compile(ast.fix_missing_locations(ast.Module(body=[f],type_ignores=[])),'loader','exec'),ns)
eps={};allobs=[]
for e,n in enumerate([7,4,9]):
 obs=np.arange(n+1,dtype=np.float32)[:,None]+100*e
 eps[str(e)]={'observation':obs,'action':obs+1000,'reward':obs+2000,'discount':np.ones((n+1,1)), 'physics':obs+3000};allobs.extend(obs[:-1,0])
with tempfile.TemporaryDirectory() as d:
 path=pathlib.Path(d)/'data.npz';np.savez(path,**eps)
 for count,p,condition in [(8,0,None),(8,1,None),(None,.3,None),(8,.3,{0:1100})]:
  b=types.SimpleNamespace(transitions=count,_p_random_goal=p,_future=.99,_p_traj_goal=.5,_discount=.98,storage_device='cpu')
  ns['load_offline_dataset'](b,None,path,relabel=False,action_condition=condition)
  z=b.storage;ids=z['observations'][:,0];assert all(len(v)==len(ids) for v in z.values())
  assert torch.equal(z['next_observations'][:,0],ids+1)
  assert torch.equal(z['actions'][:,0],ids+1001)
  assert torch.equal(z['rewards'][:,0],ids+2001)
  assert np.array_equal(z['physics'][:,0],ids.numpy()+3000)
  expected=np.array(allobs)[np.random.default_rng(42).choice(20,20 if count is None else count,replace=False)]
  if condition:expected=expected[expected+1001>1100]
  assert np.array_equal(ids.numpy(),expected)
  if p==0:assert torch.equal(z['future_observations'],z['future_goals'])
  if p==1:assert len(torch.unique(z['future_observations']))==len(ids)
  print('PASS',count,p,condition,len(ids))
