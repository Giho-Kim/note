"""Plot direction-noise response of seed-42 Walker FB best checkpoints."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('results/walker10m_reward_direction_noise');df=pd.read_csv(p/'summary.csv')
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True,layout='constrained')
for ax,task in zip(axes.ravel(),['stand','walk','run','flip']):
 d=df[df.task==task].sort_values('sigma')
 for mode,color in [('off','#377eb8'),('on','#e66101')]:
  ax.errorbar(d.sigma,d['return_'+mode],yerr=d['return_'+mode+'_se_over_noise_reset'],marker='o',capsize=3,label='Tilt '+mode,color=color)
 ax.set_title(task);ax.set_ylim(0,1000);ax.grid(alpha=.2);ax.set_xlabel('Noise scale σ');ax.set_ylabel('Episode return')
axes[0,0].legend();fig.suptitle('Walker 10M, checkpoint seed 42; error bars: SE over 5 noise/reset pairs')
fig.savefig(p/'noise_response.png',dpi=180);fig.savefig(p/'noise_response.pdf');plt.close(fig)
