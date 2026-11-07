"""Write task-level and method/domain summaries from diagnose_checkpoints outputs."""
import csv
import json
from pathlib import Path
import numpy as np

import sys
root = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/coverage_gap_streaming')
rows = []
for file in sorted(root.glob('**/metrics.json')):
    report = json.loads(file.read_text())
    metrics = report['metrics']
    for key, value in metrics.items():
        if key.endswith('/episode_reward_iqm'):
            task = key.split('/')[1]
            prefix = f'eval/{task}/'
            rows.append(dict(method=file.relative_to(root).parts[0], domain=file.relative_to(root).parts[1],
                             checkpoint=report['checkpoint'], task=task, return_iqm=value,
                             logdet=metrics.get(prefix+'coverage/logdet'),
                             reward_mse=metrics.get(prefix+'approximation/reward_mse'),
                             reward_nmse=metrics.get(prefix+'approximation/reward_nmse')))
if rows:
    with (root/'tasks.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    lines = ['# Exploratory checkpoint diagnostics', '', 'Two rollouts per task; reward gap is held-out reward regression error. No causal conclusion from these aggregates.', '', '| Method | Domain | Checkpoints | Mean task return | Mean logdet | Mean reward MSE |', '|---|---|---:|---:|---:|---:|']
    for method, domain in sorted({(r['method'],r['domain']) for r in rows}):
        group = [r for r in rows if (r['method'],r['domain'])==(method,domain)]
        values = [np.mean([r[key] for r in group]) for key in ['return_iqm','logdet','reward_mse']]
        lines.append(f'| {method} | {domain} | {len({r["checkpoint"] for r in group})} | '+ ' | '.join(f'{v:.4g}' for v in values)+' |')
    (root/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
