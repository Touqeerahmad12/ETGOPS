"""Focused audit of the supplied ETGOPS implementation; no source modifications."""
import json
import re
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import friedmanchisquare, rankdata, studentized_range
from sklearn.datasets import make_classification
import etgops as e

out = {}
X, y = make_classification(n_samples=120, n_features=5, n_informative=3,
                           n_redundant=0, weights=[.8, .2], random_state=7)
res = [e.ETGOPS(e.ETGOPSConfig(epsilon=eps)).fit_resample(X, y)[0]
       for eps in (.01, .5, 100)]
out['epsilon_outputs_bitwise_identical'] = all(np.array_equal(res[0], r) for r in res[1:])
with patch.object(e, 'repair_fragmentation', return_value=None):
    without = e.ETGOPS().fit_resample(X, y)[0]
out['removing_repair_bitwise_identical'] = np.array_equal(res[1], without)
X2 = X.copy()
X2[y == 0] += 1000
out['moving_majority_bitwise_identical_synthetic'] = np.array_equal(
    res[1][len(X):], e.ETGOPS().fit_resample(X2, y)[0][len(X):])
points = np.array([[0.], [10.], [10.1]])
adj = e.repair_fragmentation(points, e.ETGOPSConfig(epsilon=.2))
out['repair_counterexample_components'] = int(connected_components(csr_matrix(adj), directed=False)[0])
out['repair_counterexample_adjacency'] = adj.tolist()
out['small_minority_cases'] = {}
for n in (1, 2, 3, 4, 5, 6):
    xx = np.arange((n + 8)*2, dtype=float).reshape(-1, 2)
    yy = np.array([1]*n + [0]*8)
    try:
        e.ETGOPS().fit_resample(xx, yy)
        result = 'success'
    except Exception as exc:
        result = type(exc).__name__ + ': ' + str(exc)
    out['small_minority_cases'][str(n)] = result

# Reconstruct the four printed blocks of Table 3, respecting their order.
text = Path('tmp/pdfs/ETGOPS.txt').read_text(encoding='utf-8')
blocks = re.findall(r'Table 3: G-Mean comparison.*?(?=Table 3:|497\s+6\. Conclusion)', text, re.S)
tables = []
for block in blocks:
    rows = re.findall(r'^\s*D\d+[^\S\n]+([^\n]+)$', block, re.M)
    tables.append(np.array([[float(v) for v in row.split()] for row in rows]))
if len(tables) == 4:
    for name, matrix in [('RF', np.hstack(tables[:2])), ('SVM', np.hstack(tables[2:]))]:
        ranks = rankdata(-matrix, axis=1)
        stat, p = friedmanchisquare(*matrix.T)
        diff = matrix[:, -1] - matrix[:, :-1].max(axis=1)
        out[name] = dict(friedman_statistic=float(stat), p_value=float(p),
                         etgops_mean_rank=float(ranks[:, -1].mean()),
                         wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                         losses=int((diff < 0).sum()), average_ranks=ranks.mean(axis=0).tolist())
out['nemenyi_cd_k13_N13_alpha05'] = float(studentized_range.ppf(.95, 13, np.inf)/np.sqrt(2)*np.sqrt(13*14/(6*13)))
print(json.dumps(out, indent=2))
