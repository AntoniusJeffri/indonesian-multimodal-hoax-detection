"""Measure the politics check on the full dataset (not public).

python scripts/check_topic.py <dataset_dir>
Accepted share for posts the dataset keeps as political, and for posts it drops as off-topic.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from topic import political_terms  # noqa: E402

csv.field_size_limit(10 ** 8)
rows = list(csv.DictReader(open(Path(sys.argv[1]) / 'dataset.csv', encoding='utf-8-sig')))
groups = {'development, political': lambda r: r['topic_status'] == 'keep', 'development, off-topic': lambda r: r['topic_status'] == 'drop',
          'deploy, audited': lambda r: r['peran'] == 'deploy' and r['metric_eligible'] == 'True'}
for name, member in groups.items():
    part = [r for r in rows if member(r)]
    for label, use_body in [('with body', True), ('without body', False)]:
        out = [r for r in part if not political_terms(r['title'], r['body'] if use_body else '', r['ocr_clean'])[0]]
        print(f'{name:24} {label:13} accepted {len(part) - len(out):4}/{len(part)} = {1 - len(out) / len(part):.3f}')
    if '-v' in sys.argv:
        shown = out if 'off' not in name else [r for r in part if r not in out]
        print(*('   ' + r['label'] + ' | ' + r['title'][:120] for r in shown[::max(1, len(shown) // 25)]), sep='\n')
