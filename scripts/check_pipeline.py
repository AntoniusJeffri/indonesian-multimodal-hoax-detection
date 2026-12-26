"""Compare app/pipeline.py with the features stored during the experiment.

Usage:  python scripts/check_pipeline.py <dataset_dir> <full_deploy_data_dir> [n]
Runs n audited deploy pairs through the live pipeline and reports how closely it reproduces them.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from evaluation import FINAL, fetch_assets, hoax_probability, load_all  # noqa: E402
from pipeline import Pipeline, open_rgb  # noqa: E402


def cos(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main(dataset, deploy, n=24):
    error = fetch_assets()
    assert error is None, error
    csv.field_size_limit(10**8)
    with open(Path(dataset) / 'dataset.csv', encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if r['peran'] == 'deploy' and r['metric_eligible'] == 'True']
    picked = [rows[i] for i in np.linspace(0, len(rows) - 1, int(n)).astype(int)]
    ref = np.load(Path(deploy) / 'deploy_fitur.npz')
    where = {k: i for i, k in enumerate(ref['ids'].tolist())}
    rec, bank, clip, vocab, nets = load_all()
    stored = hoax_probability(FINAL, rec, bank, clip, vocab, nets[FINAL])
    pipe, same, out = Pipeline(keep_loaded=True), 0, []
    for r in picked:
        image, i = open_rgb(Path(dataset) / r['gambar']), where[r['id']]
        if r['crop_applied'] == 'True':
            image = image.crop(tuple(json.loads(r['crop_box'])))
        x = pipe.run(image, r['title'], r['body'])
        p = float(hoax_probability(FINAL, None, x['bank'], x['clip'], vocab, nets[FINAL], rows=[0])[0])
        same += (p >= .5) == (stored[i] >= .5)
        out.append([cos(x['bank']['resnet18_cropped'], ref['resnet18_cropped'][i]), cos(x['bank']['clean_ocr'], ref['clean_ocr'][i]),
                    abs(x['cosine'] - float(r['clip_cosine'])), abs(p - stored[i]), x['ocr'] == r['ocr_clean']])
        print(r['id'], r['label'], f'p={p:.3f} stored={stored[i]:.3f}', *(f'{v:.4f}' for v in out[-1][:3]), 'OCR same' if out[-1][4] else 'OCR differs', flush=True)
    a = np.array(out, dtype=float)
    print(f'\n{same}/{len(picked)} same prediction | min cos ResNet {a[:, 0].min():.4f}, IndoBERT {a[:, 1].min():.4f} | '
          f'max diff CLIP {a[:, 2].max():.4f}, probability {a[:, 3].max():.4f} | identical OCR {int(a[:, 4].sum())}/{len(picked)}')


if __name__ == '__main__':
    main(*sys.argv[1:])
