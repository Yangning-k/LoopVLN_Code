"""Prepare evaluation episodes from locally obtained benchmark data.

r2r  all official R2R-CE v1-3 val_unseen episodes (1,839)
rxr  all English (en-US, en-IN) RxR-CE val_unseen guide episodes (3,669); select the 100-episode
     or English-1,000 subset at run time with --episodes-file

OpenNav-100 is downloaded as a ready-made file; see docs/data.md.
"""
import argparse
import gzip
import json
from pathlib import Path

RXR_LANGUAGES = ('en-US', 'en-IN')


def read_json(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False) + '\n').encode()
    path.write_bytes(gzip.compress(payload, mtime=0))


def prepare(name, source, output):
    source, output = Path(source), Path(output)
    stem = 'val_unseen_guide' if name == 'rxr' else 'val_unseen'
    data = read_json(source / (stem + '.json.gz'))
    gt = read_json(source / (stem + '_gt.json.gz'))
    if name == 'rxr':
        selected = [e for e in data['episodes'] if e['instruction'].get('language') in RXR_LANGUAGES]
    else:
        selected = data['episodes']
    data['episodes'] = selected
    target = output / name / 'val_unseen'
    write_json(target / (stem + '.json.gz'), data)
    # Keep upstream GT keys: RxR keys may be instruction IDs rather than episode IDs.
    write_json(target / (stem + '_gt.json.gz'), gt)
    print('%s: prepared %d episodes in %s' % (name, len(selected), target))
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name', choices=('r2r', 'rxr'))
    parser.add_argument('--source', required=True, help='Official extracted val_unseen directory')
    parser.add_argument('--output', default='data/datasets')
    args = parser.parse_args()
    prepare(args.name, args.source, args.output)
