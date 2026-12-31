"""Read only selected JSON blobs from the original study. No historical code runs."""
import argparse
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REV = '839070e16e62934343f6a1570f4b1325b7480b15'
SELECTED = {'exp1_base_train': 996, 'exp5_sqa_large_train': 1996,
            'shared_val': 100, 'shared_test': 100}


def git(*args):
    return subprocess.check_output(['git', '--no-replace-objects', *args], cwd=HERE)


def audit_paths():
    for name in [*SELECTED, 'exp2_mix_replace_train', 'exp3_domain_expand_train', 'exp4_sqa_expand_train']:
        yield 'data/' + name + '.json'
    yield 'nhanes_model/comparison.json'
    for n in range(1, 7):
        folder = f'nhanes_model/exp{n}/'
        yield folder + 'test_predictions.json'
        yield folder + 'metrics_both.json'
        if n != 6:
            yield folder + 'training_history.json'
        for v in ['raw', 'truncated']:
            for s in ['metrics', 'detailed_results']:
                yield folder + v + '/' + s + '.json'
    yield 'cypher_results/combined_metrics.json'
    for n in [1, 5, 6]:
        yield f'cypher_results/exp{n}_test_predictions_cypher_eval.json'


def fetch(path):
    return git('cat-file', 'blob', REV + ':' + path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('cache-audit', 'training'))
    args = parser.parse_args()
    if args.mode == 'cache-audit':
        paths = list(audit_paths())
        for path in paths:
            json.loads(fetch(path))
        print('Verified',len(paths),'historical JSON blobs in local Git storage.')
        return
    target = HERE / 'data'
    if target.is_symlink():
        raise SystemExit('Refusing to follow a data directory link.')
    pending = {}
    for name, n in SELECTED.items():
        path = target / (name + '.json')
        data = fetch('data/' + path.name)
        if len(json.loads(data)) != n:
            raise SystemExit('Unexpected input count in ' + path.name)
        if path.is_symlink() or (path.exists() and path.read_bytes() != data):
            raise SystemExit('Existing file differs. Nothing overwritten.')
        if not path.exists():
            pending[path] = data
    target.mkdir(exist_ok=True)
    for path, data in pending.items():
        with path.open('xb') as f:
            f.write(data)
    print('Verified 4 local study files. Wrote',len(pending),'new files. Nothing staged.')


if __name__ == '__main__':
    main()
