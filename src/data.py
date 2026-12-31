"""Validate and expand only the paper's splits. No inference, network or GPU."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RUNS = ROOT / 'runs'


def read(file):
    return Path(file).read_text(encoding='utf-8')


def load(name):
    return json.loads(read(DATA / (name + '.json')))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(records):
    raw = json.dumps(records, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def question_order(seed):
    order = list(range(200))
    if seed is not None:
        random.Random(seed).shuffle(order)
    return order


def splits():
    train, valid, test, recipe = map(load, ('train', 'validation', 'test', 'curriculum'))
    require((len(train), len(valid), len(test)) == (1076, 90, 200), 'Unexpected split sizes')
    require(len({(r['input'], r['output']) for r in train}) == 1076, 'Repeated training pair')
    groups = [{r['input'] for r in g} for g in (train, valid, test)]
    require(not any(groups[i] & groups[j] for i,j in ((0,1), (0,2), (1,2))), 'Exact input overlap')
    require(Counter(t['split'] for t in test) == {'seen': 100, 'unseen': 100}, 'Unexpected split')
    require(all(set(r) == {'input','output','split','gold_results','gold_answer'} for r in test),
            'Incomplete evaluation records')
    seen = set()
    stages = []
    require(len(recipe['indices']) == 3, 'Expected three stages')
    for i, (order, size, fresh) in enumerate(zip(recipe['indices'], [432,536,307], [432,429,215])):
        require(all(type(k) is int and 0 <= k < 1076 for k in order), 'Invalid row number')
        require(len(order) == len(set(order)) == size, 'Unexpected stage count')
        require(len(set(order) - seen) == fresh, 'Replay mismatch')
        seen.update(order)
        stages.append([train[k] for k in order])
        require(digest(stages[-1]) == recipe['stage_sha256'][i], 'Stage content or order changed')
    require(seen == set(range(len(train))), 'Training populations differ')
    return train, stages, valid, test


def retrieval_inputs(test, predictions, seed=None):
    require(len(predictions) == len(test) == 200, 'Expected exactly 200 predictions')
    order = question_order(seed)
    out = []
    for i in order:
        require(isinstance(predictions[i], str) and predictions[i].strip(), 'Empty prediction')
        out.append(dict(idx=i, split=test[i]['split'], input=test[i]['input'], prediction=predictions[i]))
    return out


def check():
    train, stages, valid, test = splits()
    reference = load('fixed_decomposition')
    require(digest([x['input'] for x in test]) == reference['questions_sha256'], 'Question order changed')
    for order, key in ((None, 'original'), (42, '42'), (43, '43')):
        rows = retrieval_inputs(test, reference['predictions'], order)
        require(digest(rows) == reference['input_sha256'][key], 'Retrieval input mismatch')
    print('PASS | 1,076 unique training pairs | 90 validation | 100 seen + 100 unseen')
    print('PASS | 432 + 536 + 307 exposures | 199 replayed | all three retrieval orders verified')


if __name__ == '__main__':
    check()
