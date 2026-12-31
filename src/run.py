"""Run only the paper's decomposition, fixed-decomposition comparison and supplement."""
import argparse
import json
import os
import re
from collections import Counter

from data import RUNS, check, load, require, retrieval_inputs, save
from inference import parse_output, run_inference_sglang_batch, server, truncate_output
import retrieval
import row_score

BASE_MODEL = 'Qwen/Qwen3-8B-Base'
ORDERS = (None, 42, 43)
ARMS = ('fewshot', 'graphrag', 'rescue')


def audit():
    check()
    test = load('test')
    samples = retrieval_inputs(test, load('fixed_decomposition')['predictions'])
    totals = Counter()
    for sample in samples:
        questions = retrieval.extract_subquestions(retrieval.get_decomposition_text(sample))
        totals[sample['split']] += len(questions)
    require(totals == {'seen':121, 'unseen':168}, 'Fixed search count changed')
    require(sum(len(parse_output(t['output'])) for t in test) == 439, 'Reference parser mismatch')
    require(len(retrieval.FEW_SHOT_DEMOS) == 12, 'Check shared demonstrations')
    print('PASS | 439 reference subquestions | 289 fixed search steps | 12 shared demonstrations')


def decompose(regime):
    model = RUNS / regime / 'merged_model'
    require(model.is_dir(), f'Merge {regime} weights first')
    questions = [{'input': t['input']} for t in load('test')]
    for rep in (1,2,3):
        path = RUNS / regime / f'decomposition-{rep}.json'
        if path.exists():
            print('Keeping', path)
            continue
        with server(model) as url:
            raw = run_inference_sglang_batch(url, questions)
        require([r['input'] for r in raw] == [q['input'] for q in questions], 'Order changed')
        predicted = [truncate_output(r['prediction_raw']) for r in raw]
        require(all(s.strip() for s in predicted), 'Empty generation')
        save(path, predicted)


def graph_connection():
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(os.environ['NEO4J_URI'],
                                  auth=(os.environ['NEO4J_USER'], os.environ['NEO4J_PASSWORD']))
    return driver


def check_graph(driver, database):
    driver.verify_connectivity()
    with driver.session(database=database, default_access_mode='READ') as session:
        counts = [session.run(query).single()[0] for query in (
            'MATCH (n) RETURN count(n)', 'MATCH ()-[r]->() RETURN count(r)')]
    require(counts == [11932, 108694], f'Graph counts differ from Section III-B: {counts}')
    print('Graph counts agree with the paper. Separately verify the snapshot and properties.')


def name(seed):
    return 'original' if seed is None else str(seed)


def retrieve(arm):
    test = load('test')
    predictions = load('fixed_decomposition')['predictions']
    db = os.getenv('NEO4J_DATABASE') or None
    with graph_connection() as driver:
        check_graph(driver, db)
        vocab = retrieval.build_vocab(driver, db) if arm != 'fewshot' else None
        scoring_vocab = row_score.build_vocab(driver, db)
        for seed in (ORDERS if arm != 'rescue' else (None,)):
            target = RUNS / arm / (name(seed)+'.json')
            if target.exists():
                print('Keeping', target)
                continue
            inputs = retrieval_inputs(test, predictions, seed)
            rows = []
            with server(BASE_MODEL) as url:
                for r in inputs:
                    result = retrieval.process_sample(r, driver, db, vocab, url, 256, 384,
                                                      synthesize_answer=False, arm=arm)
                    steps = result['steps']
                    gold = test[r['idx']]
                    actual = [x for step in steps for x in step['records']]
                    echoes = row_score.build_echo_values(r['input'], scoring_vocab)
                    score = row_score.score_against_gold(actual, row_score.gold_rows_for(gold), echoes)
                    rows.append({'idx': r['idx'], 'split': r['split'], 'steps': steps,
                                 'row_containment':score['coverage']})
            require(sum(len(r['steps']) for r in rows) == 289, 'Unexpected search count')
            save(target, rows)


def synthesize(arm):
    """Separate pass to keep answer calls out of the Cypher generation sequence."""
    test = load('test')
    for seed in (ORDERS if arm != 'rescue' else (None,)):
        target = RUNS / arm / ('answers-'+name(seed)+'.json')
        if target.exists():
            print('Keeping', target)
            continue
        rows = json.loads((RUNS/arm/(name(seed)+'.json')).read_text())
        require(sorted(r['idx'] for r in rows)==list(range(200)), 'Check retrieval indices')
        answers = []
        with server(BASE_MODEL) as url:
            for row in rows:
                i = row['idx']
                prompt = retrieval.build_answer_prompt(test[i]['input'], row['steps'])
                answer = retrieval.generate_sglang(prompt, url, 384,
                              stop=['\nQuestion:', '\nOriginal question:']).strip()
                answer = re.sub(r'^(?:Final answer|Answer)\s*:\s*', '', answer, flags=re.I).strip()
                require(bool(answer), 'Empty answer')
                answers.append({'idx':i,'answer':answer})
        save(target, sorted(answers, key=lambda r:r['idx']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    subs.add_parser('check')
    subs.add_parser('graph')
    subs.add_parser('decompose').add_argument('regime',choices=('mixed','progressive'))
    for cmd in ('retrieve','synthesize'):
        subs.add_parser(cmd).add_argument('arm',choices=ARMS)
    args = parser.parse_args()
    audit()
    if args.action == 'graph':
        with graph_connection() as driver:
            check_graph(driver, os.getenv('NEO4J_DATABASE') or None)
    elif args.action == 'decompose':
        decompose(args.regime)
    elif args.action == 'retrieve':
        retrieve(args.arm)
    elif args.action == 'synthesize':
        synthesize(args.arm)
