"""Card #73 review round 1: the start-state check reads interrupted parts that were cut off early without failing on them."""
import os
import sys

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tools'))
import ppo_compare_seedcheck  # noqa: E402


def _run(folder, n_envs, workers, config=True, base=0):
    """workers: {rank: [start hashes]} written as start files; a rank in 0..n_envs-1 that is not listed has no file."""
    os.makedirs(os.path.join(folder, 'starts'))
    if config:
        with open(os.path.join(folder, 'config.yaml'), 'w') as f:
            yaml.safe_dump({'n_envs': n_envs, 'env_id': 'x', 'seed': 0}, f)
    for rank, shas in workers.items():
        with open(os.path.join(folder, 'starts', '%d.csv' % rank), 'w') as f:
            f.write('# env_module m from /x\nepisode,seed,sha256,obs\n')
            for i, sha in enumerate(shas):
                f.write('%d,%d,%s,1 2 3\n' % (i, base + rank, sha))


def _check(tmp_path, folders):
    out = str(tmp_path / 'seedcheck.txt')
    try:
        ppo_compare_seedcheck.main([*map(str, folders), '--out', out])
        code = 0
    except SystemExit as e:
        code = e.code
    return code, open(out).read()


def test_whole_runs_pass_and_a_repeated_start_fails(tmp_path):
    a, b = tmp_path / 'run', tmp_path / 'run.part0'
    _run(a, 2, {0: ['a1', 'a2'], 1: ['b1', 'b2']})
    _run(b, 2, {0: ['c1'], 1: ['d1']})
    code, text = _check(tmp_path, [a, b])
    assert code == 0 and 'RESULT: no repeated start' in text
    _run(tmp_path / 'again.part1', 2, {0: ['a2'], 1: ['e1']})
    code, text = _check(tmp_path, [a, b, tmp_path / 'again.part1'])
    assert code == 1 and 'RESULT: FAIL' in text


def test_a_part_cut_off_early_is_noted_and_its_other_workers_count(tmp_path):
    whole = tmp_path / 'run'
    _run(whole, 2, {0: ['a1'], 1: ['b1']})
    cut = tmp_path / 'run.part0'
    _run(cut, 2, {0: ['c1', 'c2'], 1: []})            # worker 1 opened its file, wrote no episode
    code, text = _check(tmp_path, [whole, cut])
    assert code == 0 and 'NOTE' in text and 'worker 1 wrote no episode start' in text
    assert 'all training episodes: 4, distinct starts: 4' in text
    # a start that repeats one of the whole run's still fails, even from a cut-off part
    _run(tmp_path / 'run.part1', 2, {0: ['a1']})   # worker 1 never opened its file
    code, text = _check(tmp_path, [whole, tmp_path / 'run.part1'])
    assert code == 1 and '1 start files for 2 workers' in text and 'RESULT: FAIL' in text


def test_a_part_without_config_is_noted_not_fatal(tmp_path):
    whole, cut = tmp_path / 'run', tmp_path / 'run.part0'
    _run(whole, 1, {0: ['a1']})
    _run(cut, 1, {0: ['a1']}, config=False)           # cut off before config.yaml: not counted, not a failure
    code, text = _check(tmp_path, [whole, cut])
    assert code == 0 and 'NOTE' in text and 'no usable config.yaml' in text and 'RESULT: no repeated start' in text


def test_a_folder_that_is_not_a_part_must_be_whole(tmp_path):
    run = tmp_path / 'run'
    _run(run, 2, {0: ['a1']})                          # worker 1 missing, and this is not a part
    code, text = _check(tmp_path, [run])
    assert code == 1 and 'FAIL' in text and 'RESULT: FAIL' in text
    nocfg = tmp_path / 'other'
    _run(nocfg, 1, {0: ['z1']}, config=False)
    code, text = _check(tmp_path, [nocfg])
    assert code == 1 and 'FAIL' in text


def test_a_cut_off_last_line_is_tolerated_in_a_part_only(tmp_path):
    cut, whole = tmp_path / 'run.part0', tmp_path / 'run'
    _run(cut, 1, {0: ['a1', 'a2']})
    _run(whole, 1, {0: ['b1', 'b2']})
    for folder in (cut, whole):
        with open(folder / 'starts' / '0.csv', 'a') as f:
            f.write('2,0,partial')                     # the write a power loss cut off
    code, text = _check(tmp_path, [cut])
    assert code == 0 and 'unreadable line' in text
    code, text = _check(tmp_path, [whole])
    assert code == 1 and 'unreadable line' in text
