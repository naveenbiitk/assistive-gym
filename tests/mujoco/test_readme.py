"""Card #74: the README and the CI workflow say what the code does."""
import importlib.util
import os
import re

import pytest

from conftest import REPO

import assistive_mujoco


def read(*path):
    with open(os.path.join(REPO, *path)) as f:
        return f.read()


README = read('README.md')


def table_rows():
    """The env table's header and rows, as lists of cells."""
    lines = README.split('## Environments')[1].split('\n## ')[0].splitlines()
    rows = [[c.strip() for c in line.strip('|').split('|')] for line in lines if line.startswith('|')]
    return rows[0], rows[2:]


def test_env_table_matches_the_registry():
    header, rows = table_rows()
    assert header == ['Task'] + list(assistive_mujoco.ROBOTS) + ['Status beside the original']
    listed = {'assistive_mujoco/HumanTesting-v0'}
    for row in rows:
        task = row[0]
        for robot, cell in zip(assistive_mujoco.ROBOTS, row[1:-1]):
            assert cell in ('yes', 'yes, + Human', 'no'), (task, robot, cell)
            if cell.startswith('yes'):
                listed.add('assistive_mujoco/%s%s-v0' % (task, robot))
            if cell.endswith('Human'):
                listed.add('assistive_mujoco/%s%sHuman-v0' % (task, robot))
        assert row[-1], task
    assert listed == set(assistive_mujoco.ENV_IDS)
    assert 'assistive_mujoco/HumanTesting-v0' in README


def test_python_example_runs():
    blocks = re.findall(r'^```python\n(.*?)^```', README, re.M | re.S)
    assert len(blocks) == 1
    exec(compile(blocks[0], 'README.md', 'exec'), {})


@pytest.mark.parametrize('doc', ['README.md', 'legacy/README.md'])
def test_links_files_and_modules_exist(doc):
    text = read(doc).split('Below is the README that came with the package')[0]
    folder = os.path.dirname(os.path.join(REPO, doc))
    for link in re.findall(r'\]\((?!http)([^)#]+)\)', text):
        assert os.path.exists(os.path.join(folder, link)), link
    for path in re.findall(r'\b(?:tools|configs)/[\w./-]+\.(?:py|yaml|sh)\b', text):
        assert os.path.isfile(os.path.join(REPO, path)), path
    for module in re.findall(r'python -m ([\w.]+)', text):
        if module.startswith('assistive_'):
            assert importlib.util.find_spec(module) is not None, module


def test_ci_runs_the_tests_on_both_pythons():
    yaml = pytest.importorskip('yaml')
    job = yaml.safe_load(read('.github', 'workflows', 'mujoco-tests.yml'))['jobs']['test']
    assert job['strategy']['matrix']['python-version'] == ['3.10', '3.12']
    script = '\n'.join(step.get('run', '') for step in job['steps'])
    assert 'pip install -e ".[mujoco,train]"' in script and 'pytest -q -rs tests/mujoco' in script
