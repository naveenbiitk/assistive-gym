"""Card #74: the PyBullet package is in legacy/, and the port installs and runs without PyBullet."""
import glob
import os
import re
import subprocess
import sys

import pytest

from conftest import ENV_ID, REPO

from assistive_mujoco.reference import REFERENCE_ASSETS, REFERENCE_DIR

LEGACY = os.path.join(REPO, 'legacy')


def run_python(code, paths):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))
    return subprocess.run([sys.executable, '-c', code], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)


def test_reference_is_in_legacy():
    assert REFERENCE_DIR == os.path.join(LEGACY, 'assistive_gym')
    for path in ('__init__.py', 'config.ini', 'envs/arm_limits_model.py'):
        assert os.path.isfile(os.path.join(REFERENCE_DIR, path)), path
    assert os.path.isfile(os.path.join(REFERENCE_ASSETS, 'realistic_arm_limits_model.h5'))
    assert not os.path.isfile(os.path.join(REPO, 'assistive_gym', '__init__.py'))


def test_root_has_no_scripts_or_images():
    for pattern in ('test_*.py', '*.png', '*.jpg', '*.gif'):
        assert glob.glob(os.path.join(REPO, pattern)) == [], pattern


def test_pybullet_is_an_extra():
    with open(os.path.join(REPO, 'pyproject.toml')) as f:
        text = f.read()
    base = re.search(r'^dependencies = \[(.*?)^\]', text, re.M | re.S).group(1)
    assert 'pybullet' not in base and 'screeninfo' not in base and 'gymnasium' in base
    assert re.search(r'^pybullet = \["pybullet', text, re.M)


def test_port_and_trainer_run_without_pybullet():
    """With pybullet and the reference's other needs blocked: make and step an env, import the trainer."""
    res = run_python(
        'import sys\n'
        'sys.modules.update(pybullet=None, screeninfo=None, numpngw=None, assistive_gym=None)\n'
        'import gymnasium as gym, assistive_mujoco\n'
        'from assistive_mujoco import train_sb3, learn\n'
        'train_sb3.register_envs("assistive_mujoco")\n'
        'env = gym.make(%r); env.reset(seed=0); env.step(env.action_space.sample()); env.close()\n'
        'assert train_sb3.load_config(learn.default_config())["env_module"] == "assistive_mujoco"\n'
        'print("ok")\n' % ENV_ID, [REPO])
    assert res.returncode == 0 and res.stdout.strip().endswith('ok'), res.stderr[-3000:]


def test_old_trainer_name_gives_the_moved_module():
    res = run_python(
        'from assistive_gym import train_sb3 as old\n'
        'import assistive_gym.train_sb3\n'
        'from assistive_mujoco import train_sb3 as new\n'
        'assert old is new and assistive_gym.train_sb3 is new\n', [REPO, LEGACY])
    assert res.returncode == 0, res.stderr[-3000:]


@pytest.mark.parametrize('module', ['assistive_gym.train_sb3', 'assistive_mujoco.train_sb3', 'assistive_mujoco.learn'])
def test_trainer_runs_as_a_module(module):
    pytest.importorskip('yaml')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO, LEGACY]))
    res = subprocess.run([sys.executable, '-m', module, '--help'], cwd=REPO, env=env, capture_output=True,
                         text=True, timeout=300)
    assert res.returncode == 0 and '--evaluate' in res.stdout, res.stderr[-3000:]


def test_reference_configs_find_the_package_from_a_checkout():
    """A config without env_module is the reference's: the trainer adds legacy/ when it must."""
    res = run_python(
        'from assistive_mujoco import train_sb3\n'
        'print(train_sb3.register_envs(None).__file__)\n', [REPO])
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.strip().endswith(os.path.join('assistive_gym', '__init__.py')), res.stdout


def test_reference_found_beside_a_leftover_folder(tmp_path):
    """After a pull, assistive_gym/ stays with only __pycache__ in it and imports as an empty package."""
    (tmp_path / 'assistive_gym' / '__pycache__').mkdir(parents=True)
    res = run_python(
        'import importlib.util\n'
        'assert importlib.util.find_spec("assistive_gym").origin is None\n'
        'from assistive_mujoco import train_sb3\n'
        'print(train_sb3.register_envs(None).__file__)\n', [str(tmp_path), REPO])
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.strip() == os.path.join(REFERENCE_DIR, '__init__.py'), res.stdout


def test_asset_builder_reads_the_bad_xml_version(tmp_path):
    """The Sawyer URDF declares XML version "1", which newer expat rejects: the builder must not care."""
    from assistive_mujoco.envs.assets import build
    path = tmp_path / 'robot.urdf'
    path.write_bytes(b'<?xml version="1" ?>\n<robot name="r"><link name="a"/></robot>\n')
    assert build.read_urdf(str(path)).find('link').get('name') == 'a'
    with open(os.path.join(REFERENCE_ASSETS, 'sawyer', 'sawyer.urdf'), 'rb') as f:
        assert f.readline().strip() == b'<?xml version="1" ?>'   # what read_urdf is for
    assert build.read_urdf(os.path.join(REFERENCE_ASSETS, 'sawyer', 'sawyer.urdf')).tag == 'robot'


def test_asset_check_tolerates_rounding_only():
    from assistive_mujoco.envs.assets import build
    a = '<body name="link_1" pos="0.1 -2.5e-05 300"/>'
    assert build.number_difference(a, a) == 0.0
    assert build.number_difference(a, a.replace('0.1 ', '0.10000000000000002 ')) < build.ROUNDING
    assert build.number_difference(a, a.replace('0.1 ', '0.1000001 ')) > build.ROUNDING    # a real change
    assert build.number_difference(a, a.replace('300', '300.001')) > build.ROUNDING
    assert build.number_difference(a, a.replace('link_1', 'link_2')) is None   # names match exactly
    assert build.number_difference(a, a.replace('pos', 'size')) is None
    assert build.number_difference(a, a.replace(' 300', '')) is None
    # what x86 and aarch64 differ by: a default pose written on one and left out on the other
    geom = '<body pos="0 0 1">\n  <geom name="g" pos="0 0 0" quat="1 -0 0 0" size="1"/>\n</body>'
    bare = geom.replace(' pos="0 0 0" quat="1 -0 0 0"', '')
    assert build.without_default_poses(geom) == build.without_default_poses(bare) == bare
    for other in ('pos="0 0 0.1"', 'quat="0.707 0.707 0 0"'):
        moved = bare.replace('size="1"', other + ' size="1"')
        assert build.number_difference(build.without_default_poses(moved), build.without_default_poses(geom)) is None
    assert build.without_default_poses('<body pos="0 0 0">') == '<body pos="0 0 0">'   # geoms only


def test_asset_check_compares_names_exactly():
    """Card #74 review: mesh_01.obj and mesh_1.obj are different names; a tolerance is for numbers only."""
    from assistive_mujoco.envs.assets import build
    a = '<geom mesh="mesh_01" file="meshes/mesh_01.obj" size="0.5 1"/>'
    assert build.number_difference(a, a) == 0.0
    assert build.number_difference(a, a.replace('mesh_01', 'mesh_1')) is None
    assert build.number_difference(a, a.replace('mesh_01.obj', 'mesh_1.obj')) is None
    assert build.number_difference(a, a.replace('"0.5 1"', '"0.50000000000000001 1"')) == 0.0
    assert build.number_difference(a, a.replace('"0.5 1"', '"0.6 1"')) > build.ROUNDING
