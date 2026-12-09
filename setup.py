from setuptools import setup, find_packages
import sys, os.path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'assistive_gym'))

# with open("README.md", "r") as f:
#     long_description = f.read()

directory = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'assistive_gym', 'envs', 'assets')
data_files = [os.path.join(os.path.dirname(os.path.realpath(__file__)), 'assistive_gym', 'config.ini')]

for root, dirs, files in os.walk(directory):
    for fn in files:
        data_files.append(os.path.join(root, fn))

setup(name='assistive-gym',
    version='1.0',
    packages=find_packages(),
    python_requires='>=3.10',
    install_requires=[
        # Card #30: Gymnasium + Stable-Baselines3 (PyTorch). Ray, TensorFlow and
        # Keras are no longer needed (the arm-limit model runs in NumPy).
        'gymnasium>=1.0',
        'pybullet>=3.2.5',
        'numpy>=1.22',
        'screeninfo==0.6.1',        # monitor detection (base_env, env)
        'scipy>=1.9',               # human.py spatial transforms
        'h5py>=3.0',                # reads realistic_arm_limits_model.h5
        'numpngw>=0.1.4',           # animated-png writer
    ],
    extras_require={
        # torch: on Jetson install NVIDIA's JetPack wheel first (see README / hub machines.md)
        'train': ['stable-baselines3>=2.3', 'torch', 'pyyaml', 'pandas', 'matplotlib'],
        'rllib': ['ray[rllib]>=2.9'],  # only for the cooperative *Human envs' MultiAgentEnv registration
    },
    # description='Physics simulation for assistive robotics and human-robot interaction.',
    # long_description=long_description,
    # mention extra lib installed;
    long_description_content_type="text/markdown",
    url='https://github.com/Healthcare-Robotics/assistive-gym',
    author='Zackory Erickson',
    author_email='zackory@gatech.edu',
    license='MIT',
    platforms='any',
    keywords=['robotics', 'assitive robotics', 'human-robot interaction', 'physics simulation'],
    package_data={'assistive_gym': data_files},
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'License :: OSI Approved :: MIT License',
        'Operating System :: Microsoft :: Windows', 'Operating System :: POSIX :: Linux',
        'Operating System :: MacOS', 'Intended Audience :: Science/Research',
        "Programming Language :: Python",
        'Programming Language :: Python :: 3.6', 'Topic :: Games/Entertainment :: Simulation',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Framework :: Robot Framework'
    ],
)
