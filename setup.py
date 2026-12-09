# All metadata lives in pyproject.toml (card #67). This shim keeps
# `python setup.py develop` and old pip versions working.
from setuptools import setup

setup()
