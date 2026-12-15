"""Build the alignment scoring kernel along with the Python package."""

import sys

from setuptools import Extension, setup

flags = (
    ["/std:c++17", "/O2", "/fp:strict"]
    if sys.platform == "win32"
    else ["-std=c++17", "-O3", "-ffp-contract=off"]
)
setup(
    ext_modules=[
        Extension("cdskit._trim", ["cdskit/_trim.cpp"], extra_compile_args=flags)
    ]
)
