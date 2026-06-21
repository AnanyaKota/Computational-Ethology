"""
Setup configuration for the Computational Ethology package.

This setup.py allows the project to be installed as a Python package,
making imports cleaner and the codebase more portable.

Usage:
    pip install -e .    # Install in development mode (editable)
    pip install .       # Install normally
"""

from setuptools import setup, find_packages
from pathlib import Path

# ---------------------------------------------------------------------------
# Read dependencies from requirements.txt so we have a single source of truth
# ---------------------------------------------------------------------------
def parse_requirements(filename: str = "requirements.txt") -> list:
    """Parse requirements.txt, ignoring comments and blank lines."""
    requirements = []
    req_path = Path(__file__).parent / filename
    if req_path.exists():
        with open(req_path, "r") as f:
            for line in f:
                line = line.strip()
                # Skip comments and empty lines
                if line and not line.startswith("#"):
                    requirements.append(line)
    return requirements


# ---------------------------------------------------------------------------
# Read the long description from README if available
# ---------------------------------------------------------------------------
long_description = ""
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    with open(readme_path, "r", encoding="utf-8") as f:
        long_description = f.read()


setup(
    name="computational_ethology",
    version="0.1.0",
    author="Computational Ethology Project Contributors",
    author_email="contributor@example.com",
    description=(
        "Discovering Social Roles in Animal Groups using "
        "Machine Learning and Network Science"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/computational-ethology/computational-ethology",
    # find_packages() automatically discovers all packages under the project
    # root.  It looks for directories containing __init__.py files.
    packages=find_packages(),
    install_requires=parse_requirements(),
    python_requires=">=3.9",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
)
