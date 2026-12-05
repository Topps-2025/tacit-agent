"""Compatibility metadata for legacy pip and setuptools installations."""

from setuptools import find_packages, setup


setup(
    name="tacit-agent",
    version="0.1.0",
    description="Contextual research-policy learning for factor-model co-evolution",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages("src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.26",
        "pandas>=2.1",
        "scikit-learn>=1.4",
    ],
    extras_require={"dev": ["pytest>=8.3", "ruff>=0.7"]},
    entry_points={"console_scripts": ["tacit-agent=tacit_agent.cli:main"]},
)
