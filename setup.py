from setuptools import setup, find_packages

setup(
    name="katarina",
    version="0.1",
    packages=find_packages(),
    include_package_data=True,
    entry_points={
        "console_scripts": [
            "minikatarina = katarina.cli:main",
        ],
    },
)
