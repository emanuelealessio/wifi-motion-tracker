from setuptools import find_packages, setup

setup(
    name="wifi-motion-tracker",
    version="0.1.0",
    description="Track motion and position via WiFi RSSI field variations",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "matplotlib>=3.7",
        "pandas>=2.0",
        "PyYAML>=6.0",
        "scikit-learn>=1.3",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov",
            "black",
            "mypy",
            "types-PyYAML",
        ],
    },
    entry_points={
        "console_scripts": [
            "wifi-tracker = wifi_tracker.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: POSIX :: Linux",
        "Topic :: Scientific/Engineering",
    ],
)
