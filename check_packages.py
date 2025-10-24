#!/usr/bin/env python3
"""
Safe Package Version Checker

This script safely checks package versions, handling cases where packages
might not be installed without crashing.
"""

from importlib.metadata import version, PackageNotFoundError

def safe_version(package_name):
    """Safely get package version, returning 'Not installed' if package is missing"""
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "Not installed"

def main():
    # List of packages to check
    pkgs = [
        "matplotlib",  # plotting library
        "numpy",      # numerical computing library
        "pandas",     # data manipulation library
        "scipy",      # scientific computing library
        "scikit-learn", # machine learning library
        "tensorflow", # deep learning library
        "torch",      # PyTorch deep learning library
        "jupyter"     # Jupyter notebook environment
    ]

    print("Package Versions:")
    print("=" * 50)
    for pkg in pkgs:
        ver = safe_version(pkg)
        print(f"{pkg:15} : {ver}")
    print("=" * 50)

if __name__ == "__main__":
    main()
