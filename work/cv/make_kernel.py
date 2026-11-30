#!/usr/bin/env python3
"""Generate a standalone Kaggle kernel script for one CV config.

Kaggle script kernels take no argv, so the config tag is baked in by
rewriting the DEFAULT_TAG line of cv_harness.py.
Usage: make_kernel.py <tag>   (tag must exist in cv_harness.CONFIGS)
Writes kernels/kernel_<tag>.py next to this file.
"""
import re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    tag = sys.argv[1]
    src = open(os.path.join(HERE, "cv_harness.py")).read()
    assert f'"{tag}"' in src, f"unknown tag {tag}"
    out, k = re.subn(r'DEFAULT_TAG = "[^"]+"', f'DEFAULT_TAG = "{tag}"', src)
    assert k == 1
    os.makedirs(os.path.join(HERE, "kernels"), exist_ok=True)
    path = os.path.join(HERE, "kernels", f"kernel_{tag}.py")
    open(path, "w").write(out)
    print(path)

if __name__ == "__main__":
    main()
