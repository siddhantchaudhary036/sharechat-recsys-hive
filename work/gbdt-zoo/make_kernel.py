#!/usr/bin/env python3
"""Generate a standalone Kaggle kernel script for a set of zoo runs.

Kaggle script kernels are single files with no argv, so this inlines
zoo_configs.py into zoo_runner.py and bakes the run tags into DEFAULT_TAGS.
Usage: make_kernel.py <kernel_name> <tag,tag,...>
Writes kernels/kernel_<kernel_name>.py next to this file.
"""
import re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    name, tags = sys.argv[1], sys.argv[2]
    cfg_src = open(os.path.join(HERE, "zoo_configs.py")).read()
    # strip the configs module docstring (keep code only)
    cfg_src = re.sub(r'^""".*?"""\n', "", cfg_src, count=1, flags=re.S)
    run_src = open(os.path.join(HERE, "zoo_runner.py")).read()
    run_src = run_src.replace(
        "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
        "from zoo_configs import RUNS, FEATURE_SETS\n", "")
    run_src, k = re.subn(r'DEFAULT_TAGS = ""', f'DEFAULT_TAGS = "{tags}"', run_src)
    assert k == 1
    out = cfg_src + "\n\n" + run_src
    os.makedirs(os.path.join(HERE, "kernels"), exist_ok=True)
    path = os.path.join(HERE, "kernels", f"kernel_{name}.py")
    open(path, "w").write(out)
    print(path)


if __name__ == "__main__":
    main()
