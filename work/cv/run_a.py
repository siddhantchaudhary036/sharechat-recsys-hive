"""Local runner for CV config A (base + ids + geometry). Kaggle: use make_kernel.py."""
import os
os.environ.setdefault("CV_TAG", "A_base_ids_geo")
import cv_harness

if __name__ == "__main__":
    cv_harness.main()
