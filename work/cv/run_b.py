"""Local runner for CV config B (A + raw embedding dims). Kaggle: use make_kernel.py."""
import os
os.environ.setdefault("CV_TAG", "B_base_ids_geo_raw")
import cv_harness

if __name__ == "__main__":
    cv_harness.main()
