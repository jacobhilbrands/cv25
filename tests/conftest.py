import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)                                    # synthetic.py
sys.path.insert(0, os.path.join(ROOT, "01_classical_cv"))   # chess_cv.py
