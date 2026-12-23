"""Can the disease be SEEN in a photo? Used by plan P4 (show such photos more often) and plan P7 (tell the model which ones they are).

Source: out/bench/grader_train.csv, the answer of the Berens lab's ROBUST grader for every photo (column E_robust = expected grade).
The plain grader stays the judge. Never use the plain grader here.
"""
import numpy as np
import pandas as pd

TYPICAL = np.array([0.28, 0.41, 1.13, 1.90, 2.24])           # robust grader's mean E per real grade (training photos)
MID = np.r_[0.0, (TYPICAL[1:] + TYPICAL[:-1]) / 2]           # half way to the grade below: 0.345, 0.77, 1.515, 2.07
TABLE = "out/bench/grader_train.csv"


def visible_weight(names, grades, table=TABLE, floor=0.15):
    """P4: 1 = the disease is clearly visible, floor = the photo looks healthy although its label says DR2-DR4.
    DR1 keeps weight 1 (it is hardly visible at 256 px); DR0 photos that look diseased get the floor."""
    e, g = pd.read_csv(table).set_index("image_name").loc[list(names), "E_robust"].to_numpy(), np.asarray(grades).astype(int)
    w = np.ones(len(e))
    m = g >= 2
    w[m] = np.clip(e[m] / TYPICAL[g[m]], floor, 1.0)
    w[(g == 0) & (e > 0.8)] = floor
    return w


def looks_like_label(names, grades, table=TABLE):
    """P7: +1 = the photo looks like its label, -1 = it looks healthier than its label (DR1-DR4) or sicker (DR0)."""
    e, g = pd.read_csv(table).set_index("image_name").loc[list(names), "E_robust"].to_numpy(), np.asarray(grades).astype(int)
    return np.where(np.where(g == 0, e < 0.8, e >= MID[g]), 1.0, -1.0).astype(np.float32)
