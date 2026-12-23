"""Put the edits of the best model (v3_p1small_w6) together again. Run once on the cluster, in the project folder (CPU, under a minute):
    ~/envs/ori/bin/python unpack_best_model.py
GitHub refuses files over 100 MiB, so only the 400 edits that differ from v3 travel (13 MB). v3's own edits are already on the cluster.
Reads   out/bench/v3_inversion/latents_cfg3.pt  and  out/bench/v3_p1small_w6/changed_edits.pt
Writes  out/bench/v3_p1small_w6/latents_cfg3.pt and checks that it holds exactly the original numbers. Never overwrites a file.
"""
import hashlib
import os

import torch

NEW, OUT = "out/bench/v3_p1small_w6/changed_edits.pt", "out/bench/v3_p1small_w6/latents_cfg3.pt"


def digest(z):
    return hashlib.sha256(z.contiguous().numpy().tobytes()).hexdigest()


c = torch.load(NEW, map_location="cpu", weights_only=False)
if not os.path.exists(OUT):
    full = torch.load("out/bench/v3_inversion/latents_cfg3.pt", map_location="cpu", weights_only=False)
    assert list(full["names"]) == list(c["names"]), "v3_inversion holds other eyes than expected"
    full["z"][c["target"], c["eye"]] = c["z"]
    full["args"] = c["args"]
    assert digest(full["z"]) == c["sha256"], "the result differs from the original: is v3_inversion/latents_cfg3.pt the wave-1 file?"
    torch.save(full, OUT + ".tmp")
    os.replace(OUT + ".tmp", OUT)
assert digest(torch.load(OUT, map_location="cpu", weights_only=False)["z"]) == c["sha256"], f"{OUT} exists but holds other numbers"
print("OK:", OUT)
