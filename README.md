# DR counterfactual project (full private copy)

"What would this eye look like at diabetic retinopathy grade 0 to 4?" Our own VAE, a DiT rectified-flow model (v3) and a small extra network that adds DR2.

| folder | content |
|---|---|
| `OrdinalDiffusionModels/` | the code: models, training, sampling, cluster jobs (`hpc/`), scoring (`fid_fair/`), result tables and logs (`out/`) |
| `pseudo code/` | plans for a stronger grade shift with tested code. Start with `pseudo code/00_START_HERE.md` |
| `report/` | report and method write-up |
| `RETFound_ref/` | copy of the public RETFound code, see its `LICENSE` |

**Not in this repo**, because of GitHub's size limits: the photo dataset (22.6 GB), generated images and latents (17.7 GB) and the model weights (2.8 GB).
They are on the main laptop. The weights of v3 are only on the cluster.

Working from another laptop on campus: `pseudo code/CAMPUS_LAPTOP.md`. Keep this repo private: it holds unpublished work.
