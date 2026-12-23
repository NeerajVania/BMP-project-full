# START HERE

Goal of this folder: **make the grade shift of our DR (diabetic retinopathy) counterfactuals stronger where it fails**,
written so that another AI can implement it without having to invent anything.

Written on 2026-12-23 for the project owner. Everything about the project's state is true as of that evening.

## Read in this order

| file | what it gives you |
|---|---|
| `00_START_HERE.md` | this page: rules, order of work, a prompt to paste |
| `01_PROJECT_FACTS.md` | paths, tensor shapes, formulas, function names, commands, traps |
| `02_PLANS_REVIEW.md` | what fails today (measured), all plans, the critical review, the ranking, what was dropped and why |
| `P1_...md` to `P7_...md` | one file per plan: idea, pseudocode, commands, checks, pass marks, what to do when it fails |
| `CAMPUS_LAPTOP.md`, `for_campus/` | how to reach the cluster from another laptop on campus, with every file that has to be uploaded |
| `pictures/` | what tonight's tests look like: the success of plan P1, the detour, and the fake improvement that fooled two graders |
| `tested_code/` | real Python for the parts that are easy to get wrong. The folder has the same layout as the project: copy it over `OrdinalDiffusionModels/` (only new files, nothing is overwritten) |

## The problem in three lines

- Our editor removes disease well (80-95 % of the real grade gap) and creates DR4 well.
- It **fails to create mild and moderate disease**: healthy eye -> DR2 covers only 19 % of the real gap, DR1 -> DR2 only 4 %.
- The same without a grader: v3 adds 0.2 new spots to a healthy eye for DR2, where about 2.2 are needed (DR3: 2.2 of 7.6, DR4: 10.0 of 9.6).
- **First success (2026-12-23, late evening):** a small extra network trained the way plan P1 describes lifts DR0 -> DR2 to 0.67 and DR1 -> DR2 to 0.65 on the full benchmark (best model now: `v3_p1small_w6`).
  FID stays 11.9. The price: the eye is kept less exactly (PSNR 40.9 -> 34.8 for these edits) and too many small lesions appear. DR3 is not improved yet. Details in `P1_reverse_pairs.md`.
- More guidance (CFG) does not help: DR0 -> DR2 is 0.30 / 0.26 / 0.22 at CFG 2 / 3 / 4 (an older set of edits; compare these three only with each other).

## Prompt to paste into the other AI

> You are continuing a research project on diabetic-retinopathy counterfactual images. Read `pseudo code/00_START_HERE.md`,
> then `01_PROJECT_FACTS.md`, then `02_PLANS_REVIEW.md`. Implement the plans in the order given in `00_START_HERE.md`,
> one at a time. Use the code in `pseudo code/tested_code/` instead of rewriting it. After each step run the check that
> the plan names and stop if it fails. Never change the pass marks after seeing a result. Report every result as a table
> "ours new vs ours now vs paper vs real eyes", also when it is bad. Follow the owner's rules below.

## The owner's rules (they override everything else in this folder)

1. **Grades stay whole numbers 0-4**, as in the clinic. No fractional "grade dial".
2. Do not propose again: FlowEdit (tested, weak), source-grade guidance `v(src) + w[v(tgt) - v(src)]` (declined: fear of losing
   structure), a lesion mask as a structure tool (rejected). The preferred direction is **changing how the grade is learned
   and conditioned**.
3. The dataset cannot grow (19,165 images).
4. **No git commit without the owner's approval, file by file.** Commit messages: short, plain, no AI co-author line.
5. Existing files: add new files or opt-in flags whose default changes nothing. Never overwrite weights or results.
6. Cluster jobs: set `--time` about 10 % above the estimate. Delete a cluster copy only after the laptop copy is md5-checked.
   Use key-based ssh only. The laptop must be on the campus network.
7. Show results as tables with FID, QWK and grader scores for ours, the paper, the VAE alone and real eyes, and name the best model.

## Order of work

| step | what | why now | cost |
|---|---|---|---|
| 0 | **P1, laptop version**: train the small network longer, choose its setting on the tuning eyes, score it (`P1_reverse_pairs.md`, section "Laptop version") | needs no cluster and no campus network; the first try already lifted DR0 -> DR2 from 0.19 to 0.67 | free, ~2 h of the laptop GPU |
| 1 | **Finish what is already running** (campus network): pull and score "wave 1", `01_PROJECT_FACTS.md` section 8 | it contains `ctrl`, the fair baseline for every new fine-tune (same extra training, no new idea) | paid |
| 2 | **P6 detour** (healthy eye -> DR4 -> DR2) | no training; sets the number that every other plan must beat | 0.6 token |
| 3 | **P1 reverse pairs**, with P4 (`--vis 1`) and the lesion-weighted loss (`--lesion_w 1`) switched on | the main plan; the small test on the laptop worked | ~5.5 tokens |
| 4 | **P7 visible flag** | changes the grade conditioning, the owner's preferred direction; can be added to P1 | ~3 tokens |
| 5 | **P2 cumulative grade LoRA** with its control | second conditioning plan | 6 tokens |
| 6 | **P3 ordinal guidance** | sampling only, can be added on top of any model | 1-2 tokens |
| 7 | **P5 add-ons** | only if a pass mark is still missed | +0-3 tokens each |

Stop when all pass marks are met. After every step write the result into `02_PLANS_REVIEW.md`, section 5, also when it is bad.

Judge every run with `python fid_fair/shift_report.py <new> <baseline>` (shift table and pass marks) **and with your eyes**:
`python fid_fair/look.py ...` draws source, old edit and new edit side by side with a zoom. On 2026-12-23 one idea "improved" DR0 -> DR2 from
0.16 to 0.60 and both graders agreed, but the pictures showed mainly dust specks and light reflexes made stronger, and without that part the gain was gone.
If you cannot look at pictures, `python fid_fair/spots.py <new> <baseline>` counts the spots that are really new: it catches this case without any grader.

## Starting on the laptop (5 minutes)

```
cp -r "pseudo code/tested_code/." OrdinalDiffusionModels/          # Git Bash, from the folder BMP-project
cd OrdinalDiffusionModels
python test_shift.py                                               # must end with ALL TESTS PASSED (CPU, 1 minute)
python fid_fair/shift_report.py v3                                 # must print the shift table of 02_PLANS_REVIEW.md, section 1
```
