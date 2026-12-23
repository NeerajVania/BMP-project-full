# Working from another laptop inside the campus network

The cluster answers only on the campus network. Any laptop there can reach it, and an AI that runs on that laptop can too.

| works there | does not work there |
|---|---|
| everything that runs ON the cluster: check wave 1, the RETFound probe, the detour (P6), making pairs and training with v3 (P1, P7, P2) | scoring (FID, QWK, graders, pictures): it needs the photos, the graders and the GPU of the main laptop |

Take the whole folder `pseudo code` along (about 135 MB, or 115 MB without the pictures).
By USB or Drive, or, once the owner has pushed it, by cloning the owner's private GitHub repo. `LOGIN` below means the owner's cluster login, name@address; it is in `for_campus/hpc/pull_wave.sh`.
All commands are for Git Bash (Mac and Linux: the normal terminal), started in the folder `pseudo code`.

## 1. Connect (once)

The owner does this by hand, because it asks for the cluster password one time. Never write the password into a file or a chat.
```
ssh-keygen -t ed25519          # Enter for every question; if it says that a key already exists, answer n
ssh-copy-id LOGIN              # compare the fingerprint, type yes, then the cluster password
ssh -o BatchMode=yes LOGIN hostname      # must print a name without asking for a password
```
Fingerprint of the cluster (ED25519), as the main laptop knows it: `SHA256:4KE+EDEbDfy4UyY5ESNxiS3dZ5u9lXVDAdrKdQ8eyQU`. If another one is shown, stop and ask.
If it times out, the laptop is not on the campus network (a phone hotspot does not work).

## 2. Look before uploading

```
ssh -o BatchMode=yes LOGIN "quota -s; token-balance; squeue -u \$USER; sacct -X --starttime 2026-12-22 --format=JobID,JobName%20,State,Elapsed"
```
This needs about 290 MB of the home quota (25.6 GB, nearly full). If there is not enough room, first pull wave 1 (step 4), then ask the owner what may be deleted.

## 3. Upload (existing files on the cluster are skipped, never overwritten)

```
R=BMP-project/OrdinalDiffusionModels
[ -f for_campus/upload/out/bench/decoder_for_probe.pt ] || gunzip -k for_campus/upload/out/bench/decoder_for_probe.pt.gz      # unpack the decoder here, once
tar cf - -C tested_code . | ssh -o BatchMode=yes LOGIN "tar xf - --skip-old-files -C $R"
tar cf - --exclude='*.gz' -C for_campus/upload . | ssh -o BatchMode=yes LOGIN "tar xf - --skip-old-files -C $R"
ssh -o BatchMode=yes LOGIN "cd $R && md5sum -c -" < for_campus/upload.md5                      # every line must end with OK
ssh -o BatchMode=yes LOGIN "cd $R && ~/envs/ori/bin/python unpack_best_model.py"               # must print OK: puts the best model's edits together from v3's
```
(GitHub refuses files over 100 MiB. That is why the decoder is zipped and only the 400 edits that differ from v3 travel.)

## 4. Then, in this order

1. **Probe** (`for_campus/hpc/RUNBOOK_astar.md`, step 5) for the wave-1 sets, and add the new best model: `--set v3_p1small_w6=out/bench/v3_p1small_w6/latents_cfg3.pt`.
2. **Pull wave 1**: `bash for_campus/hpc/pull_wave.sh` writes to `for_campus/out/bench/` (about 2.2 GB) and checks every file. It deletes nothing.
3. **P6**, then **P1 with v3**: commands in the plan files. Start with the short test of each plan.
4. Bring `for_campus/out/bench/` back to the main laptop, into `OrdinalDiffusionModels/out/bench/`, and score there (`01_PROJECT_FACTS.md`, section 6).
