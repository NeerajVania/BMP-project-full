# What the pictures show

Each row is one eye. Most sheets: photo | first set | second set, then the same three zoomed on the place that changed most.

| file | columns |
|---|---|
| `BEST_DR0_to_DR2...`, `BEST_DR1_to_DR2...` (if present) | photo, v3, best model `v3_p1small_w6` |
| `P1_DR0_to_DR2_photo_v3_new.png`, `P1_DR1_to_DR2_photo_v3_new.png` | photo, v3, small P1 network with guidance 2.5 |
| `P1_DR0_to_DR2_guidance_2.5_and_6.png` | photo, small network with guidance 2.5, with guidance 6 |
| `P1_small_network_DR0_to_DR3.png` | photo, v3, small P1 network, asked for DR3 (too many lesions) |
| `P6_detour_old_model_v1_DR0_to_DR2.png` | photo, old model v1 direct, v1 with the detour over DR4 |
| `fake_improvement_drift_correction.png` | photo, v3 DR2, drift-corrected DR2, v3 DR3, drift-corrected DR3, then the same zoomed: old specks get stronger, nothing new |
| `P1_what_differs_inside_a_pair.png` | rows: real photo, healthier version, difference of the pixels, difference of the latents (vessels and rim, only partly lesions) |
