# Milestone 3 - Contribute

Task from the project description:

- Does fine-tuning hurt performance on the unseen domain, and can weight averaging (WiSE-FT) fix it?
- What happens with only a few training images per class?
- Are the model's confidence scores reliable on the unseen domain?

In short. Milestone 2 found that full fine-tuning of CLIP ViT-B/16 is below CLIP zero-shot on the held-out domain (95.4 vs. 97.2, one seed). Over 5 seeds (20 paired runs) the drop is confirmed: fine-tuning loses 1.2 points against zero-shot (p = 0.0005), mostly on sketch. WiSE-FT, the weight average of the zero-shot and the fine-tuned model, fixes it: with α = 0.5 it reaches 97.5 ± 0.3, above both the fine-tuned model (+1.6) and zero-shot (+0.34, p = 0.039). The same holds with only 1, 4 or 16 images per class. The mixing coefficient α cannot be chosen on training-domain validation. All models are over-confident on sketch, and temperature scaling fitted on the training domains does not fix it. We then tried six ideas to go further, and report all of them, including the five that did not work: choosing α on validation, a prompt ensemble, a frozen head, weight averaging along training (SWA, which looked best on 3 seeds and was not confirmed on 2 new seeds) and a domain-alignment loss (CORAL). The one that worked is a larger CLIP: ViT-L/14 + WiSE-FT reaches 98.6 ± 0.2, sketch 95.3.

All numbers in this README come from the executed notebooks in this folder, so they can be checked without running anything.

| Notebook | Experiments |
|---|---|
| `M3_wiseft_clip.ipynb` | E21: fine-tuning from the zero-shot head + WiSE-FT, 3 seeds × 4 held-out domains |
| `M3_extensions_clip.ipynb` | E23 few images per class, E25 reliability on sketch, paired statistics of E21 |
| `M3_improve_E26_prompts.ipynb` | E26: prompt ensemble for the zero-shot head |
| `M3_improve_E27_vitl14.ipynb` | E27: larger backbone, CLIP ViT-L/14: zero-shot, fine-tuning and WiSE-FT, 3 seeds |
| `M3_improve_E28_gentle_ft.ipynb` | E28a: fine-tuning with the zero-shot head frozen |
| `M3_improve_E29_weight_avg.ipynb` | E29: weight averaging along the training run (SWA) + WiSE-FT |
| `M3_confirm_E30_seeds34.ipynb` | E30: E21 and E29 on two new seeds (3, 4), to confirm E29; also gives E21 on 5 seeds |
| `M3_improve_E31_coral.ipynb` | E31: CORAL domain-alignment loss, γ = 1 and 10, 5 seeds |
| `M3_error_examples.ipynb` | sketches that every model gets wrong (no training) |

## 1. Research questions

1. Main: is the drop of fine-tuning on the unseen domain real across seeds, and does weight-space ensembling (WiSE-FT) recover the zero-shot robustness while keeping what fine-tuning learns? (E21)
2. With only k = 1, 4 or 16 images per class in each training domain, does fine-tuning still hurt, and does WiSE-FT still help? (E23)
3. Are the confidence scores reliable on the unseen domain, and does temperature scaling fitted on the training domains fix them? (E21, E25)
4. Can the result of E21 be improved without using the held-out domain? (E26-E31)

## 2. Experimental protocol

| Setting | Value |
|---|---|
| Codebase | DomainBed + the Milestone 2 patches (2a-2g, unchanged) + 2i (zero-shot head for CLIP), 2j (few-shot subset), 2k (prompt ensemble, gradient checkpointing) |
| Backbone | CLIP ViT-B/16, OpenCLIP `laion2b_s34b_b88k` (same weights as Milestone 2) |
| Fine-tuning | full fine-tuning initialised from the zero-shot classifier (head = logit scale × normalised text embedding of "a photo of a {class}.", on normalised image features), Adam, LR 1e-5 for all weights, 1500 steps, 32 images per training domain, DomainBed augmentation |
| Fine-tuned model θ1 | checkpoint chosen by DomainBed's training-domain validation (`IIDAccuracySelectionMethod`), as in Milestones 1-2 |
| WiSE-FT | θα = (1 - α)·θ0 + α·θ1, α = 0, 0.1, …, 1 (α = 0: zero-shot, α = 1: fine-tuned) |
| Choice of α | highest training-domain validation accuracy (α*, ties: smaller α); α = 0.5 reported as a fixed reference |
| Calibration | ECE (15 bins) and NLL on the held-out domain, before and after temperature scaling (T fitted on the training-domain validation set) |
| Seeds | 0, 1, 2 (`--trial_seed` = `--seed`; seed 0 = the Milestone 1-2 split) × 4 held-out domains = 12 runs per setting |
| Statistics | mean ± sample std over seeds (ddof = 1; the average over domains is computed per seed first). Two models are compared on the same 12 (seed, domain) runs: mean difference, 95% interval, number of runs where the first is better, paired t-test |
| Test domain | used only for the final numbers, never for any choice |

What changes with respect to Milestone 2 full fine-tuning (one factor). The classifier starts from the zero-shot head instead of a random one, so the fine-tuned and zero-shot models share the same parametrisation and can be averaged weight by weight. Because the head is no longer random, it gets the same LR as the backbone (no 10× head LR).

Validation for α. The validation and test splits are rebuilt with DomainBed's own split function and seeds, so they are exactly the splits of the training run, but the images are not augmented (DomainBed evaluates its validation on augmented images, which adds noise to the choice of α). Zero-shot (α = 0) is evaluated on the same 80% `in` split of the held-out domain as the trained models.

Checks built into the notebooks. Every patch asserts its anchor; the smoke test checks that the model with the zero-shot head is CLIP zero-shot (> 90% on photos before training); α = 1 must reproduce the held-out accuracy that DomainBed logged for the selected checkpoint; the improvement notebooks check that their single-prompt zero-shot model reproduces E21.

## 3. Does fine-tuning hurt, and does WiSE-FT fix it? (E21)

Accuracy on the held-out domain (%, mean ± std over seeds 0, 1, 2); ECE = mean over the 12 runs.

| Model | A | C | P | S | Avg | ECE (%) | ECE after TS (%) |
|---|---|---|---|---|---|---|---|
| CLIP zero-shot (α = 0) | 98.6 ± 0.2 | 99.2 ± 0.1 | 99.8 ± 0.0 | 90.8 ± 0.1 | 97.1 ± 0.1 | 1.6 | 2.5 |
| Fine-tuned (α = 1) | 96.8 ± 1.4 | 97.5 ± 0.7 | 99.7 ± 0.1 | 89.2 ± 2.9 | 95.8 ± 1.1 | 2.9 | 2.3 |
| WiSE-FT, α = 0.5 (fixed) | 98.8 ± 0.4 | 99.0 ± 0.3 | 99.9 ± 0.0 | 92.0 ± 1.1 | 97.4 ± 0.4 | 1.7 | 1.7 |
| WiSE-FT, α* (validation) | 98.2 ± 0.9 | 98.5 ± 0.7 | 99.8 ± 0.1 | 91.0 ± 1.8 | 96.9 ± 0.8 | 1.9 | 1.9 |

Paired differences over the 12 runs:

| Comparison | Mean diff. | 95% interval | Better in | p |
|---|---|---|---|---|
| fine-tuned - zero-shot | -1.28 | [-2.28, -0.28] | 1/12 | 0.017 |
| WiSE-FT 0.5 - zero-shot | +0.32 | [-0.16, +0.80] | 9/12 | 0.17 |
| WiSE-FT 0.5 - fine-tuned | +1.60 | [+0.75, +2.45] | 12/12 | 0.002 |
| WiSE-FT α* - zero-shot | -0.20 | [-0.81, +0.41] | 5/12 | 0.49 |

α* per run (A C P S): seed 0: 0.6 0.5 0.8 0.1, seed 1: 0.7 0.8 0.7 0.7, seed 2: 0.8 0.6 0.6 0.3.

Answers.

1. Fine-tuning hurts the unseen domain: -1.3 on average against zero-shot, worse in 10 of 12 runs (one tie), and it is unstable across seeds (std 2.9 on sketch against 0.1 for zero-shot).
2. WiSE-FT with a fixed α = 0.5 fixes it: better than the fine-tuned model in every run (+1.6), and slightly better than zero-shot (+0.3, 9 of 12 runs, not significant), mostly on sketch (+1.2). The held-out curve peaks around α ≈ 0.3 (figure `figures/m3_wiseft_alpha.png`).
3. α cannot be chosen on training-domain validation: validation keeps rising up to α = 0.6-0.8 (it rewards specialisation to the source styles), so α* ≥ 0.5 in 10 of 12 runs and WiSE-FT α* ends below zero-shot. On sketch the validation curve is flat (99.4-99.8%) and α* is noise.
4. Errors: giraffes predicted as horses on sketch are the main error of every model (giraffe accuracy about 75%); fine-tuning loses person on art, horse on cartoon and dog on sketch, and WiSE-FT recovers most of it.
5. Some errors are not the network's fault. On seed 0 (sketch held out), 149 of 3144 sketches (4.7%) are wrong for all three models, mostly giraffes predicted as horses (63) and dogs predicted as horses (22). Looking at them (`M3_error_examples.ipynb`), many are ambiguous for a person too: a giraffe drawn as a head with a short neck and no spots, a dog with a horse's long face, a dog's head that looks like a human face.

![Sketches wrong for all three models](figures/m3_ambiguous_sketches.png)

Six of the 149 sketches wrong for zero-shot, WiSE-FT 0.5 and fine-tuned (seed 0), chosen from the gallery `figures/m3_sketch_all_wrong_s0.png` (gallery numbers 31, 2, 1, 12, 28, 26). The prediction shown is zero-shot's.

Five seeds (E30 adds seeds 3 and 4 with the same code). With 12 runs the gain of WiSE-FT over zero-shot was not significant, so we report E21 on all 20 runs as the main result:

| Model | A | C | P | S | Avg |
|---|---|---|---|---|---|
| CLIP zero-shot (α = 0) | 98.6 ± 0.1 | 99.3 ± 0.1 | 99.8 ± 0.0 | 90.9 ± 0.3 | 97.1 ± 0.1 |
| Fine-tuned (α = 1) | 97.1 ± 1.2 | 97.7 ± 0.6 | 99.5 ± 0.3 | 89.3 ± 2.1 | 95.9 ± 0.8 |
| WiSE-FT, α = 0.5 | 98.9 ± 0.4 | 99.0 ± 0.2 | 99.9 ± 0.0 | 92.2 ± 0.8 | 97.5 ± 0.3 |
| WiSE-FT, α* (validation) | 98.4 ± 0.7 | 98.7 ± 0.6 | 99.8 ± 0.1 | 91.7 ± 1.5 | 97.2 ± 0.7 |

Paired over 20 runs: fine-tuned - zero-shot -1.22 [-1.82, -0.61], better in 1 of 20 (1 tie), p = 0.0005; WiSE-FT 0.5 - zero-shot +0.34 [+0.02, +0.66], better in 14 of 20 (1 tie), p = 0.039.

## 4. Few images per class (E23)

k images per class in each training domain, drawn from its `in` split with a seed fixed by (trial seed, domain), 300 steps, last step (a few-shot setting has no validation set). k and the step count were fixed before the runs. 36 runs. The row "all" is E21.

| k | Zero-shot | Fine-tuned | WiSE-FT 0.5 | Fine-tuned, sketch | WiSE-FT 0.5, sketch |
|---|---|---|---|---|---|
| 1 | 97.1 ± 0.1 | 95.0 ± 0.7 | 97.3 ± 0.3 | 86.9 ± 4.0 | 91.9 ± 1.3 |
| 4 | 97.1 ± 0.1 | 96.6 ± 0.6 | 97.5 ± 0.3 | 90.2 ± 2.4 | 92.2 ± 1.1 |
| 16 | 97.1 ± 0.1 | 96.8 ± 0.4 | 97.8 ± 0.0 | 92.3 ± 1.9 | 93.4 ± 0.2 |
| all (E21) | 97.1 ± 0.1 | 95.8 ± 1.1 | 97.4 ± 0.4 | 89.2 ± 2.9 | 92.0 ± 1.1 |

WiSE-FT 0.5 against fine-tuned: +2.3 (k = 1), +0.9 (k = 4), +1.0 (k = 16), better in 11-12 of 12 runs, p < 0.01 for every k. Against zero-shot: +0.2 to +0.7, p = 0.07-0.40.

Answer. With a single image per class fine-tuning hurts the most (-2.1 against zero-shot, sketch 86.9 ± 4.0) and WiSE-FT still brings it back to zero-shot level or slightly above. With 16 images per class and 300 steps, WiSE-FT reaches 97.8, more than with all images and 1500 steps: fewer updates keep the fine-tuned weights closer to zero-shot, which is what WiSE-FT needs. Figure: `figures/m3_fewshot.png`.

## 5. Are the confidence scores reliable? (E21, E25)

E21: all models are calibrated on art, cartoon and photo (ECE 0.2-2.0%) but over-confident on sketch (ECE zero-shot 5.2%, fine-tuned 7.5%, WiSE-FT α* 5.7%). Temperature scaling fitted on the training domains does not transfer: T ≈ 0.96 when sketch is held out (no effect), T ≈ 1.5 when sketch is a training domain (it over-softens the easy held-out domain, zero-shot ECE on art from 0.5% to 2.2%).

E25 reruns the E21 sketch runs (3 seeds) and saves the confidence of every image, to draw the reliability diagram (3 seeds pooled, 15 bins):

| Model | Accuracy | Mean confidence | ECE | Images with confidence ≥ 0.95 | Accuracy on them |
|---|---|---|---|---|---|
| Zero-shot | 90.8 | 95.9 | 5.2 | 85% | 96.8 |
| WiSE-FT 0.5 | 92.6 | 97.3 | 4.7 | 90% | 96.7 |
| Fine-tuned | 91.1 | 97.0 | 5.9 | 88% | 95.5 |

Answer. No, not on sketch. Most sketches get a confidence above 0.95 and those are about 96% correct, so the high-confidence predictions are usable. The problem is the remaining 10-15%: between confidence 0.4 and 0.9 the accuracy is 10-30 points below the confidence, for all three models (figure `figures/m3_reliability_sketch.png`). WiSE-FT has the lowest ECE, but the difference is small.

Reproducibility. E25 is the same code and seeds as E21 on sketch. Zero-shot is identical, WiSE-FT 0.5 differs by up to 1.6 points, the fine-tuned model by up to 5.7 points (seed 1: 91.7 vs. 86.0). GPU training is not bit-exact, and a small difference in the weights can change which checkpoint training-domain validation selects. So the std of the fine-tuned model in the tables also includes this effect, and WiSE-FT is much less sensitive to it.

## 6. Going further: six ideas, five that did not work (E21, E26-E31)

We report every idea we tried, including the ones that failed, because the failures say as much about the problem as the result that worked. One factor changes per experiment against E21; everything else, the seeds and the splits are the E21 ones, and nothing is chosen on the held-out domain.

| Idea | Why we expected it to help | Result | Verdict |
|---|---|---|---|
| Choose α on training-domain validation (α*, E21) | let the data pick the mixing coefficient | 97.2 vs. 97.5 with α fixed at 0.5 (5 seeds) | did not work: validation is flat on the unseen style |
| Prompt ensemble (E26) | 80 templates instead of "a photo of a …"; some say "a sketch of a …" | zero-shot 97.4 (+0.34, 12 of 12 runs, p = 0.0015); WiSE-FT 97.6 (+0.19, p = 0.44) | excluded: the templates name the test styles |
| Frozen zero-shot head (E28a) | the image features must stay aligned with the text embeddings (FLYP's frozen-head baseline) | fine-tuned 96.4 (+0.64, p = 0.30); WiSE-FT 97.6 (+0.24, p = 0.31) | not significant |
| Weight average along training, SWA (E29, E30) | averaging checkpoints gives flatter minima (SWA, SWAD) | seeds 0-2: SWA + WiSE-FT 98.0 (+0.55, p = 0.047); new seeds 3-4: +0.06 (p = 0.49) | not confirmed |
| Domain-alignment loss, CORAL (E31) | align feature means and covariances across training domains | WiSE-FT 97.5 (γ = 1) and 97.8 (γ = 10); +0.06 and +0.35, p ≥ 0.13 | not significant |
| Larger CLIP, ViT-L/14 (E27) | a larger image tower trained on the same LAION-2B data | zero-shot 98.3; WiSE-FT 98.6 ± 0.2, sketch 95.3 | worked |

Results (E27 and E28a: 3 seeds, 12 runs; E31: 5 seeds, 20 runs):

| Model | A | C | P | S | Avg | ECE (%) |
|---|---|---|---|---|---|---|
| E21 WiSE-FT 0.5 (reference, 5 seeds) | 98.9 ± 0.4 | 99.0 ± 0.2 | 99.9 ± 0.0 | 92.2 ± 0.8 | 97.5 ± 0.3 | 1.6 |
| E26 zero-shot, prompt ensemble | 98.8 ± 0.1 | 99.4 ± 0.1 | 99.9 ± 0.0 | 91.6 ± 0.2 | 97.4 ± 0.1 | 1.5 |
| E26 WiSE-FT 0.5 | 98.6 ± 0.2 | 99.1 ± 0.2 | 99.9 ± 0.0 | 92.8 ± 0.8 | 97.6 ± 0.2 | 1.5 |
| E28a fine-tuned, frozen head | 97.3 ± 0.7 | 97.4 ± 0.6 | 99.6 ± 0.2 | 91.5 ± 1.0 | 96.4 ± 0.4 | 2.2 |
| E28a WiSE-FT 0.5 | 98.8 ± 0.3 | 99.0 ± 0.1 | 99.9 ± 0.0 | 92.8 ± 0.5 | 97.6 ± 0.1 | 1.5 |
| E29 SWA (α = 1), seeds 0-2 | 98.4 ± 0.1 | 98.1 ± 0.5 | 99.8 ± 0.1 | 92.7 ± 0.7 | 97.2 ± 0.2 | 1.8 |
| E29 SWA + WiSE-FT 0.5, seeds 0-2 | 99.1 ± 0.2 | 99.2 ± 0.2 | 99.9 ± 0.0 | 93.6 ± 0.3 | 98.0 ± 0.0 | 1.3 |
| E29 + E30 SWA + WiSE-FT 0.5, seeds 0-4 | 99.0 ± 0.2 | 99.2 ± 0.2 | 99.9 ± 0.0 | 93.3 ± 0.5 | 97.8 ± 0.2 | 1.3 |
| E31 CORAL γ = 1, fine-tuned | 97.9 ± 0.5 | 97.8 ± 0.7 | 99.7 ± 0.1 | 91.0 ± 1.0 | 96.6 ± 0.3 | 2.1 |
| E31 CORAL γ = 1, WiSE-FT 0.5 | 98.9 ± 0.2 | 99.0 ± 0.3 | 99.9 ± 0.0 | 92.4 ± 0.8 | 97.5 ± 0.2 | 1.5 |
| E31 CORAL γ = 10, fine-tuned | 98.2 ± 0.5 | 97.8 ± 0.5 | 99.8 ± 0.1 | 91.1 ± 3.3 | 96.7 ± 0.9 | 2.1 |
| E31 CORAL γ = 10, WiSE-FT 0.5 | 99.0 ± 0.2 | 99.2 ± 0.2 | 99.9 ± 0.0 | 93.2 ± 1.4 | 97.8 ± 0.4 | 1.2 |
| E27 ViT-L/14 zero-shot | 98.9 ± 0.1 | 99.9 ± 0.0 | 99.9 ± 0.0 | 94.6 ± 0.1 | 98.3 ± 0.0 | 1.0 |
| E27 ViT-L/14 fine-tuned | 98.4 ± 0.8 | 99.3 ± 0.3 | 99.9 ± 0.1 | 93.7 ± 2.1 | 97.8 ± 0.4 | 1.5 |
| E27 ViT-L/14 WiSE-FT 0.5 | 99.2 ± 0.1 | 99.9 ± 0.0 | 100.0 ± 0.0 | 95.3 ± 0.6 | 98.6 ± 0.2 | 0.9 |

What we conclude.

- α* (E21): training-domain validation keeps rising up to α = 0.6-0.8 and is flat on sketch, so it cannot pick α. The fixed α = 0.5, decided before the runs, is the better rule.
- Prompt ensemble (E26): it improves zero-shot in every run, but the templates name the PACS styles (sketch, drawing, painting, cartoon), so it uses knowledge of what the unseen domains look like. As in Milestone 2, we report it as an analysis and do not use it.
- Frozen head (E28a): right direction (fine-tuned sketch 91.5 vs. 89.2), differences not significant.
- SWA (E29, E30): on seeds 0-2 SWA + WiSE-FT looked like the best ViT-B/16 model (98.0 ± 0.0, +0.55 over WiSE-FT, p = 0.047). Since we had tried several ideas, a p-value of 0.047 is weak evidence, so we fixed a test in advance and ran two new seeds. There the gain was +0.06 [-0.14, +0.26], p = 0.49: not confirmed. SWA does improve the fine-tuned model on its own (97.2 vs. 95.8, std 0.2 vs. 1.1; +1.19 over 20 runs, p = 0.006), but on top of WiSE-FT the two weight averages overlap. Figure: `figures/m3_swa_wiseft.png`.
- CORAL (E31): two penalty weights from DomainBed's own search range (1 and 10), fixed before the runs, because the normalised CLIP features make the penalty much smaller than with ResNet-50 features. Four tests fixed in advance, threshold 0.05 / 4 = 0.0125 (Bonferroni). None is significant: fine-tuned +0.69 (p = 0.077) and +0.80 (p = 0.16), WiSE-FT +0.06 (p = 0.70) and +0.35 (p = 0.13). The penalty did act (it falls from 5.3e-4 to 6.8e-5 with γ = 10). Same pattern as SWA: it helps the fine-tuned model alone, not on top of WiSE-FT. This extends to CLIP the DomainBed finding that domain-generalization losses rarely beat ERM.
- Larger CLIP (E27): ViT-L/14 zero-shot is +1.25 over ViT-B/16 zero-shot (12 of 12 runs, p = 0.017, sketch +3.8) with no training. The test fixed before seeds 1-2: ViT-L WiSE-FT 0.5 vs. ViT-L zero-shot, +0.24 [+0.00, +0.48], better in 7 of 12 (2 ties), p = 0.046. Against ViT-B WiSE-FT 0.5 on the same runs: +1.17, p = 0.014. The larger model suffers less from fine-tuning (-0.5 vs. -1.2 for ViT-B), but its fine-tuned sketch accuracy is still unstable (93.7 ± 2.1) and WiSE-FT removes that (95.3 ± 0.6). It costs about 4.5× the compute per image (28 minutes per run on an A100, with gradient checkpointing from the first step).

How we avoided fooling ourselves. Every idea was compared with the E21 model on the same (seed, domain) runs; α, k, the few-shot steps and the CORAL weights were fixed before the runs; the best-looking result (SWA) was re-tested on seeds that played no part in finding it; E31 used a Bonferroni threshold.

## 7. Progression over the project

| Milestone | Model | Avg | Sketch |
|---|---|---|---|
| 1 | ResNet-50, ERM | 84.9 | 78.3 |
| 2 | CLIP ViT-B/16 + LoRA (one seed) | 97.1 | 92.4 |
| 2 | CLIP ViT-B/16 zero-shot (no training) | 97.2 | 91.0 |
| 3 | CLIP ViT-B/16, WiSE-FT 0.5 (5 seeds), main result | 97.5 ± 0.3 | 92.2 ± 0.8 |
| 3 | CLIP ViT-L/14, WiSE-FT 0.5 (3 seeds), best model | 98.6 ± 0.2 | 95.3 ± 0.6 |

## 8. Limitations

- One dataset (PACS); 5 seeds for the main result, 3 for most ideas. The extra ideas differ by 0.2-0.4 points, at the limit of what we can detect.
- The fine-tuned model is not reproducible on GPU even with the same seed (section 5); the reported std includes this.
- ViT-L/14 needs about 4.5× the compute per image, so it is not comparable with the ViT-B/16 budget of Milestone 2.
- Temperature scaling on the training domains does not transfer to the unseen domain, and we did not find a calibration method that does.

## 9. How to run

All notebooks run on Google Colab. The time per run below is the one measured in the executed notebooks (`minutes` in the `RESULT` lines), on the GPU shown in their first output. Set `SESSION_BUDGET_MIN` (section 4), then Run all; section 1 asks for Google Drive access. No run is started that cannot finish within the budget, every finished run is saved at once to Drive, and runs already on Drive are skipped in the next session. The results sections read everything from Drive and can be run at any time.

| Notebook | Runs | Time per run (measured) | Saved to `MyDrive/DeepLearningProject/` |
|---|---|---|---|
| `M3_wiseft_clip.ipynb` | 12 | 9 min (A100) | `M3_backup/` |
| `M3_extensions_clip.ipynb` (`RUN` selects E23, E25) | 36 + 3 | E25: 8 min (A100) | `M3x_backup/` |
| `M3_improve_E26_prompts.ipynb` | 12 | 25 min (L4) | `M3i_backup/` |
| `M3_improve_E27_vitl14.ipynb` (needs an A100 or L4; stops on smaller GPUs) | zero-shot + 12 | 28 min (A100) | `M3i_backup/` |
| `M3_improve_E28_gentle_ft.ipynb` | 12 | 26 min (L4) | `M3i_backup/` |
| `M3_improve_E29_weight_avg.ipynb` | 12 | 32 min (L4) | `M3i_backup/` |
| `M3_confirm_E30_seeds34.ipynb` (E21 and E29 on seeds 3, 4) | 16 | 33 min (L4, an E29 run) | `M3c_backup/` |
| `M3_improve_E31_coral.ipynb` (reads E21 seeds 3, 4 from `M3c_backup/`) | 40 | 25 min (L4) | `M3i_backup/` |
| `M3_error_examples.ipynb` (no training) | none | | gallery in `M3x_backup/figures/`, copied to `figures/` |

The extensions and improvement notebooks read E21 from `M3_backup/`.
