# Model experiments

Written before the runs. Results are filled in afterwards and failed ideas stay in the table.

**Data.** `splits/v2.json`: training tiles that touch no held-out tile, 60 validation tiles (20 per
city, New York included). The final test (150 tiles) is not looked at until the end.

**Scale.** The GAMUS paper gives 0.33 m per pixel for these files. That is wrong: they are 0.25 m
(city areas and tennis courts, see `src/gamus_dataset.py`). All runs use 0.25 m.

**Judge.** RMSE in metres on the 60 validation tiles at their full 0.25 m resolution. Two runs are
compared tile by tile: whole tiles are redrawn 2,000 times and the range that holds 95% of the
differences is reported. We assumed that the same network trained twice can
differ by about 0.2 m. That has not been measured, because no run was repeated with another seed yet.

**Screening runs.** 1,500 steps of 8 crops, 252 or 256 pixels of 0.5 m, seed 0, 319 training tiles
(106 or 107 per city). Short on purpose: they rank ideas, and are not the final scores.

| Run | Change | Hypothesis | Kept if |
|---|---|---|---|
| S0 | small U-Net from scratch, new data and scale | shows what a new recipe alone gives | reference |
| S1 | ResNet-34 U-Net, pretrained on ordinary photos | knowing edges and textures helps | RMSE at least 10% below S0 |
| S2 | Depth Anything V2 Small, pretrained on depth | knowing depth helps more | RMSE below S1 |
| S4 | the best of these, plus Swiss scenes | helps hills, forest and countryside | lower RMSE on Swiss validation, GAMUS worse by less than 0.1 m |
| S5 | the best so far, with a wide Huber loss (10 m, not 1 m) | RMSE rewards the average, and a narrow loss gives the middle, which is low for tall things | lower RMSE on both validation sets |

S5 was planned before S4, as "S3". It was moved back and joined with the Swiss scenes when S2 turned out to miss
tall trees by 17 m: scenes with such trees promised more than another loss.

An inconclusive change is not kept. Two more ideas, a slope term in the loss and drawing tall places
more often, were cut after review: their expected effect is smaller than this validation can show.

After that, the winner is trained on all tiles. **This final run has not been made yet.** The final
test stays closed until the model is chosen. Its rules are below, under "The final test".

## Cluster runs, planned

Written on 26 December 2026, before any of them. Only C0 has been made since. About 10 hours on one A40.

**Data.** All allowed GAMUS tiles, all Swiss training scenes with 300 new ones, satellite photos of three
cities, and GeoNRW ([DATA.md](DATA.md)). Every source is drawn equally often within its group: American
aerial, Swiss, satellite, German.

**Judge.** Five RMSE values against laser, and their plain average decides: the surface on the Swiss
validation scenes for urban, sparse, hilly and forest, and the height above ground on 60 satellite photos
of Atlanta. The 60 GAMUS tiles and the 20 German ones are reported, and guard against harm.

| Run | Question | Rule |
|---|---|---|
| C0 | How fast are the networks, and which picture and batch size fits? | sets the steps, so that every run below takes the same time |
| C1 to C4 | Small, V1 Base, DA3 Base or DA3 Mono-Large? Same data, 40 minutes each | the lowest average goes on. A larger network must be at least 3% better than the next smaller one, because it is slower for the user |
| C5 | The winner with 64 height steps, ground/building/tree, lean and sharpness, against the winner without | kept if the average is lower and no landscape is more than 0.2 m worse |
| C6 to C9 | The best two again, with two more random starts each | gives the difference that chance alone makes. If the two are closer than that, the smaller or simpler one is taken |
| C10 | Final model, all data, about 2.5 hours | no choice left |
| C11 | Spread output, everything else frozen | the heights cannot change. Checked on validation: about 63% of the errors should be smaller than the stated spread |

**C0, measured on 26 December 2026.** One A40, photos of 518 pixels, 16 at a time, reading from disk included, without
Philadelphia, which was not converted yet. All four networks fit. Steps for 40 minutes:

| Run | Network | Parameters | Steps a minute | Steps |
|---|---|---|---|---|
| C1 | Depth Anything V2 Small | 24.7 million | 145 | 5,800 |
| C2 | Depth Anything V1 Base | 97.2 million | 94 | 3,760 |
| C3 | Depth Anything 3 Base | 98.3 million | 71 | 2,840 |
| C4 | Depth Anything 3 Mono-Large | 334.1 million | 47 | 1,880 |

Each speed was measured once, over 200 steps, on a shared disk. An earlier measurement of Small that included the
start of the program gave 160, so expect errors of about 10%.

"The best two" means, set before any run: the one chosen after C5 (with the extras if they are kept) and, of C1 to
C4 without that one, the one with the lowest average. So if the extras are kept, the second may be the same network
without them. `cluster/next_runs.py` applies these rules and `cluster/compare.sh` sends the runs, both tested.

Every run gives the same time and not the same number of steps, since time is what is limited. So a small network
gets more steps. The steps come from speeds measured on one kind of GPU. After that a run may use whichever kind is
free, since the steps are fixed and not the time. If C6 to C9 show that chance is larger than the 3% of the first rule, that rule is worthless
and the text will say so.

**The strips in Philadelphia, decided on 27 December 2026, before the first of these runs had started.** Looking at
the tiles showed strips of invented heights ([DATA.md](DATA.md)). C1 to C9 use them as they are: all runs see the same
tiles, so the comparison stays fair, and they were sent already. C10, the final model, is trained with
`--strips splits/bad_strips.txt`, which counts the strips as not measured. This is repair of data and not a choice
by score. Nobody will know how much it brings, because no run compares it.

**C1 to C4, finished on 27 December 2026.** RMSE in metres. They took 10 to 12 minutes each instead of 40, because the
machines were faster than when C0 measured them. The steps are the planned ones.

| Run | Network | Urban | Sparse | Hilly | Forest | Atlanta | Average | GAMUS | German |
|---|---|---|---|---|---|---|---|---|---|
| C1 | Depth Anything V2 Small | 7.78 | 2.10 | 6.71 | 7.45 | 11.54 | 7.12 | 4.17 | 3.15 |
| C2 | Depth Anything V1 Base | 7.72 | 2.08 | 6.58 | 7.33 | 10.88 | 6.92 | 4.20 | 3.17 |
| C3 | Depth Anything 3 Base | 8.15 | 2.22 | 6.81 | 7.57 | 12.41 | 7.43 | 4.83 | 3.42 |
| C4 | Depth Anything 3 Mono-Large | 9.68 | 2.81 | 8.57 | 8.48 | 16.08 | 9.12 | 8.74 | 5.30 |

- **By the rule C1 goes on.** C2 is lower in all five, but by 2.8% on average, and 3% was asked for.
- **C4 is not a result, it is a failed run.** It answers 0 m everywhere. Repeated with a look inside: when the learning
  rate reaches its highest value, the last layer jumps to about -270, where it gives exactly 0 and passes nothing back, so
  nothing can be learned any more. That was after 140 steps. With a rate of 1e-4 instead of 5e-4 for the new layers, all
  else equal, the same steps go well. Training now stops with a message when 50 steps in a row change nothing.

**C4b, decided before it was sent:** C4 again with `--lr 1e-4`, nothing else changed. It takes the place of C4 in the
rule. To go on it must be at least 3% better than C1, so 6.90 or lower. In that case C5 to C9 are made again with it.
The other three keep their rate, though a lower one might help them too. Nobody has tested that.

**C5, finished on 27 December 2026.** C1 with the four extras (height steps, ground/building/tree, lean, sharpness):

| Run | Urban | Sparse | Hilly | Forest | Atlanta | Average | GAMUS | German |
|---|---|---|---|---|---|---|---|---|
| C1 | 7.78 | 2.10 | 6.71 | 7.45 | 11.54 | 7.12 | 4.17 | 3.15 |
| C5 | 7.68 | 2.07 | 6.65 | 7.44 | 11.34 | 7.04 | 4.05 | 3.14 |

- **By the rule the extras are kept.** The gain is 1.1%, which may be chance. C6 to C9 measure how large chance is.
- They do not cure the low guesses for tall things: 5.4 m too low from 20 m up on the Swiss scenes, C1 5.3 m.
- C6 and C7 are C5 with two other random starts, C8 and C9 are C2 with two other random starts.

**C4b, finished on 27 December 2026.** The largest network with the lower learning rate:

| Run | Urban | Sparse | Hilly | Forest | Atlanta | Average | GAMUS | German |
|---|---|---|---|---|---|---|---|---|
| C1 | 7.78 | 2.10 | 6.71 | 7.45 | 11.54 | 7.12 | 4.17 | 3.15 |
| C4b | 7.54 | 2.02 | 6.51 | 7.34 | 10.64 | 6.81 | 4.27 | 3.07 |

- **By the rule C4b goes on:** 6.81 is below the 6.90 written down before, 4.4% better than C1. It is only 1.6% better than
  C2, and it is the only network whose learning rate was adjusted after a look at it.
- Things of 20 m and taller are 5.8 m too low on the Swiss scenes. The larger network does not cure that either.
- It is slower for the user: 334 million parameters instead of 25 million, a file of 671 MB instead of 50 MB.

**What follows, decided before it was sent.** C5b is C4b with the four extras, kept by the rule of C5. C4b1 and C4b2 are C4b
with random starts 1 and 2, needed whether the extras are kept or not. If they are kept, C5b is made twice more as well, and
C4b is the second of the best two. If not, C2 is the second, and C8 and C9 are its repeats. C6 and C7 run to their
end and show what chance does to the small network.

**C5b to C9, finished on 27 December 2026.** Same columns as above, the numbers in brackets are the random starts:

| Run | Urban | Sparse | Hilly | Forest | Atlanta | Average | GAMUS | German |
|---|---|---|---|---|---|---|---|---|
| C4b (0) | 7.54 | 2.02 | 6.51 | 7.34 | 10.64 | 6.81 | 4.27 | 3.07 |
| C4b1 (1) | 7.50 | 2.01 | 6.46 | 7.32 | 10.36 | 6.73 | 4.25 | 2.99 |
| C5b (0), with extras | 7.47 | 2.02 | 6.53 | 7.42 | 10.19 | 6.72 | 4.21 | 3.02 |
| C5 (0), small with extras | 7.68 | 2.07 | 6.65 | 7.44 | 11.34 | 7.04 | 4.05 | 3.14 |
| C6 (1) | 7.72 | 2.07 | 6.69 | 7.41 | 10.90 | 6.96 | 4.11 | 3.11 |
| C7 (2) | 7.67 | 2.08 | 6.64 | 7.39 | 11.13 | 6.98 | 4.20 | 3.14 |
| C2 (0), V1 Base | 7.72 | 2.08 | 6.58 | 7.33 | 10.88 | 6.92 | 4.20 | 3.17 |
| C8 (1) | 7.67 | 2.09 | 6.67 | 7.37 | 10.75 | 6.91 | 4.19 | 3.12 |
| C9 (2), failed | 9.68 | 2.81 | 8.57 | 8.48 | 16.08 | 9.12 | 8.74 | 5.30 |

- **C9 died like C4:** 0 m everywhere, with the very same scores. It is the medium network, which had gone well twice. So the
  learning rate of 5e-4 is a risk for others too, and not only for the widest network as the text on C4 suggests. C9 is
  counted as a failed run and not as chance. It is not repeated, because V1 Base is no longer one of the best two.
- **Chance alone moves the average by about 0.08 m** (C5 to C7: 0.08, C4b and C4b1: 0.08, C2 and C8: 0.01). The lead of the
  largest network over the small one is larger than that. The gain of the extras in C5b is about
  as large as chance: 0.08 against C4b, 0.04 against the mean of C4b and C4b1.
- By the rule of C5 the extras are kept for now: the average is lower and nothing is more than 0.2 m worse.

**What follows, decided before it was sent.** C5b1 and C5b2 are C5b with random starts 1 and 2. Then C4b and C5b have three
runs each. If their means are closer than chance, the simpler one, C4b without extras, is taken for C10. Whatever is
taken, C10 uses `--lr 1e-4`.

**C4b2, C5b1 and C5b2, finished on 31 December 2026.** The cluster had started no jobs for days. Two tries on Kaggle in
between ended without any result.

| Run | Urban | Sparse | Hilly | Forest | Atlanta | Average | GAMUS | German |
|---|---|---|---|---|---|---|---|---|
| C4b2 (2) | 7.54 | 2.02 | 6.48 | 7.31 | 10.27 | 6.72 | 4.22 | 3.21 |
| C5b1 (1), with extras | 7.42 | 2.02 | 6.52 | 7.35 | 10.37 | 6.74 | 4.21 | 2.96 |
| C5b2 (2), with extras | 7.40 | 2.00 | 6.47 | 7.35 | 9.43 | 6.53 | 4.22 | 3.04 |
| Mean of three without extras | 7.53 | 2.02 | 6.48 | 7.32 | 10.42 | 6.75 | 4.25 | 3.09 |
| Mean of three with extras | 7.43 | 2.02 | 6.50 | 7.37 | 10.00 | 6.66 | 4.21 | 3.01 |

- **By the rule it is a tie.** The means differ by 0.09 m, chance by up to 0.21 m (`better_than_chance` in `scripts/judge.py`).
  So the simpler network, without extras, is taken for C10. Chance is larger than the 0.08 m stated above.
- 0.21 m is 3% of the average, as much as the first rule asks of a larger network. So a single run each could not have
  told the networks apart safely. The three large runs without extras (6.72 to 6.81) are all better than the small one (7.12).
- What the rule did not think of: only the network with extras tells ground, buildings and trees apart, and only it notices
  a photo taken from the side.

**C10, decided before it was sent.** 7,050 steps: the 2.5 hours planned above, at the speed that set the 1,880 steps for 40
minutes. `--lr 1e-4`, `--strips splits/bad_strips.txt`, random start 0, all training tiles. It is made twice, without extras (C10) and
with them (C10x). **Which of the two is final is not chosen by their scores.** It is C10 by the rule, unless Shourya wants the two
functions. The other one never sees the final test.

**Decided by Shourya on 31 December 2026, before any score of C10 or C10x was seen: C10x, with extras, is final.** This departs
from the rule above, which would have taken C10. The reason is the two functions, not accuracy: by the rule the two are equal.

**C10 and C10x, finished on 31 December 2026.** The choice of C10x was already committed (3d38b9e). Validation, RMSE in metres:

| Run | Urban | Sparse | Hilly | Forest | Atlanta | Average | GAMUS | German |
|---|---|---|---|---|---|---|---|---|
| C10, without extras | 7.25 | 1.96 | 6.39 | 7.20 | 9.51 | 6.46 | 3.75 | 2.87 |
| **C10x, with extras: final** | 7.24 | 1.94 | 6.39 | 7.18 | 9.27 | **6.40** | 3.67 | 2.84 |

- One run each, so the 0.06 m between them says nothing. No loss through the extras was measured, which is not proof that there is none.
- Both are about 0.3 m better than the mean of their three short runs (6.75 and 6.66 m), and chance is up to 0.21 m. Two things changed at
  once: almost four times the steps, and the strips of invented heights in Philadelphia left out. **How much each of them helped is not known.**
- These validation places were used for many decisions, so 6.40 m is probably too good. Only the final test is a fair number.

**C11** goes on from C10x with 2,000 steps for the spread alone. Checked with `scripts/evaluate_spread.py`.

**How the open settings are decided, written before C10x was tried with any of them.** With C5b these trials were already seen,
so the rule is not blind. Validation and open places only.

- *Joining and mirrored looks:* the program stays as it is, unless another way lowers the Swiss average by at least 0.05 m and is
  worse by more than 0.02 m nowhere: not in a landscape, not on ground or raised pieces in Imphal or near Kochi. On open
  ground its steady error may not be more than 0.02 m farther from zero either.
- *Coarsest pixel:* 10 m stays if the photo still helps there on the 12 Swiss scenes, otherwise the largest size at which it does.
- *Leaning photos:* scored as they are, not put upright, because the laser is compared pixel by pixel with the photo as it was taken.

**Settings, decided on 31 December 2026 by the rule above. Nothing changes.** RMSE in metres with C10x, average of the four Swiss landscapes:

| | Swiss | Urban | Sparse | Hilly | Forest | Open ground, steady error | Imphal: ground, raised | Kochi: ground, raised |
|---|---|---|---|---|---|---|---|---|
| Elevation model alone | 7.22 | 9.29 | 2.74 | 8.55 | 8.30 | +3.29 | 0.70, 3.30 | 2.07, 7.09 |
| **As it is** | 5.48 | 6.63 | 1.88 | 6.36 | 7.03 | +0.23 | 1.02, 2.64 | 2.00, 6.38 |
| Take away 0.9 of the average | 5.38 | 6.47 | 1.84 | 6.46 | 6.75 | +0.65 | 1.03, 2.73 | 2.06, 6.66 |
| Mirrored looks | 5.45 | 6.56 | 1.87 | 6.35 | 7.01 | +0.22 | 1.03, 2.64 | 2.00, 6.41 |

- Taking away 0.9 fails in the hills, on open ground and in India. Mirrored looks gain 0.03 m, and 0.05 was asked for. None of the
  other 19 ways passes either.
- The photo still helps at 10 m pixels (5.22 against 6.00 m, all 12 scenes), so 10 m stays. Leaning photos are scored as they are.
- On open ground in Imphal the elevation model alone is still better, by 0.32 m. Near Kochi the two
  are 0.07 m apart. That is a tie.
- C10x minus the elevation model alone, with the range that holds 95% of the redraws (`india_range.py`). Open ground: Kochi -0.07 m (-0.21 to +0.08),
  Imphal +0.32 m (+0.18 to +0.47). Raised things: Kochi -0.71 m (-1.47 to -0.18), Imphal -0.66 m (-1.21 to -0.10). Kochi redraws whole squares.
  Imphal is one place, so its range is rough. Raised pieces are few: 60 and 41.
- **This rule could never have helped India alone**, because it asks for a gain in Switzerland first. Seen afterwards: taking 2 m off all
  heights gives 0.87 m on open ground in Imphal and 1.91 m near Kochi, but 0.14 m more error in Swiss towns. Nothing was changed after
  seeing this. For flat open ground in India the elevation model alone can be the better choice.

**C11, first try: the stated spread is wrong.** 52% of the errors are smaller than it, and about 63% was expected. 66% without
Atlanta, 44% in Atlanta, which is two thirds of the pixels and which no training tile shows. Worse, it does not rank the errors: where
it says 1 to 4 m the mean error is about 6 m, where it says 4 to 8 m it is 3.5 m. This holds in Switzerland and the other cities too.
The heights are those of C10x to the last bit.

**C11b, written before it was sent.** The guess: one new layer had only 2,000 steps at a low rate and had not settled. So the same with 6,000
steps and `--lr 5e-3`. Measure: for each step of the spread, how far the share of errors inside is from 63%, averaged over the pixels. C11 has 23
points. The lower one is taken. If neither gets the order of the steps right, that is written into the program and the documents.

**C11b, finished on 31 December 2026: taken, with limits.** 19.3 points against 23.2, and the order is right now:

| Stated spread | Pixels | Errors inside, C11b | Mean error, C11b | Mean error, C11 |
|---|---|---|---|---|
| under 0.5 m | 28% | 89% | 0.4 m | 0.5 m |
| 0.5 to 1 m | 11% | 72% | 1.4 m | 2.1 m |
| 1 to 2 m | 14% | 54% | 2.7 m | 6.0 m |
| 2 to 4 m | 27% | 43% | 4.9 m | 6.6 m |
| 4 to 8 m | 19% | 42% | 8.0 m | 3.5 m |
| 8 m and more | 0.4% | 31% | 35 m | 1.2 m |

- 60% of all errors are inside, close to the 63% that would be right. **But that is two mistakes that cancel:** 53% in Atlanta, which it had
  never seen (too sure), and 75% in the other places (too careful; the first try had 66% there).
- Large errors are larger than it says. Where it says about 5 m the mean error is 8 m.
- So it shows *where* to be careful, and is no guarantee for a number. The measure above did not look at the order, which was the main fault of
  C11. That was a gap in the rule. Here both agree.
- The heights are those of C10x to the last bit.

### Median error, LE90 and shares within 1, 2 and 5 m

**Written on 1 January 2027, before they were calculated.** RMSE is ruled by a few tall things, so these say what a usual pixel is like.
`scripts/evaluate_limits.py` gives them for version 2.0 on the validation places: the 12 Swiss scenes (surface against laser, next to the elevation model
alone) and the American and German tiles (height above ground). They only describe the published network and decide nothing. The validation places were used
for many decisions, so the numbers are probably a little too good. The final test is not repeated for them.

**Result, 1 January 2027** (ranges in `experiments/scores/limits/`):

| 12 Swiss scenes, surface against laser | Median error | LE90 | Within 1 m | Within 2 m | Within 5 m |
|---|---|---|---|---|---|
| Elevation model alone | 2.66 m | 11.93 m | 35% | 44% | 65% |
| **Version 2.0** | **1.90 m** | **8.35 m** | 36% | **51%** | **78%** |
| Urban: alone / version 2.0 | 4.65 / 2.27 | 11.93 / 7.46 | 10 / 24% | 19 / 45% | 53 / 80% |
| Sparse: alone / version 2.0 | 0.31 / 0.37 | 3.10 / 2.20 | 79 / 78% | 86 / 89% | 93 / 97% |
| Hilly: alone / version 2.0 | 2.44 / 2.52 | 14.89 / 9.71 | 34 / 25% | 47 / 43% | 63 / 73% |
| Forest: alone / version 2.0 | 5.21 / 3.83 | 13.51 / 11.22 | 16 / 15% | 24 / 29% | 48 / 61% |

- The gain is largest in towns. **On hills and open land a usual pixel does not get better:** there the median is no better, and on hills fewer pixels lie within
  1 and 2 m. What gets better there are the large errors.
- Height above ground, 152 tiles: median 1.26 m, LE90 9.60 m, 47% within 1 m, 58% within 2 m, 76% within 5 m. Atlanta, a city that was never seen:
  1.80 m, 10.89 m, 41%, 52%, 71%.

### How good could this get with a perfect network?

**A look on 1 January 2027, 12 Swiss validation scenes, no network involved** (`limit_of_joining.py`, `limit_of_joining_2.py` in `project/experiments/scripts/`).
The true height above ground takes the place of the network. RMSE in metres:

| | All | Urban | Sparse | Hilly | Forest |
|---|---|---|---|---|---|
| Against laser: elevation model alone | 7.85 | 9.68 | 2.81 | 8.57 | 8.48 |
| Against laser: version 2.0 | 6.09 | 7.24 | 1.94 | 6.39 | 7.18 |
| Against laser: perfect network, joined as now | **3.99** | 4.04 | 1.10 | 4.86 | 4.75 |
| Against laser: perfect, but nothing taller than 20 m | 5.06 | 6.56 | 1.17 | 5.44 | 5.34 |
| Against SRTM: elevation model alone | 4.28 | 3.34 | 2.30 | 5.28 | 5.37 |
| Against SRTM: perfect network, joined as now | 6.39 | 6.02 | 2.89 | 8.12 | 7.23 |

- **About 4 m is the floor of this method.** In squared error, 43% of what version 2.0 still has wrong comes from the elevation model, which no training changes.
- **Against SRTM even a perfect network loses** to the elevation model alone. Our larger distance there is no fault of the network: SRTM shows no single buildings.
- Smoothing the guessed ground first does not help: over 30 m it gains 0.4 m in towns and loses 0.6 m on hills (3.99 in all), over 60 m it is worse (5.59).
- In the French final test, things of 20 m and taller are 10% of the pixels and make 73% of the squared error of the heights above ground.

### Which height file is safest when we do not know the reference?

**A look on 1 January 2027** (`reference_choice.py`). ISRO's statement names "LiDAR/reference data", its answers name "absolute DSM such as SRTM or
Copernicus". How it compares, pixel by pixel or cell by cell, is not said. RMSE in metres, mean of the 12 Swiss validation scenes, network of version 2.0 (C10x):

| Height file | Laser, pixels | SRTM, pixels | SRTM, cells | Copernicus, pixels | Copernicus, cells |
|---|---|---|---|---|---|
| Large shapes only | 7.22 | **4.07** | **3.97** | **0.00** | **0.50** |
| Buildings and trees at half height | 5.90 | 5.15 | 4.55 | 2.47 | 1.30 |
| Buildings and trees, as now | **5.48** | 6.98 | 5.44 | 4.95 | 2.65 |
| Buildings and trees, averages of the cells kept | 6.16 | 5.71 | **3.97** | 3.87 | **0.50** |
| Perfect network, joined as now | 3.51 | 8.30 | 5.88 | 6.55 | 3.22 |

- With the averages kept, the file shows every building, is closer to laser than the elevation model (6.16 against 7.22) and loses nothing cell by cell. Its price is 0.68 m against laser.
- **It is not the best compromise everywhere.** Half height is better against laser and in both comparisons by pixel, and worse by cell. But then every building is half as tall as we believe it is, which is wrong in the scene and for anyone who measures a building.
- Pixel by pixel against a coarse model, every file with buildings loses, a perfect one most of all.
- "Large shapes only" is Copernicus itself, so its 0.00 is no achievement.
- We had dropped keeping the averages because it was not better than the better of the two files. It is worth having only where the reference is coarse and compared by cell.
- The earlier network C5 gives the same order (`reference_choice_C5.json`).
- Not decided, and not part of the program. These 12 scenes are validation scenes, so a choice made on them needs a check on others.

### D1 and D2: longer training, for a later version

**Written on 1 January 2027, before either was sent.** Version 2.0 is published and stays as it is. These runs look for a better network for a
later version. The final test has been seen by now, so it cannot choose between them, and a new version needs new test places for a fair number.

| Run | What is different from C10x | Why |
|---|---|---|
| D1 | 28,200 steps, four times as many | C10x still got better at its last checks. That is a hint only, since the falling learning rate also makes the end look good |
| D2 | as D1, and `--tall 0.3`: for 3 of 10 crops a few places are compared and the one with the tallest things is taken | things of 20 m and taller are far too low in every test |

- **D1 is better** than C10x if the average of the five validation errors (6.40 m) falls by more than chance (0.21 m) and no landscape gets
  more than 0.2 m worse. A smaller gain is reported as a tie.
- **D2 is better** than D1 if things of 20 m and taller on the Swiss scenes are at least 1 m less too low, and the average is not more than 0.21 m worse.
- One run each. A winner is repeated with another random start before anything is built on it. Validation places only.

**D1, finished on 1 January 2027 (job 6782): a tie by the rule.** Average 6.27 m, C10x 6.40 m. 0.13 m is less than chance (0.21 m). Urban 7.24, sparse 1.91,
hilly 6.25, forest 7.01, Atlanta 8.91, American tiles 3.44 (C10x 3.67), German ones 2.59 (2.84). No part got worse, so longer training does no harm, but one
run does not prove a gain.

**D2, finished on 1 January 2027 (job 6787): not accepted by the rule.** Things of 20 m and taller on the Swiss scenes are 2.90 m too low, D1 3.74 m,
C10x 4.57 m. The gain on D1 is 0.84 m (95% range 0.65 to 1.06) and 1 m was asked. The average is 6.21 m (D1 6.27), so that part of the rule is met.

- **Lower things pay for it:** 10 to 20 m high, D2 is 1.2 m too tall (D1 0.4), 3 to 10 m high 1.9 m too tall (D1 1.5). Part of the gain is that everything is guessed taller.
- The RMSE of things of 20 m and taller falls from 9.69 to 9.30 m. In Atlanta they are still 14.2 m too low (D1 15.1, C10x 15.5).
- Against C10x the average is 0.19 m better, which is less than chance (0.21 m).
- So neither four times as many steps nor picking tall places solves tall buildings. Next to try: many more training photos with towers than the few we have.

### New Delhi: how good is version 2.0 on buildings there?

**Written on 1 January 2027, before any network has seen these photos.** DFC2023 has 131 satellite photos of New Delhi with building heights
([what they are](DATA.md#dfc2023-buildings-in-new-delhi)). No network of ours has learned from them, so they are new to version 2.0.

- **Blocks:** 59 photos in the south and at the airport (later for training), 36 in the middle (validation), 36 in the north (**closed**, scored once,
  when a network that learned from this set is compared with version 2.0). The blocks touch and do not overlap.
- **Scored:** only the inside of buildings. Everything else has no known height.
- **Run:** `scripts.evaluate` on both open parts, with version 1, S4 and version 2.0.
- **Version 2.0 is of use there** if its RMSE on the 36 validation photos is below that of the simplest guess, "every building has the average height of
  the buildings in the 59 others", and the 95% range of the difference stays below zero. Otherwise it is not.
- **What we expect:** too low on buildings of 20 m and more, as everywhere.
- **Limits:** the heights come from pairs of satellite photos and not from laser, with cells of about 2 m. All photos show a few square kilometres in the
  south-west of the city.

**Result, 1 January 2027: version 2.0 is not of use there.** RMSE in metres, inside of buildings only (`experiments/scores/new_delhi/`):

| | 36 validation photos | too low by | 59 other photos | too low by |
|---|---|---|---|---|
| Every building the average height of the 59 | 9.63 | 1.1 | 9.05 | 0.0 |
| Version 1 | 20.99 | 18.6 | 19.55 | 17.4 |
| S4 | 16.47 | 14.0 | 14.27 | 11.5 |
| **Version 2.0** | **15.49** | **12.9** | **13.38** | **11.4** |

- It is 5.86 m worse than the simplest guess (95% range 4.83 to 6.81). That guess knows how tall the quarter's buildings are on average, which no user
  has. But a network that is of use should still be closer.
- The buildings are 19 m tall on average, and it gives them about 7 m. Those of 20 m and taller are 23 m too low, nearly twice as much as in France.
- It is better than S4 (by 0.97 m, range 0.28 to 1.70), and it partly knows which buildings are taller: correlation 0.45 and 0.63. So the order is
  partly right and the size is wrong.
- Not known: how much of this is due to the heights from satellite pairs.

### D3: version 2.0 with buildings of New Delhi and nine other cities

**Written on 1 January 2027, before it was sent.** D3 is trained as C10x was, with the photos of DFC2023 added: New Delhi (59 photos) is drawn as
often as one American city, the nine other cities together twice as often. 8,800 steps instead of 7,050, so that all other photos are seen as often as before.

- **D3 is better in New Delhi** if on the 36 validation photos its RMSE is below that of version 2.0 and also below the simplest guess (9.63 m), with the
  95% range of both differences below zero.
- **It may not get worse elsewhere:** the average of the five validation errors (6.40 m) may rise by 0.21 m at most, and no landscape by more than 0.2 m.
- **It may not lift the ground:** nothing between the buildings has a known height, so a network could learn to lift everything. The mean height
  that it gives 5 m and more away from buildings may be at most 1 m above that of version 2.0 (`experiments/scripts/delhi_outside.py`).
- Only if all three hold, both are scored once on the 36 closed photos. That is the number to report.
- One run. A winner is repeated with another random start before anything is built on it. Version 2.0 stays as it is.

**Result, 1 January 2027 (job 6885): D3 is not accepted. It learns the buildings and lifts the streets.**

| Rule | Version 2.0 | D3 | |
|---|---|---|---|
| Buildings in New Delhi, 36 validation photos, RMSE | 15.49 m, 12.9 m too low | **5.38 m**, 2.5 m too low | passed: 10.11 m better (range 8.05 to 12.04), and 4.25 m better than one guess for all (3.04 to 5.44) |
| Average of the five validation errors | 6.40 m | 6.41 m | passed, no landscape more than 0.02 m worse |
| Mean height 5 m and more away from buildings | 1.32 m | 4.12 m | **failed:** 2.80 m more, 1 m was allowed |

- Where version 2.0 sees flat ground (below 0.5 m), D3 gives 3.3 m on average. Close to buildings their height runs out into the street. Trees and
  sharp edges that version 2.0 shows are gone. Without the third rule this would have looked like a success.
- The reason is the data: nothing between the buildings has a height there, so nothing held the network down.
- The 36 closed photos were not touched.

### D4: as D3, with the heights of version 2.0 between the buildings

**Written on 1 January 2027, before it was sent.** The only change from D3: in the photos of DFC2023, version 2.0 tells the heights between the buildings
(`dfc_to_tiles --between`). Those are no measurements. They keep what the network could see already, while the buildings get their given heights.
A strip of 1 m on both sides of each building's edge stays unknown.

- The same three rules as for D3, with the same limits. Only if all three hold, D4 and version 2.0 are scored once on the 36 closed photos.
- The third rule now says less: D4 was taught to agree with version 2.0 there, so passing shows that nothing is lifted any more, not that the heights
  between the buildings are right. Laser points from space would have to show that.
- The validation photos lie next to the training photos, in the same quarter and the same satellite picture. So a good result says
  "this part of New Delhi", not "India".

**Result on the open photos, 1 January 2027 (job 7079): D4 passes all three rules.**

| Rule | Version 2.0 | D4 | |
|---|---|---|---|
| Buildings in New Delhi, 36 validation photos, RMSE | 15.49 m, 12.9 m too low | **6.23 m**, 2.0 m too low | passed: 9.26 m better (range 7.32 to 11.13), and 3.40 m better than one guess for all (2.26 to 4.51) |
| Average of the five validation errors | 6.40 m | 6.41 m | passed, no landscape more than 0.05 m worse |
| Mean height 5 m and more away from buildings | 1.32 m | 1.40 m | passed: 0.08 m more, 1 m was allowed |

**Fixed before the closed photos are opened (1 January 2027, 22:00).** `experiments/scripts/delhi_closed.sbatch` scores version 2.0 and D4 once on the 36 closed photos.

- **D4 is confirmed** if its RMSE on buildings is below that of version 2.0 and below one guess for all buildings (the average of the 59 training photos),
  with the 95% range of both differences below zero, and its mean height away from buildings is at most 1 m above that of version 2.0.
- Otherwise D4 is not confirmed, and the numbers are reported all the same. Nothing is changed and scored again on these photos.
- Independent of that, D4 is repeated with another random start (D4b), judged by the three rules on the open photos.

**Result on the 36 closed photos, scored once on 1 January 2027 (job 7607): D4 is confirmed.**

| On the 36 closed photos | Version 2.0 | One guess for all | D4 |
|---|---|---|---|
| Buildings, RMSE | 12.93 m (11.88 to 14.07) | 7.61 m (6.91 to 8.33) | **5.05 m** (4.75 to 5.35) |
| Buildings, MAE | 11.27 m | 5.99 m | **3.49 m** |
| Buildings, steady error | 11.2 m too low | 0.1 m too low | **0.4 m too low** |
| Buildings of 20 m and taller, steady error | 18.5 m too low | 9.8 m too low | **3.1 m too low** |
| Mean height 5 m and more away from buildings | 1.93 m | | 2.10 m |

- D4 is 7.88 m better than version 2.0 (95% range 6.97 to 8.86) and 2.56 m better than one guess for all (2.03 to 3.13). Away from buildings it gives 0.17 m more, 1 m was allowed.
- **What it does not show:** the closed block lies next to the other two, in the same quarter and the same kind of satellite picture. The given heights come from pairs of satellite
  photos and not from laser. Only the inside of buildings is scored. So this is a result for this part of New Delhi, not for India.
- Buildings that are given as lower than 3 m are guessed 9.0 m too tall. They are few, and some of them may be errors in the given heights. Not looked into.
- Version 2.0 stays the published network until the repeat D4b is judged.

**D4b, the repeat with another random start, finished on 1 January 2027 (job 7609): it passes all three rules too.**

| Rule, open photos | Version 2.0 | D4 | D4b |
|---|---|---|---|
| Buildings in New Delhi, 36 validation photos, RMSE | 15.49 m | 6.23 m | **6.63 m**, 8.87 m better than version 2.0 (7.01 to 10.60), 3.00 m better than one guess for all (1.95 to 4.01) |
| Average of the five validation errors | 6.40 m | 6.41 m | **6.39 m**, no landscape worse by more than 0.01 m |
| Mean height 5 m and more away from buildings | 1.32 m | 1.40 m | **1.42 m** |

- So the gain is no luck of one start. The two starts differ by 0.40 m in New Delhi.
- D4b was not scored on the closed photos. They were for one scoring only. D4 is the one that was confirmed there, so D4 is the network to build on.
- D4 has no map of its own uncertainty yet (version 2.0 has one from C11b), and nothing is published.

### A first look at ISRO's own photos: Cartosat-2S over Bhubaneswar

**1 January 2027, job 7640** (`cartosat_parts.py`, `cartosat_look.py`). Four places of 1.2 km from ISRO's sample product of 16 May 2020, as grey photo (0.6 m), colour photo (1.6 m), and both
joined (0.6 m). **There are no true heights, so this is a look and no score.**

- Both networks find streets, blocks and single houses in the grey, the colour and the joined photo. Nothing breaks.
- D4 gives clearly taller buildings than version 2.0: in the dense city the tallest tenth starts at 8.8 m (version 2.0 5.9 m), at the edge of the forest one percent is above 14.7 m (7.4 m).
  That fits what was measured in New Delhi. Whether it is right here, nobody has measured.
- **Weakness 1, colours:** the raw numbers of ISRO's colours have different ranges. The program stretches all three together, so the photo turns green. With version 2.0 the
  place at the edge of the forest is then 1.8 m high on average, and 2.9 m with each colour stretched by itself. D4 hardly minds (3.2 and 3.4 m).
- **Weakness 2, windows:** the forest changes its height in square blocks. The network sees 259 m at once. A window with forest only shows no ground to compare with.

**Fixed before the test of both weaknesses is run (1 January 2027, 22:41),** on the 12 Swiss validation scenes against laser, heights above ground (`colours_and_windows.py`):

- **One stretch for each colour** replaces one stretch for all, for colour photos with more than 8 bits, if with both networks the RMSE is lower and no landscape is more than 0.2 m worse.
  The photos are turned into raw numbers with the ranges that the three colours have over Bhubaneswar.
- **Another window** (518 with 259 shared, 770 or 1036 with 252 shared) replaces 518 with 126 shared if with both networks the RMSE is lower, with the 95% range below zero, and no landscape is more
  than 0.2 m worse. If several pass, the one with the lowest average of both networks.
- These scenes have chosen other things before. What passes is checked on other places before it is called better.

**Result, 1 January 2027 (job 7673).** RMSE of the heights above ground in metres, mean of the 12 scenes, 95% range of the change in brackets:

| | Version 2.0 | D4 | |
|---|---|---|---|
| Photo as it is, window 518 with 126 shared | 5.44 | 5.39 | |
| Raw colours, one stretch for all | 5.54 | 5.43 | 0.9 and 0.6 m too low on average |
| Raw colours, **one stretch for each** | **5.43** (-0.25 to +0.08) | **5.38** (-0.19 to +0.09) | **passed:** lower with both, no landscape more than 0.05 m worse |
| Window 518 with 259 shared | 5.42 (-0.041 to +0.003) | 5.35 (-0.044 to -0.029) | **not passed:** the range of version 2.0 reaches above zero |
| Window 770 with 252 shared | 5.58 (+0.05 to +0.22) | 5.52 (+0.08 to +0.19) | worse |
| Window 1036 with 252 shared | 5.82 (+0.23 to +0.51) | 5.75 (+0.25 to +0.44) | worse |

- **Colours:** built into the program on 1 January 2027 (`src/photo.py`). The gain is small and within chance, mostly in hilly places (0.39 and 0.20 m). All photos scored before have
  8 bits and are read as before, so no earlier number changes.
- **Windows:** seeing more at once makes it worse, since the networks learned from smaller pieces. So the square blocks in large forests stay a known weakness. What may help:
  training with larger pieces, or with the elevation model as a second input.

### H1: D4 with towers of Hong Kong

**Written on 1 January 2027, before it was sent.** Our largest error is tall things. Things of 20 m and more in Atlanta, a city that no training tile shows, come out
15.5 m too low with version 2.0, 15.0 m with D4 and 14.8 m with D4b. The training has few of them. In Hong Kong they cover 15 to 30% of most sheets.

- **New tiles:** 36 laser sheets of 750 x 600 m from two districts of Kowloon (T11-NW-D and T11-NE-C), photos of January 2019, laser of winter 2019/20
  (`scripts/hongkong_to_tiles.py`). 48 sheets were made. Left out: nine whose towers lean by 0.08 m or more per metre of height (`hongkong_lean.py`), and three that are
  almost only sea. What was built or torn down between photo and laser is taught wrongly. It is not much, but it was not counted.
- **Everything else as in D4.** Hong Kong is drawn twice as often as one American city (`HK=2`), and 10,000 steps instead of 8,800 keep the other photos as often as before.
- **Two runs at once:** H1 with the random start of D4, H1b with that of D4b. Each is compared with its own partner.
- **Open test photos:** district T7-NW-C in the New Territories. **Closed:** district T11-SW-B on Hong Kong Island, across the harbour. Neither is in the training. The same rules
  decide which of their sheets count (lean below 0.08, at least 10% measured), before any network sees them. If fewer than five sheets of T7-NW-C
  have 1% of their area above 20 m, the two districts change places. Only the heights decide that.

H1 is taken if all three hold:

1. **Towers:** on the open district, the RMSE of things of 20 m and more is lower for both pairs, with the whole 95% range below zero, and by 10% or more on average.
2. **No harm elsewhere:** the average of the five validation errors is at most 0.21 m above that of its partner, and no landscape more than 0.2 m worse, for both pairs.
3. **New Delhi stays:** the RMSE of buildings on the 36 open photos, averaged over H1 and H1b, is at most 0.5 m above that of D4 and D4b (6.43 m).

Then H1, D4 and version 2.0 are scored **once** on the closed district. H1 is confirmed if its RMSE of all heights and of things of 20 m and more are both below those of D4, with
ranges below zero.

- "Better at tall buildings in new cities" may only be said if things of 20 m and more in Atlanta come out at least 1 m less too low in both pairs. Hong Kong alone does not show that.
- What could go wrong: the network learns "dense city means towers" and lifts ordinary streets elsewhere. Rules 2 and 3 watch for that.

**Rules 2 and 3, read on 2 January 2027.** Both hold, rule 3 only just.

| | D4 | H1 | D4b | H1b |
|---|---|---|---|---|
| Average of the five validation errors | 6.41 | 6.32 | 6.39 | 6.36 |
| Largest loss in one landscape (0.2 allowed) | | 0.06 (Atlanta) | | 0.04 (forest) |
| New Delhi, buildings on the 36 open photos | 6.23 | 6.66 | 6.63 | 7.08 |
| Atlanta, 20 m and taller: too low by | 15.0 | 14.9 | 14.8 | 14.8 |

New Delhi: 6.87 m on average, 6.93 m was the limit. H1b is clearly worse there than D4b: +0.45 m (+0.13 to +0.76). **Tall things in Atlanta did not get better**
(0.1 m, 1 m was asked), so "better at tall buildings in new cities" may not be said of H1, whatever Hong Kong shows.

**The test districts, changed on 2 January 2027 before any network saw them.** The heights of both were looked at, and the rule above for changing places was badly made.
Eight sheets of T7-NW-C have 1% of their area above 20 m, so by its letter the district stays the open one. But it is a wooded mountain: what is tall there is almost only trees, 99% of it
below 30 m. It cannot say anything about towers. T11-SW-B is the city. Therefore:

- **The rule as first written is still scored and reported**, on all 25 sheets of T7-NW-C.
- **Rule 1 is decided on T11-SW-B**, with the same limits. Nine sheets count: 11SW3B, 4B, 5A, 5B, 8D, 9A, 9C, 9D and 10D. Left out by the old limits: lean of 0.08 or more (4D, 5C, 8B, 10C,
  13B, 14A, 14B, 15A, 15B) and less than 10% measured (4A, 4C, 9B, 10A, 10B). In 3B and 9A, and in all of T7-NW-C, too little is tall to measure the lean.
- **The closed districts are new:** T11-SE-A (Hong Kong Island, east) and T7-SW-C (Tsuen Wan), chosen from the map before their heights were fetched. Same limits for their sheets.
- This was changed after rules 2 and 3 were known, which is why both versions are reported.

**Rule 1, scored on 2 January 2027 (job 10135). H1 is taken by the changed rule. By the rule as first written it would have failed.** RMSE in metres, 95% range of the change in brackets.

| | D4 | H1 | change | D4b | H1b | change |
|---|---|---|---|---|---|---|
| **City, T11-SW-B (9 sheets), 20 m and taller** | 52.8 | 42.8 | **-19%**, -10.0 (-12.5 to -7.3) | 53.4 | 44.9 | **-16%**, -8.4 (-10.1 to -6.0) |
| City, all heights | 26.0 | 21.7 | -4.3 (-5.2 to -3.2) | 26.2 | 22.6 | -3.6 (-4.5 to -2.5) |
| City, 10 to 20 m | 9.2 | 11.2 | +2.0 (+1.1 to +2.7) | 8.9 | 10.8 | +1.9 (+0.8 to +2.4) |
| City, 20 m and taller: too low by | 37.3 | 27.3 | | 38.9 | 29.3 | |
| **Wooded mountain, T7-NW-C (25 sheets), 20 m and taller** | 8.5 | 9.7 | **+14%**, +1.2 (+0.8 to +1.7) | 7.0 | 9.8 | **+39%**, +2.8 (+2.2 to +3.3) |
| Wooded mountain, all heights | 4.7 | 4.1 | -0.5 (-0.7 to -0.4) | 5.2 | 4.0 | -1.2 (-1.4 to -1.0) |

- Towers in an unseen part of a city that was trained are clearly better, and still 27 m too low on average (things of 20 m and more are 66 m tall there on average).
- It costs something: things of 10 to 20 m in the city get worse by 2 m, tall trees on the mountain by 1 to 3 m.
- It does not carry over to Atlanta or New Delhi, see above. So this is knowledge of Hong Kong, not of towers in general.
- Next: the one scoring on the closed districts, H1 against D4 and version 2.0, both districts together.

## The final test

Written on 26 December 2026, before the cluster runs and before any network has seen these files. **It was
run once on 31 December 2026,** see the results at the end of this chapter.

**The one main question.** On the 24 French scenes, is the surface of the final model closer to laser than the
elevation model alone (Copernicus, which is also its input)? Measured as RMSE over all pixels, with the range
that holds 95% of the redraws. The answer is yes only if the whole range of the difference lies on one side.

**What is scored.** The final model C10x (with the spread of C11b, which cannot change a height), S4 and version 1.
Until 31 December 2026 this said C10. The change was made before any score of either was seen.
Nothing else, and nothing is chosen afterwards.

| Files | Command, from the folder of the repository | What it answers |
|---|---|---|
| 24 French scenes: urban, sparse, hilly, forest | `python -m scripts.evaluate_scenes --split test --also-at 0.6 1 2.5 5 10 --out scores/scenes_test.json v1 S4 final` | the main question, each landscape, coarser photos, height above ground, agreement with SRTM |
| 6 Indian scenes in Chamoli | `python -m scripts.evaluate_india --out scores/india.json v1 S4 final` | mountains in India. The reference comes from stereo photos and is itself metres off, so this is no proof of accuracy |
| 150 GAMUS tiles: Washington, New York, Philadelphia | `python -m scripts.evaluate --split test --out scores/test.json v1 S4 final` | height above ground in American cities |

**Added on 26 December 2026, still before any network has seen the files: satellite photos of Kerala.** Four open
satellite photos (0.5 m, February to April 2018) are crossed by the lines of the laser satellite ICESat-2. They
are split by latitude. North of 9.877 degrees (Kochi, Aluva) is open and may be looked at. **South of it (Vembanad,
Kottayam) is closed** and scored once, with the others:

`python -m scripts.evaluate_laser_points --photos data/kerala/closed --points data/kerala/closed --out scores/kerala.json v1 S4 final`

The places are squares of 1 km on the UTM grid, chosen by the laser alone: at least 20 usable pieces of 10 m
(`src/laser_points.py`) from passes between October 2018 and March 2019, at most 5% without photo, at most 40
squares, evenly thinned. Squares under cloud and those that are mostly water, where every surface looks right,
are taken out by eye before thinning and before any network runs, and named. This is the only closed laser test in
India. It has few points, most of them on open ground, and heights of single roofs are only seen where a roof is large.

**Fixed on 27 December 2026, before any network has seen a closed square.** `splits/kerala.json` names the 40 closed
squares, the 40 open ones, and the 107 and 24 that were taken out because they are mostly water. No cloud lies over
land. The rule for usable pieces was changed after seeing scores on the open squares (see "Checks with laser in
India"). The closed squares were chosen with the new rule, the open ones with the first. No more changes to it.

**Rules**

1. Before the run, the SHA-256 checksums of the three model files, the commit of the code and the settings that
   were still open (how photo and elevation model are joined, from which pixel size on the photo adds nothing,
   and whether leaning photos are put upright) are
   written here and committed. They are decided on validation scenes only.
2. Each command runs once. Only a crash before any score is shown may be repeated, and that is reported.
3. Everything is published whatever the result: all rows, the worst scene too, and where the elevation model
   alone is better.
4. After the run the model does not change. If a mistake in the scoring is found later, both numbers are shown and
   the mistake is explained.
5. RMSE, MAE and correlation are given for each landscape. A median or "without bias" never stands alone.

**Protocol, written and pushed on 31 December 2026 before any network has seen a test file.**

| Name in the tables | File | SHA-256 |
|---|---|---|
| v1 | version 1 | `947d91341f22cd82aa4d304668a6e7e8b1185de03adb65e429ee8ab4a7f00484` |
| S4 | S4 | `aa4c8920ff336f0ce888a24d28117430128782a02b56f37eb110f8fffcb9271f` |
| final | C10x with the spread of C11b | `59ea64f8819a063d5b70dae56c42d43b2562eabb5f5c3d49533f8eebc2a248a9` |

- **Code:** commit 8243558. Later commits up to the run change documents only.
- **Settings:** those of the program. Surface = elevation model + heights - their average over 30 m. The photo is used up to pixels of 10 m.
  No mirrored looks. Leaning photos are scored as they are.
- **Commands:** the four above, with the folders of the cluster, in one job: `project/experiments/scripts/final_test.sbatch`, `MODE=test`. It checks
  the SHA-256 of the models and of all 624 files of the French, Indian and GAMUS tests first, and stops if one differs. The names of the 40 closed
  squares of Kerala were compared with `splits/kerala.json`.
- **Rehearsed** with `MODE=rehearsal` without errors (job 4964): the same commands on validation tiles, validation scenes and the open squares. The command for Chamoli
  has no open places to rehearse on, only its own tests.
- **What we expect:** closer to laser than the elevation model alone on the French scenes. No gain, or a loss, on open ground in Kerala. Written down
  so that a surprise can be recognised, not to be judged by.
- **The 95% ranges** redraw scenes, tiles or squares, so they do not cover the choice of the countries. France borders on Switzerland, whose
  photos are in the training: a success there does not show that the same holds in India.

### Results of the final test, 31 December 2026

Run once as job 5007 with commit 9f01147. All rows: `project/experiments/scores/final_test/`. **The network does not change any more.**

**The main question: yes.** On the 24 French scenes the surface is closer to laser than the elevation model alone, by 1.74 m (95% range
1.19 to 2.38). RMSE / mean error in metres / correlation:

| 24 French scenes against laser | All | Urban | Sparse | Hilly | Forest |
|---|---|---|---|---|---|
| Elevation model alone | 9.32 / 4.20 / 0.74 | 16.35 / 7.82 / 0.48 | 1.99 / 0.89 / 0.70 | 4.62 / 2.58 / 0.99 | 7.41 / 5.49 / 0.80 |
| Version 1 | 9.50 / 4.70 / 0.68 | 16.12 / 7.61 / 0.54 | 3.28 / 2.05 / 0.44 | 4.83 / 2.87 / 0.99 | 8.17 / 6.27 / 0.74 |
| S4 | 8.24 / 3.59 / 0.87 | 14.42 / 6.07 / 0.76 | 1.56 / 0.86 / 0.89 | 3.87 / 2.41 / 0.99 | 6.79 / 5.04 / 0.83 |
| **Final** | **7.58 / 3.31 / 0.89** | **13.20 / 5.76 / 0.82** | **1.35 / 0.72 / 0.91** | **3.42 / 1.99 / 0.99** | **6.49 / 4.76 / 0.85** |
| Final against the elevation model, RMSE | -1.74 (-2.38 to -1.19) | -3.15 (-4.48 to -2.09) | -0.64 (-0.84 to -0.41) | -1.20 (-1.59 to -0.87) | -0.92 (-1.30 to -0.51) |

- It is better in all four landscapes and with photos reduced to 0.6, 1, 2.5, 5 and 10 m (10 m: 7.23 against 7.74 m).
- **Things of 20 m and taller come out 12.2 m too low.** That is worse than S4 (10.1 m) and worse than on the validation places (4.6 m).
- Against SRTM it is farther away than the elevation model alone (5.09 against 4.17 m), as before.

**India: no gain was measured.**

| 40 closed squares in Kerala against laser points | Pieces | Elevation model alone | Version 1 | S4 | Final | Final against the elevation model |
|---|---|---|---|---|---|---|
| Open ground | 3,338 | 2.30 | 3.35 | 2.71 | 2.32 | +0.01 (-0.10 to +0.12) |
| Raised things | 46 | 4.90 | 5.08 | 6.32 | 5.08 | +0.18 (-0.40 to +1.03) |

- Ground: a tie, as expected. Raised things: the gain seen on the open places (0.7 m on 60 and 41 pieces) **did not repeat**. 46 pieces are few,
  so neither a small gain nor a loss is excluded.

| 6 scenes in Chamoli against a stereo surface, which is itself metres off | Elevation model alone | Version 1 | S4 | Final |
|---|---|---|---|---|
| All | **10.56** | 10.77 | 10.94 | 10.66 |
| Forest south of Rini | 13.64 | 14.18 | 13.95 | **13.63** |
| Hilly, north of Tapoban | 16.68 | 16.68 | 16.68 | 16.68 |
| Sparse, Dumgri | **3.71** | 4.15 | 4.86 | 3.94 |
| Sparse, Karchi | **6.59** | 6.65 | 7.27 | 7.10 |
| Sparse, Rini | 11.45 | 11.69 | 11.77 | **11.44** |
| Urban, Joshimath | **4.01** | 4.32 | 5.55 | 4.57 |

- The final model is slightly worse than the elevation model alone, most in the town of Joshimath (0.56 m). The reference is no laser and not independent
  of the elevation model, so this proves neither.
- In both places in India the final model is better than S4.

**The GAMUS tiles crashed before any score** was made or shown: the test folder had no training tiles, which the simple guesses need. The rehearsal had
used a folder that has them, so it did not find this. By rule 2 that command is repeated, with these tiles linked and nothing else changed.
This was written and pushed before the repeat.

**The repeat, job 5055, same code and models.** Height above ground, 150 tiles, RMSE in metres:

| | All | Washington DC | New York | Philadelphia | Buildings | Trees | 20 m and taller |
|---|---|---|---|---|---|---|---|
| Average of the true class, per city | 5.53 | 7.27 | 5.08 | 3.68 | 7.66 | 8.06 | 16.85 |
| Version 1 | 6.20 | 7.20 | 6.65 | 4.39 | 8.24 | 7.93 | 16.77 |
| S4 | 4.57 | 5.31 | 4.66 | 3.59 | 6.03 | 6.59 | 11.60 |
| **Final** | **3.98 (3.63 to 4.34)** | **4.53** | **4.23** | **3.04** | **4.84** | **6.05** | **9.70** |

- 0.59 m better than S4 (0.48 to 0.70) and 1.55 m better than the average of the true class (1.23 to 1.91), in every city.
- Mean error 2.16 m. Things of 20 m and taller are 7.2 m too low on average.
- Other tiles of these three cities are in the training, so this shows new streets, not new cities.

## Results

Screening on the 60 validation tiles, RMSE in metres, with the range that holds 95% of the redraws.
These tiles chose the network, so they are not a final result.

| | All | Washington DC | New York | Philadelphia | Buildings | Trees | 20 m and taller |
|---|---|---|---|---|---|---|---|
| Average of the true class, per city | 5.44 (4.44 to 6.45) | 7.21 | 5.59 | 2.42 | 5.79 | 8.66 | 15.08 |
| Version 1 | 5.65 (4.83 to 6.43) | 6.22 | 6.94 | 3.00 | 6.14 | 7.72 | 10.80 |
| S0, small U-Net | 6.86 (5.33 to 8.40) | 9.13 | 7.07 | 2.88 | 6.93 | 11.08 | 20.21 |
| S1, ResNet-34 | 5.06 (4.43 to 5.68) | 5.86 | 5.91 | 2.75 | 5.66 | 7.48 | 10.04 |
| S2, Depth Anything V2 Small | **4.35 (3.78 to 4.91)** | 4.94 | 5.15 | 2.41 | 4.53 | 6.56 | 8.14 |

- **S1 is kept over S0:** 26% lower, and 10% was asked for.
- **S2 is kept over S1:** 0.72 m lower (0.48 to 0.95), and lower in every city. One seed each.
- **S0 is worse than version 1**, which has the same size. 1,500 steps are too few to train a
  network from nothing. It is not proof that the new recipe is worse.
- **Weak spots of S2.** It is still 5.1 m too low on things of 20 m and taller. Against the class
  average, New York (0.45 m lower) and Philadelphia (0.01 m lower) are not clearly better: both
  ranges include zero. That average knows the true class of every pixel, which a photo does not say.

### What is the training worth? Two simple methods

Made on 27 December 2026 with `scripts/evaluate_simple.py`, on the same 60 American and 12 Swiss validation tiles
and the 12 Swiss validation scenes. Both methods were fitted on every eighth training tile (126), each at the pixel
size that fitted those best. RMSE in metres:

| | Height above ground, 72 tiles | Mean error | 20 m and taller | Surface against laser, 12 scenes |
|---|---|---|---|---|
| Elevation model alone | | | | 7.85 |
| Colours and roughness, a weighted sum, no network | 8.09 | 5.48 | 19.20 | 7.74 |
| Depth Anything V2 Small untouched, one scale for all | 8.77 | 6.46 | 21.02 | 7.66 |
| The same, scale fitted to the true heights of each tile | 6.73 | 4.60 | 13.15 | not possible |
| S4, our training | **5.24** | **2.72** | **10.84** | **6.49** |

- The published network says little about heights from straight above: inside a tile its answer hardly follows the
  true height (correlation 0.21, S4: 0.73). Even with a perfect scale for each tile, which nobody has for a new photo, it is
  1.49 m worse than S4 (range 1.25 to 1.77).
- Added to the elevation model it helps by 0.19 m. S4 helps by 1.36 m.
- Colours alone are better than the untouched network on tiles, and worse on scenes.

### S4, Swiss scenes in training

48 Swiss scenes joined the 319 American tiles. The 12 Swiss validation scenes lie in other cantons. RMSE
in metres of the absolute heights, against laser:

| | All | Urban | Sparse | Hilly | Forest |
|---|---|---|---|---|---|
| Elevation model alone | 7.97 | 9.70 | 2.87 | 8.88 | 8.54 |
| Version 1 | 8.10 | 9.62 | 3.01 | 9.05 | 8.88 |
| S2 | 6.86 | 8.11 | 2.22 | 7.52 | 7.81 |
| S4 | **6.46** | **7.89** | **2.15** | **6.73** | **7.39** |

- **S4 is kept.** 0.41 m lower than S2 (0.21 to 0.60), and on GAMUS 4.29 against 4.35 m, so not worse. Only
  Philadelphia is 0.14 m worse (0.06 to 0.25).
- Things of 20 m and taller are now 7.0 m too low in Switzerland, no longer 17.1 m.
- **Against SRTM it is farther away** than S2 (5.03 against 4.38 m, the elevation model alone 3.83): the more
  detail is right, the more it differs from a model without detail.
- One seed. Version 1 never saw forest or mountains and does not beat the plain elevation model.

### S5, a wide Huber loss: dropped

Same data and steps as S4, one seed each, heights above ground on all 72 validation tiles, in metres:

| | RMSE | Mean error | American tiles: DC, New York, Philadelphia (RMSE) | Swiss tiles (RMSE) | 20 m and taller (RMSE) |
|---|---|---|---|---|---|
| S4, 1 m | **5.24** | **2.72** | 4.85, 5.03, 2.54 | 6.27 | 10.84 |
| S5, 10 m | 5.27 | 2.92 | 4.94, 4.99, 2.70 | 6.28 | 11.12 |

It should have been lower on both sets and is lower on neither. It did not even help the tall things it was
meant for. Things between 3 and 20 m got a little better (0.3 to 0.4 m), low ground got worse.

### Colours

S4 on every third validation tile, RMSE in metres. Version 1 lost 2.5 m when a photo was darker.

| As it is | Darker (x 0.7) | Hazy | Grey | Blue and red swapped |
|---|---|---|---|---|
| 5.05 | 5.05 | 5.06 | 5.68 | 5.53 |

Brightness no longer matters. Colour still does, so the final training also shows grey photos (about one in
eight). That change was not tested alone.

### How to join photo and elevation model

All tables above were made while the elevation model was enlarged with a smoothing curve. A review found
that an ordinary cubic curve is closer to laser: 7.85 instead of 7.97 m for the elevation model alone, and
6.81 instead of 6.86 m with the detail of S2. The program uses it since then. With S4 it does **not** help:
6.49 against 6.46 m. And it lies farther from SRTM (S4: 5.60 against 5.03 m). To be decided again with the
final model.

A finer elevation model already shows buildings, so the photo may only add what its cells cannot
show. Tried with laser heights averaged to cells of 2, 5, 10 and 20 m: shapes finer than half a cell
were best each time, and below 4 m the photo adds nothing.

Chosen on the 12 Swiss validation scenes with S2, RMSE against laser. The elevation model alone has 7.97.

| Width of the blur | 10 m | 20 m | 30 m | 45 m | 60 m | 100 m |
|---|---|---|---|---|---|---|
| RMSE | 7.20 | 6.95 | 6.86 | 6.82 | 6.82 | 6.86 |

30 m was the first guess and stays: the best width is less than 0.05 m better. Making the detail 25% stronger
changes 0.02 m. Forcing the average of each cell to match the elevation model gives 7.06 and was dropped.

**How much of the blurred heights to take away: open.** Copernicus was measured from space by radar, which does
not see all of a roof or a crown. In 48 Swiss training scenes it rises by 0.91 m for each metre that the average
height above ground rises in forest, by 0.87 m in hills, 0.79 m in open country and 0.74 m in towns. The program
takes away the whole average. On the 12 validation scenes with S4:

| Part taken away | 0.7 | 0.8 | 0.9 | 1 (now) | 1.1 |
|---|---|---|---|---|---|
| RMSE | 6.69 | 6.46 | 6.39 | 6.49 | 6.74 |

0.9 is 0.10 m better (95% range 0.03 to 0.17), but it lifts open ground from 0.54 to 0.94 m too high, and hills
get 0.07 m worse. Nothing is changed now. To be decided with the final model, on validation scenes.

**Tried and dropped: half precision on the Mac.** 8% faster and 15% less memory (1,123 against
1,227 ms per step, 2.09 against 2.47 GB, busy machine). Not worth the extra code.

### How coarse may the pixels be?

ISRO names pixels from 0.35 to 10 m. The program used the photo only up to 3 m, a guess that nobody had tested. On 27
December 2026 the 12 validation scenes were reduced to larger pixels, and the network was used at every size. RMSE
against laser in metres. The laser heights are averaged to the same pixels, so compare inside a row only:

| Photo | Elevation model alone | S4 | Urban | Sparse | Hilly | Forest |
|---|---|---|---|---|---|---|
| 0.5 m | 7.85 | **6.49** | 9.68 → 7.91 | 2.81 → 2.16 | 8.57 → 6.75 | 8.48 → 7.47 |
| 1 m | 7.69 | **6.29** | 9.52 → 7.73 | 2.73 → 2.05 | 8.39 → 6.55 | 8.24 → 7.17 |
| 2.5 m | 7.39 | **6.09** | 9.24 → 7.58 | 2.61 → 1.96 | 8.08 → 6.37 | 7.82 → 6.83 |
| 4 m | 7.06 | **5.92** | 8.92 → 7.49 | 2.47 → 1.93 | 7.72 → 6.14 | 7.36 → 6.51 |
| 5 m | 6.86 | **5.86** | 8.70 → 7.48 | 2.38 → 1.92 | 7.50 → 6.07 | 7.10 → 6.40 |
| 7.5 m | 6.39 | **5.81** | 8.16 → 7.41 | 2.19 → 1.84 | 7.01 → 6.14 | 6.55 → 6.24 |
| 10 m | 6.00 | **5.79** | 7.68 → 7.45 | 2.00 → 1.78 | 6.58 → 6.19 | 6.15 → 6.11 |

The photo helps on each kind of land at each size, so the old guess was wrong and the limit is now 10 m. The gain gets
smaller: 1.36 m at 0.5 m pixels, 1.00 m at 5 m, 0.21 m at 10 m. These are reduced aerial photos. A real satellite with
such pixels has other colours, haze and noise, and was not tested.

### Checks with laser in India

NASA's ICESat-2 satellite measures single points on the ground by laser, in India too. Its points are joined to
pieces of 10 m, and only pieces in which they agree are used (`src/laser_points.py`). Nothing was chosen with
these checks, and no closed test scene is involved.

**The first way of counting was wrong, and was changed.** It took every piece in which the sure points agree. In a
picture of one square near Kochi, most of the places where S4 seemed wrong were coconut groves: S4 shows the
crowns, the sure points come from the ground between them, and weak points above follow the heights of S4. Now a
piece with more weak points above it than daylight explains is left out. This rule looks at the laser only. It
was made after seeing scores, on the open places, before anything was run on the closed ones. Both results are given.

**Imphal**, 2 x 2 km of a town (31% without photo), photo from 2025, laser from 2018 to 2021. RMSE in metres:

| | Pieces | Elevation model alone | Version 1 | S4 |
|---|---|---|---|---|
| all, first way (other averages) | 1,673 | **1.36** | not run | 1.81 |
| all | 1,728 | **0.86** | 2.09 | 1.39 |
| ground | 1,687 | **0.70** | 2.05 | 1.34 |
| raised: large roofs, closed crowns | 41 | 3.30 | 3.49 | **2.65** |

On open ground S4 is **worse** than the elevation model it starts from, by 0.64 m. On the few raised pieces it is better,
and the steady error there falls from 1.92 m too low to 0.20 m too high.

**Near Kochi**, 40 open squares of 1 km, satellite photos of 0.5 m from 2018, counted the corrected way. RMSE in metres:

| | Pieces | Elevation model alone | Version 1 | S4 | S4 against the elevation model (95% range) |
|---|---|---|---|---|---|
| all | 3,456 | **2.25** | 2.44 | 2.58 | +0.33 (+0.02 to +0.62) |
| ground | 3,396 | **2.07** | 2.28 | 2.43 | +0.36 (+0.01 to +0.66) |
| raised | 60 | 7.09 | 6.91 | 7.08 | -0.01 (-0.87 to +0.70) |

Here S4 does not win anywhere. It had never seen a satellite photo in training. The runs C1 to C9 have.

What this can and cannot show:

- 98% of the pieces are open ground, where a smooth surface is nearly right already. Streets between houses, single
  roofs and trees, where the photo should help, are mostly left out, because the points disagree there.
- A laser spot is about 11 m wide and may lie a few metres off.
- Both places are flat.
