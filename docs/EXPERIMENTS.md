# Model experiments

Written before the runs. Results are filled in afterwards and failed ideas stay in the table.

**Data.** `splits/v2.json`: training tiles that touch no held-out tile, 60 validation tiles (20 per
city, New York included). The final test (150 tiles) is not looked at until the end.

**Scale.** The GAMUS paper gives 0.33 m per pixel for these files. That is wrong: they are 0.25 m
(city areas and tennis courts, see `src/gamus_dataset.py`). All runs use 0.25 m.

**Judge.** RMSE in metres on the 60 validation tiles at their full 0.25 m resolution. Two runs are
compared tile by tile: whole tiles are redrawn 2,000 times and the range that holds 95% of the
differences is reported. The same network trained twice can differ by about 0.2 m, so a change
smaller than that needs three seeds before it counts.

**Screening runs.** 1,500 steps of 8 crops, 252 or 256 pixels of 0.5 m, seed 0, 320 training tiles
(107 per city). Short on purpose: they rank ideas, and are not the final scores.

| Run | Change | Hypothesis | Kept if |
|---|---|---|---|
| S0 | small U-Net from scratch, new data and scale | shows what a new recipe alone gives | reference |
| S1 | ResNet-34 U-Net, pretrained on ordinary photos | knowing edges and textures helps | RMSE at least 10% below S0 |
| S2 | Depth Anything V2 Small, pretrained on depth | knowing depth helps more | RMSE below S1 |
| S3 | the best of these, with a wide Huber loss (10 m, not 1 m) | RMSE rewards the average, and a narrow loss gives the middle, which is low for tall things | lower RMSE with three seeds each |
| S4 | the best so far, plus Swiss scenes | helps hills, forest and countryside | lower RMSE on Swiss validation, GAMUS worse by less than 0.1 m |

An inconclusive change is not kept. Two more ideas, a slope term in the loss and drawing tall places
more often, were cut after review: their expected effect is smaller than this validation can show.

After that, the winner is trained on all tiles for up to 60 minutes. It is checked at 0.35, 0.6, 1.2
and 2.5 m per pixel, and the final test is scored once.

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
- **S2 is kept over S1:** 0.72 m lower (0.48 to 0.95), and lower in every city. One seed each, but
  the gap is over three times what a new seed usually changes.
- **S0 is worse than version 1**, which has the same size. 1,500 steps are too few to train a
  network from nothing. It is not proof that the new recipe is worse.
- **Weak spots of S2.** It is still 5.1 m too low on things of 20 m and taller. Against the class
  average, New York (0.45 m lower) and Philadelphia (0.01 m lower) are not clearly better: both
  ranges include zero. That average knows the true class of every pixel, which a photo does not say.

**Tried and dropped: half precision on the Mac.** 8% faster and 15% less memory (1,123 against
1,227 ms per step, 2.09 against 2.47 GB, busy machine). Not worth the extra code.
