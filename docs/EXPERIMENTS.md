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
