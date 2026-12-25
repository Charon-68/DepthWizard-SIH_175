# Model experiments

Written before the runs. Results are filled in afterwards and failed ideas stay in the table.

**Data.** `splits/v2.json`: training tiles that touch no held-out tile, 60 validation tiles (20 per
city, New York included). The final test (150 tiles) is not looked at until the end.

**Judge.** RMSE in metres on the 60 validation tiles at their full 0.33 m resolution. Two runs are
compared tile by tile: whole tiles are redrawn 2,000 times and the range that holds 95% of the
differences is reported. One change at a time against the same baseline run.

**Screening runs.** 1,500 steps of 8 crops, 252 or 256 pixels of 0.5 m, seed 0, first 320 training
tiles (every third of the list, 107 per city). Short on purpose: they rank ideas, and are not the
final scores.

| Run | One change | Hypothesis | Kept if |
|---|---|---|---|
| S0 | small U-Net from scratch, new data and scale | shows what data alone gives | reference |
| S1 | ResNet-34 U-Net, pretrained on ordinary photos | knowing edges and textures helps | RMSE 5% below S0 |
| S2 | Depth Anything V2 Small, pretrained on depth | knowing depth helps more | RMSE below S1 |
| S3 | best of these, wide Huber loss (10 m, not 1 m) | RMSE rewards the average, and a narrow loss gives the middle, which is low for tall things | RMSE lower, range below zero |
| S4 | plus slope term 0.5 | walls get steeper | RMSE not worse, slope error lower |
| S5 | plus tall places drawn more often (0.5) | helps things of 20 m and more | their RMSE lower, overall not worse |
| S6 | plus Swiss scenes | helps hills, forest and countryside | Swiss RMSE lower, GAMUS not worse |

After screening, the best two settings are run with three seeds, then the best one is trained on all
tiles for up to 60 minutes.
