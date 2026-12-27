# Did the training go as planned, what is missing, what Shourya can decide (27 December 2026)

## Training data: planned and used
Counted on Prajna, in the folder that the runs read.

| Source | Planned | Used | |
|---|---|---|---|
| GAMUS: Washington, New York, Philadelphia | 4,130 | 1,103 + 849 + 2,178 = 4,130 | as planned. 962 Philadelphia tiles have faulty strips (3% of their pixels), found later, left out only in the final run |
| Swiss laser squares | 348 | 348 | as planned |
| Satellite: Argentina, Jacksonville, Omaha | all | 1,102 + 660 + 1,559 | as planned. Pixel sizes are estimates |
| GeoNRW, Germany | 2,500 of about 7,800 | 2,500 | as planned |
| DFC2023 with New Delhi | if the terms allow | 0 | **not used**, no clear terms found |
| Together | | 10,299, minus 3 bad ones | |

Validation: 152 tiles. All of Atlanta is held out. Each group is drawn equally often. The final test data was never touched.

## Not as planned
1. "Leave one source out" was never run, so nobody knows which source helps.
2. Two runs died (learning rate 5e-4 too high). Repeated with 1e-4, and a guard stops such runs now.
3. A run takes 12 minutes, not 40. The number of steps was as planned, so the final run can be much longer.
4. Three repeats wait: since 02:56 the cluster starts no jobs for anyone.
5. No Indian training data. That is the largest gap for ISRO.

## What is missing or weak, most important first
1. The final model, its uncertainty map and the final test.
2. India: on open ground hardly better than the elevation model alone (C5b: Kochi 2.02 against 2.07 m, Imphal 1.01 against 0.70 m).
3. Against SRTM we lose (5.9 against 4.3 m). If ISRO scores against SRTM, only "large shapes only" helps, about as good as the elevation model.
4. Tall buildings come out too low (217 m in Basel becomes 44 m with the small network).
5. No Cartosat photo was ever tested.
6. The best network is large: 671 MB, about 9 s for 1000 x 1000 pixels on this Mac, 32 s without graphics card.
7. No person has tried it on a Windows computer.

## Decided on 27 December 2026 (Shourya: "make the best of what we are doing")
Shourya can ask neither ISRO nor a faculty guide. Windows is looked at later. So:

| Open question | Decision | Why |
|---|---|---|
| Laser or SRTM as reference? | Do not bet on one. Always save both surfaces with both scores, "with buildings and trees" first | a surface model by definition shows buildings and trees. "Large shapes only" is ready if they score against SRTM |
| No Cartosat photo | Imitate one: grey, 2.5 m pixels, made from validation photos with laser heights. Say everywhere that it is an imitation | the closest honest test we can make |
| Pixel sizes of the satellite set | Keep our estimates | the table needs a paid login |
| Large or small final network | Large, with the small one as reserve for weak computers | 0.3 m better on average |
| Windows, tried by a person | Later. The checks on GitHub's Windows computers go on | Shourya's decision |

Still only Shourya: theme, team ID and team name (blank boxes on slide 1), and one yes before the model and the website go online.
