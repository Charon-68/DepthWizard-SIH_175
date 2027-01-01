# Gaps and what can be done about them (1 January 2027)

Presentation, website and film wait until about February 2027 (Shourya's decision). Until then: accuracy and India.
"Chance" is a judgement, not a measurement. Training times are from our own runs on Prajna: about 1 hour for a short run, 3 hours for a long one.

| # | Gap | What to do | Effort | Chance | Needs |
|---|---|---|---|---|---|
| 1 | Never run on a Cartosat photo | ISRO's Bhoonidhi portal has free [sample products](https://bhoonidhi.nrsc.gov.in/bhoonidhi/help/sampleProducts.html): Cartosat-2S PAN 0.6 m (346 MB), MX 1.6 m (176 MB), merged Cartosat-2E (1.1 GB), Cartosat-3 MX (0.9 GB). Checks that our program reads the files and that the result makes sense. Gives no accuracy, there is no laser with it | low | high | Shourya's yes to download, free disk space. The page names no licence: test only, never bundle |
| 2 | India is hardly measured | Laser points from space (ICESat-2) over Indian cities, hills and forest: first true heights in India outside Kerala. Places fixed before any score is seen | medium | good for ground, weaker for roofs (few points on them) | probably a free NASA account, to be made by Shourya |
| 3 | Buildings in New Delhi far too low | D4 is the running attempt. If it passes: closed photos, repeat. If not: weigh the satellite cities differently, or a separate small correction for dense cities | medium | open, D4 decides | Prajna |
| 4 | Tall things too low everywhere | D2 (training crops with tall things picked more often) gained 0.84 m, 1 m was asked: not accepted. Then more tall cities in training. Shadows help little: ISRO says sun angle and time will be missing | medium | partly. Worth at most 1 m in all, 2.5 m in towns | Prajna |
| 5 | Floor of about 4 m from the elevation model | (a) try [GEDTM30](https://zenodo.org/records/18887460), a free bare-ground model (CC BY 4.0, "for testing purposes"), as the ground under our heights, without any training. Studies disagree on its quality. (b) show the elevation model to the network, as Prompt2DEM does | (a) low, (b) high | (a) open, quick to know, (b) the largest possible gain and the largest risk | (a) downloads of small cut-outs, (b) Prajna |
| 6 | ISRO may score against SRTM or Copernicus | Its answers say so: "we will evaluate with absolute DSM such as SRTM or Copernicus". Detail loses there. We already save both files. Left to do: decide and explain which one is handed in | low | high | a decision before the final |
| 7 | One country left out was never tested in turn | Train without Switzerland, test there, and so on. Shows how far the network carries | medium | high, gives knowledge, not accuracy | Prajna |
| 8 | Real coarse photos (2.5 to 10 m) | So far only sharp photos made coarser. Free Cartosat-1 (2.5 m) and LISS-4 samples are on the same page | low | high | as 1 |
| 9 | 671 MB model, no person tried it on Windows | Store the numbers at half precision, try on a Windows computer | low | high | later |

A laser survey of an Indian city does exist (Thiruvananthapuram, on request, see `DATASETS.md`). Not possible for us: ordering Cartosat photos (finer than 5 m is free for government bodies only).

Order: D2 and D4, then 1 and 8, 5a, 2, then 3 and 4 with what was learned, 5b last. 7 runs beside them when a graphics card is free.

## Direction after rereading ISRO's statement and answers (evening of 1 January 2027)

1. **Which height file to hand in when the reference is unknown.** No file wins everywhere: full height is best against laser, kept cell averages by cell, half height is between them but shows wrong buildings. Table in `EXPERIMENTS.md`, "Which height file is safest". No training needed, to be decided.
2. **The right training data.** 59 photos of New Delhi took the error on its buildings from 15.5 to 5.4 m (D3), four times longer training took 0.1 m off. So data counts, more of the same does not.
   Next: Hong Kong, then Tokyo (`DATASETS.md`), each with a part held back for testing. First a small trial: one district, one short run, rules written before.
3. **Tests that look like the final:** real Cartosat photos, then India with laser (Thiruvananthapuram on request, ICESat-2).
4. **Photos of 0.35 to 10 m.** ISRO warns against fitting to 0.6 m only. Every new data set is trained at several pixel sizes, and every new network is scored at 0.6, 1, 2.5, 5 and 10 m.
5. **A reference for the final.** ISRO gives only photos, teams bring the reference. SRTM for the place of the photo should be one click, and work without internet for India.
