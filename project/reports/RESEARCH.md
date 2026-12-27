# Research notes 2, DepthWizard (SIH 26175). Pages opened 25 Dec 2026.

Marks: [P] = primary page opened by me. [M] = measured by me from the open files (small remote windows, nothing stored in the repo). [X] = could not open.

## 1. ISRO's own pages
Opened: README and its history, the only issue (number 1), both comments, branches, releases. The old address IMG-PROCESS-SAC/SIH2026 redirects to
https://github.com/IMG-PROCESS-SAC/SIH-DepthWizard-2026 : one repository, one issue, two comments. No releases, no data files, discussions off. The account has no other public repository.
- README commits: 29 Jul, 29 Aug (problem text), 24 Sep 2026 (link to the FAQ).
- FAQ body: posted 22 Sep 2026. The issue was last updated 5 Oct 2026, so the text was edited after posting. GitHub's public API does not show which line changed; one answer marks its own edit ("last", before "one extra").

FAQ (https://github.com/IMG-PROCESS-SAC/SIH-DepthWizard-2026/issues/1), 22 Sep 2026 unless stated:
| Topic | What ISRO says (paraphrase) |
|---|---|
| Coarse elevation model | Any source is allowed, Copernicus GLO-30 included |
| Reference data | None will be given. Use open sources |
| Method | Any method, GANs included. For GeoTIFF the values must match DEM heights. Without coordinates, relative heights at any sensible scale |
| Test photos | Cartosat-2S, 0.6 m, "at different scale". Must work from 0.35 m to 10 m. Printed in red: do not overfit to 0.6 m |
| Target | Absolute surface model from GeoTIFF, judged against a DSM "such as SRTM or Copernicus". Files without coordinates must also be accepted |
| Final test input | Only georeferenced RGB (TIFF) or plain RGB (PNG). Teams bring the reference |
| Held-out set | Yes, separate from GAMUS |
| Score | Relative to other teams, no threshold |
| Metadata | Nadir photos. Expect no sun angle and no time |
| Deployment | Local web app or desktop program, both fine |
| Extras | Allowed, no additional marks, but they affect the viewer's impression |
| Coordinates | The program should handle CRS and metadata itself |
| Slides | Problem, idea, architecture; early work in the LAST slide (edited from "one extra"), or a repository link there, documented in markdown. More technical documents after selection |
Comment by ISRO, 4 Oct 2026 (08:04 UTC, edited 08:11): at most 6 slides; put the rest on the last slide or link the repository.

README (24 Sep 2026): 50% accuracy = RMSE, MAE, correlation "against LiDAR/reference data", stable over urban, sparse, hilly, forested. 50% rendering and use = projection accuracy, fidelity, flight, clear interface, stability, standalone deployment. Input PNG, JPG or TIFF. Output "standard geospatial format". Users upload, fly, and check heights against reference data. GAMUS is recommended, not required.

NOT stated anywhere: bit depth, number or order of bands beyond "RGB", how the comparison grid is chosen (resolution, resampling, alignment), vertical datum, treatment of nodata, whether RMSE is pooled or averaged per scene, file size, dates of the finale.
Contradiction to plan for: README says lidar/reference, FAQ says SRTM or Copernicus. On a 30 m reference, detail adds error; on lidar, it helps.

## 2. The rival
Repository https://github.com/zaidnansari2011/sih2026-depthwizard , last push 20 Oct 2026, Apache-2.0 (code). Its NOTICE says the bundled Sikkim photos are Maxar CC BY-NC 4.0.
Video https://www.youtube.com/watch?v=fCwlbQzQEfw : NOT the same team. Title names Team ARTEMIS VI, KCG College of Technology; 18 Sep 2026; 3 min 1 s; the description repeats the problem text and gives no numbers. Automatic captions exist but came back empty [X].
Live demo https://project5.zaidansari.tech answered 403 to a plain request; not opened further [X].

What it has (README, evidence-pack, evaluation-protocol, viewer source):
- Depth Anything V2 Small with two outputs (height and uncertainty), DFC2019 + GAMUS (6,204 tiles), 0.3 m.
- Viewer: orbit, fly, tour, sun direction, height boost (opens at 1.0x), measure with error bar, slope, uncertainty layer, error layer, slider against lidar, hover read-out, north arrow, CRS and datum panel, flood tool, upload, GeoTIFF download, one 15 MB offline file.
- Public CPU server: int8 ONNX 36.8 MB, about 60 s per tile.
- Tall-building, pixel-size, shadow, sharpening and loss probes with the expectation written down first.
Claims:
| Claim | Data | Checkable? |
|---|---|---|
| 3.464 m RMSE per building, 6.008 m per pixel, r 0.843 | 80 whole DFC2019 validation tiles, regions apart from training | Method and code public. Weights and tiles not in the repository, so not reproducible as it stands |
| "versus 5.9 m over Asia" (GlobalBuildingAtlas) | Different data, place and photo | Not a like-for-like comparison |
| 1.788 m per building, Washington | GAMUS holdout, a city it trained on (338 m gap) | They call it adaptation themselves |
| 0.6 m input costs +15.4% per building | Same 80 tiles, downsampled | Honest, replaces an older "3.6%" |
| Over 20 m: bias -15.6 m; 72.8 m tower read as 14.1 m | 60 buildings | Stated openly |
| Sikkim: -6.28 m bias, r 0.46 on confident buildings | Google Open Buildings, a model | They say it is agreement, not accuracy |
Gaps: absolute DSM accuracy is not measured against anything (only above-ground height). No comparison with the plain coarse DEM found in the files I read. No hills with measured heights. Test split unscored.
What we may lack: uncertainty layer; flood tool; hover read-out; difference slider; a public page. Learned: open at true scale; call the vertical stretch by name; disable tools that cannot work on a scene and say why.

## 3. Indian imagery with heights
OpenAerialMap: https://api.openaerialmap.org/meta?bbox=68,6,97.5,37&limit=1000 : 1,019 scenes in the box, 63 inside a rough outline of India (hand-drawn, borders approximate) [M]. 12 are satellite scenes from Maxar/DigitalGlobe, 42 are drone mosaics. The API lists photos only; I found no matching surface model for any Indian drone scene.

### A. Chamoli and Joshimath, Uttarakhand (best)
Photo: OpenAerialMap scene Maxar 10400100656B6900, 10 Feb 2021, 0.39 m, RGB, 887 MB, CC BY-NC 4.0, anonymous, can be read in windows:
https://oin-hotosm-temp.s3.amazonaws.com/614ab02a8c56070006259d3d/2/614ab02a8c56070006259d40.tif (79.479-79.676 E, 30.412-30.630 N)
Two more of the same day at 0.53 m: 1050010022685000 and 1050010022685100.
Heights: https://zenodo.org/records/4558692 , 2 m surface model from satellite stereo, 10-11 Feb 2021, WGS84 ellipsoid, UTM 44N, 314 MB, CC BY-NC 4.0. The record names 10400100656B6900 as an input photo. Before the event: https://zenodo.org/records/4554647 , Sept 2015, 849 MB, same terms.
MEASURED (computed from stereo photos), not a learned model. But aligned through an 8 m model that goes back to Copernicus, so not independent of Copernicus at large scale.
Checks [M]: 2 x 2 km over Joshimath is 100% covered in photo and both models; the 2021 relief shows single buildings; 2021 minus 2015: median 0.06 m, robust spread 1.55 m.
Against ICESat-2 (track 706, 10 Feb 2020, no quality filter): 2021 model is 3.8 m higher, robust spread 2.4 m, on slopes under 15 degrees (420 points); 4.4 m and 2.9 m under 30 degrees (1,696 points). RMSE is about 10 m because of outliers. One track only. So the reference carries an offset of about 4 m.
The authors warn of errors in forest, on steep slopes and near rivers. View angle of the photo: not found.

### B. Drone lidar with its own photo, Rishiganga, Chamoli
https://zenodo.org/records/15685389 , CC BY 4.0, anonymous. Photo 24 Jun 2023, 1.3 cm, 2.4 GB, 350 x 400 m. Heights June 2023, 0.2 m, inside a 56 MB zip (2.4 MB for June). Measured laser. Only 11% of the grid is filled: 3.6 hectares of river bed, 32 m of relief [M], no town. Datum not stated; it fits ellipsoid heights, since the 2021 model lies 10 m above it and a sea-level datum would differ by tens of metres the other way.
Use: a small honest laser check of bare ground. Says nothing about buildings.

### C. Mumbai, SpaceNet 5 photo + ICESat-2 laser points
Photo: https://spacenet.ai/sn5-challenge/ , CC BY-SA 4.0 (the clearest licence of the three). 1,016 RGB tiles of 1300 x 1300 pixels, 0.3 m, 8 bit, WGS84, 5.2 GB together, 72.78-72.89 E, 18.89-19.06 N [M]. The page says an AWS account is required; plain anonymous requests listed the bucket and returned tiles [M]:
https://spacenet-dataset.s3.amazonaws.com/?list-type=2&prefix=spacenet/SN5_roads/train/AOI_8_Mumbai/PS-RGB/
The page gives no date, sensor or view angle. Some tiles are open sea.
Heights: ICESat-2 through NASA OpenAltimetry, anonymous JSON, no login [M]:
https://openaltimetry.earthdatacloud.nasa.gov/data/api/icesat2/atl06?date=2020-04-04&minx=72.76&miny=18.88&maxx=73.02&maxy=19.12&trackId=135&client=portal&outputFormat=json
Measured laser, WGS84 ellipsoid / ITRF2014 (https://nsidc.org/data/atl06/versions/6), 40 m segments every 20 m.
In one tile out of eight: 144 ATL06 and 25 ATL08 points, so roughly 1,000 and 200 on all tiles from this one pass (estimate).
A 40 m segment in a city mixes roofs and ground: it checks ground level, not single buildings. ATL03 single photons could do roofs; that request timed out [X].

### Considered and not recommended
| Candidate | Why not |
|---|---|
| Sikkim, Maxar Open Data India-Floods-Oct-2023 (0.37-0.58 m, 2022-03-07, 2022-03-14, 2023) with stereo models https://zenodo.org/records/13124662 (1 m, CC BY 4.0, lake only) and https://zenodo.org/records/13122207 (4 m, Oct 2023, licence field CC BY 4.0 but text says CC BY-NC) | Good second hill site. Image 10300100CE8D0400 (0.49 m, 13.6 degrees off vertical) and 10300100CF621C00 (0.46 m, 2 degrees) lie inside the frame of the 4 m model. Photo and model are 19 months and one flood apart. Coverage [M]: the 4 m model fills 98% of the frame around 10300100CE8D0400 (Chungthang), 40% of the frame around 10300100CF621C00, and none of the lower Teesta frame that the rival uses |
| Kerala, 4 DigitalGlobe scenes on OpenAerialMap, 0.5 m, 2018 | Listed there as CC BY 4.0, but the Maxar/DigitalGlobe Open Data programme is otherwise CC BY-NC 4.0, so treat as non-commercial. Heights only from ICESat-2: 735 ATL08 points on 21 Apr 2020 (track 394), with wild values down to -180 m |
| 42 drone mosaics in India on OpenAerialMap | 2-16 cm, CC BY 4.0, but no surface model is published with them |
| Google Open Buildings 2.5D Temporal, https://sites.research.google/gr/open-buildings/temporal/ | Model output from Sentinel-2, about 4 m, heights above ground, 2016-2023, CC BY 4.0 or ODbL. Google's 1.5 m error was measured in North America, Europe and Japan, not in India. Agreement only, never accuracy |
| Bhoonidhi, Cartosat-2S | Finer than 5 m is free for government bodies on declaration and priced for others; so are the 10 m and 2.5 m Carto DSM: https://www.nrsc.gov.in/nrscnew/assets/pdf/brochures/Bhoonidhi_Brochure_2025.pdf . Needs an account. A government institute may qualify: ask |
| SVAMITVA | No public download found. AIKosh lists only "Drone Flown Villages" (a list, open government licence, "no versions found"): https://aikosh.indiaai.gov.in/home/datasets/details/drone_flown_villages.html |
| OpenTopography | Catalogue query for India's box returns only Nepal surveys and global models |
| GEDI | Files need a free NASA login; footprint 25 m. Not tried |
| Planet | Not checked |

## 4. The two papers
HTC-DC Net, https://arxiv.org/abs/2309.16486 (read: method, all tables of results, the cut and level ablations, conclusion). Data: DFC2019 (1.3 m), GBH (3 m, 19 cities), Vaihingen (9 cm). No GAMUS.
- DFC2019, best model: 2.12 m per pixel, 2.32 m per building; U-Net 2.98 and 3.38. The split is random patches, so neighbours can be in both training and test.
- GBH: 4.45-4.56 m per pixel, 3.44-3.62 per building; U-Net 4.58 and 3.79. In unseen cities: Los Angeles 1.80-1.95 per building, Sao Paulo 9.8-10.7, Guangzhou 11.4-12.6.
- Tall: only a plot (figure 7) and words, no table by height. Cutting at 1 m into ground and object: per building 3.83 -> 3.70 m (3%), building pixels 6.95 -> 6.87 m (1%).
IM2HEIGHT, https://arxiv.org/abs/1802.10249 (read: data, results, conclusion). One city, Berlin, aerial photo at about 0.7 m, heights from photogrammetry, 2/3 training and 1/3 test. MSE 7.8e-4, MAE 1.7e-2, SSIM 0.937, no unit given, so not comparable with metres. Skip connections are the gain. It names tall buildings as its main failure. In the HTC-DC tables the same network gives 4.81 m on DFC2019, worse than a plain U-Net.
Decision: adopt nothing. The cut is cheap to write, but its gain is 1-3% in the paper, and the rival measured no useful effect on tall buildings from the same head (bias moved by under 1 m). Our network already has skip-like fusion. More tall buildings in training is the only lever the rival saw work (-17.2 -> -15.6 m).

## 5. Flood view
Method: level surface ("bathtub"): cells below the water level flood, but only when connected to a source.
- NOAA method, 2017, https://coast.noaa.gov/data/digitalcoast/pdf/slr-inundation-methods.pdf : modified bathtub, connection through 8 neighbours, unconnected low areas shown in another style; for planning and teaching, not for a single site; no pipes or culverts.
- Gesch 2018 (USGS), https://doi.org/10.3389/feart.2018.00230 : same advice. Bathtub tends to show too much flooding against flow models. Surface models with trees and buildings read too high, so they show too little. Smallest meaningful step: 2 x RMSE (68%) or 2 x 1.96 x RMSE (95%). With 3 m error: 6 m and 11.8 m.
- Hawker 2022, https://doi.org/10.1088/1748-9326/ac4d4f : trees and buildings in the model act like dams.
- Flow-Tub, https://pmc.ncbi.nlm.nih.gov/articles/PMC10772817/ : no connection and no loss along the path means overestimation.
Design for us:
1. The user clicks the source (river, lake); fill from there, 8 neighbours. Do not start from every scene edge.
2. Fill the ground (surface minus predicted object height), not the surface with buildings. Draw buildings standing in the water.
3. Show two shades: wet even if the ground is one error higher, and possibly wet. Low places without connection: drawn in another style, as NOAA does.
4. Only for GeoTIFF scenes with real heights. Fixed label: "Illustration. Level water, no flow, rain, drains or time. Not a flood forecast."
5. No count of flooded buildings: at errors of several metres it would look more exact than it is.

## Not opened, or not certain
- Video fCwlbQzQEfw: captions came back empty; not watched.
- Rival's live demo: 403 to a plain request.
- Bhoonidhi, Bhuvan: connection failed from here; used the NRSC brochure instead.
- ICESat-2 ATL03 for Mumbai: timed out. Planet: not checked. GEDI: not tried.
- GitHub edit history of the FAQ: not available without a login.
- Checked once more at the end: FAQ last changed 5 Oct 2026, two comments.
- Chamoli photo: view angle not found. ICESat-2 comparison: one pass, one line of points.
