# Datasets: what exists and what we should use (researched 26 December 2026)

"Checked" = read on the source's own page or in its files. Nothing has been downloaded yet.

## Use for training

| Dataset | What is in it | Why we want it | Size | Licence | Watch out |
|---|---|---|---|---|---|
| **GAMUS, all usable tiles** ([source](https://huggingface.co/datasets/earthflow/GAMUS)) | 4,130 aerial tiles of Washington, New York and Philadelphia that do not touch our test tiles. Photo, laser height, land class | We used 957 of them so far. Classes can teach building / tree / ground | about 39 GB | CC BY 4.0, checked | Aerial, not satellite. US cities only |
| **Overhead Geopose / extended US3D** ([source](https://ieee-dataport.org/open-access/urban-semantic-3d-dataset), [copy without login](https://huggingface.co/datasets/Zazpirine/DFC2019-ranked)) | Real satellite photos, 2048 x 2048, with laser height and the lean (direction and amount) of every photo. In the copy: Omaha 1,559, Argentina 1,102, Atlanta 668, Jacksonville 661 | **Closes two gaps at once: satellite photos and angled photos** | 43 GB (copy), 58 GB (original) | CC BY; the Atlanta photos are CC BY-SA. The copy itself says "other" | The copy has no pixel sizes (the original has: about 0.32 to 0.39 m in the examples seen). Heights are in centimetres, 65535 = no value. The same place appears in several photos, so a random split leaks: hold out a whole city |
| **swisstopo, more scenes** | Photos 0.1 m, laser surface and ground | Mountains, tall forest, villages. Our script already fetches it | about 11 MB per scene as we store it | Free with credit, already used | Keep the 12 validation scenes and their surroundings out |
| **GeoNRW** ([source](https://ieee-dataport.org/open-access/geonrw), [copy](https://huggingface.co/datasets/torchgeo/geonrw)) | German aerial photos at 1 m, laser surface, 10 land classes | Real 1 m pixels, farmland and forest: helps with coarse photos | 32 GB | CC BY 4.0 on the copy; the state asks for credit (dl-de/by-2-0) | The surface is above sea level, not above ground: ground must be derived first. First return averaged to 1 m |

## Found on 1 January 2027: dense Asian cities with laser heights

| Dataset | What is in it | Why we want it | Licence | Watch out |
|---|---|---|---|---|
| **Hong Kong** ([laser](https://portal.csdi.gov.hk/geoportal/?datasetId=cedd_rcd_1629267205233_87895), [photos](https://portal.csdi.gov.hk/geoportal/?datasetId=landsd_rcd_1637306839277_11815)) | Laser surface and ground at 0.5 m (winter 2019/20), photos at 0.2 m, the whole territory. The photo tile looked at is of January 2019 | **Towers, dense streets, steep hills and subtropical forest in one place.** Our largest error is things of 20 m and more | Free use, also commercial, with credit ([terms](https://data.gov.hk/en/terms-and-conditions), version 1.2, read 1 January 2027). Whoever uses the data also promises to cover the government's costs if that use breaks someone's rights | Buildings lean in the photos, but little: in 19 of the 23 sheets of the first district with enough tall roofs by less than 0.06 m per metre of height, in the other four by 0.08 to 0.13 (`hongkong_lean.py`, a rough measure). The Cartosat photo of Bhubaneswar was taken 8.9 degrees from the vertical, which is about 0.16. About 10 KB/s per connection, four at once: one photo tile of 11 km2 takes about 2 hours. The photo server leaves out a certificate, `get_hongkong_photos.sh` adds and checks it (about 2 MB/s). The first district, T11-NW-D in Kowloon, is complete: 25 sheets of surface and 25 of ground, photo of January 2019 |
| **Tokyo, 23 wards** ([page](https://catalog.data.metro.tokyo.lg.jp/dataset/t000029d0000000024)) | Laser points, 16 per m2, and photos at 0.2 m. The west of Tokyo has hills and forest | Low dense houses next to towers, close to an Indian city in its pattern | CC BY 4.0 on the page | The download site sent us elsewhere on 1 January 2027, not yet fetched |
| **Sao Paulo** ([photos](https://metadados.geosampa.prefeitura.sp.gov.br/geonetwork/geoprodam/api/records/892c862e-f564-4b1c-a3d0-9d28052e5d58)) | Laser points and photos at 0.1 m, 2017 and 2020 | Informal housing and towers, similar to Indian cities | **None stated** for the photos | Use for training only if the city answers |
| **Thiruvananthapuram (TALD)** ([page](https://sites.google.com/view/taldiist/home)) | **Laser points of an Indian city**, 12 per m2, with colour. 80 squares of 100 m in the catalogue | The only laser heights of an Indian city found. Earlier this file said there were none | Restricted: "only to Indian Research community", on request at IIST | Small (0.8 km2 in the catalogue). Best as a test, not for training. Shourya asked by email on 1 January 2027, no answer yet. The dataset's page speaks of 9 km2, so there may be more than the catalogue lists |

## Use if the terms allow it

| Dataset | What is in it | Why we want it | What is open |
|---|---|---|---|
| **DFC2023 track 2** ([source](https://ieee-dataport.org/competitions/2023-ieee-grss-data-fusion-contest-large-scale-fine-grained-building-classification)) | SuperView-1 (0.5 m) and Gaofen-2 (0.8 m) satellite photos with building heights. Cities include **New Delhi**, Rio, Sao Luis, Brasilia, Berlin, New York, Sydney ([paper](https://arxiv.org/abs/2308.02960)) | **The only training set found with an Indian city**, and nearly the pixel size of Cartosat-2S | The dataset page names no licence. The [help of IEEE DataPort](http://ieee-dataport.org/faq) says its datasets are under CC BY and need a citation (read 1 January 2027). The page also asks for a fixed credit line and the paper of Huang et al. 2022. Needs a free IEEE account and access as an approved participant. Only `track2.zip` (3.88 GB) has heights with it, the validation and test parts have none. Heights come from stereo at about 2 m, so they are rougher than laser, and nothing was found saying trees are included |
| **Cartosat photos and 10 m surface** ([ISRO's rules](https://www.nrsc.gov.in/nrscnew/assets/pdf/brochures/Bhoonidhi_Brochure_2025.pdf)) | The very sensor family of the final test | Best possible test of our method | Finer than 5 m is free only for government bodies that sign a declaration, others pay. A public institute may count: a faculty guide has to ask |
| **Cartosat sample products** ([page](https://bhoonidhi.nrsc.gov.in/bhoonidhi/help/sampleProducts.html)) | Single real Cartosat-2S, -2E, -3, -1 and LISS-4 photos, and Cartosat-1 surfaces of 2.5 m and 10 m. Direct links answered without a login on 1 January 2027 | The only way found to run on the sensor of the final test | No licence on the page: test only, never bundle |

## India: for tests, calibration and demos, not for training

| Source | What it gives | Limits |
|---|---|---|
| **ICESat-2** (NASA laser from space) | The only real laser heights over India found. Points along tracks; two rivals already use it | Not an image, about one narrow line per pass, few points on roofs. We have not tried the access yet |
| **OpenAerialMap** | More than 1,000 open images in a box around India, also covering Nepal and Bangladesh. Most of those checked are drone photos under CC BY 4.0. In India for example Raichur, Vijayawada floods, Imphal, Rajasthan | **May be bundled as demo samples**, unlike our Joshimath photo. No heights. Read each licence |
| **Bhoonidhi, open part** | LISS and other photos coarser than 5 m, 30 m CartoDEM | Free after registration. CartoDEM would let us calibrate with ISRO's own elevation model |
| **Google Open Buildings 2.5D** | Building heights over India, yearly 2016 to 2023 | Estimated by a model from 10 m photos, so a plausibility check, never "truth" |
| **Maxar Open Data, India floods October 2023** | Sharp photos before and after the Sikkim flood | Non-commercial according to the credits of our Joshimath photo: test and show only |
| **Meta/WRI canopy height, 1 m** | Tree heights worldwide | Model output. Licence of version 2 not confirmed |

**Not found:** any openly downloadable laser survey of an Indian city with matching sharp photos (Thiruvananthapuram exists, on request). OpenTopography lists none for India (nearest: Nepal).

## Looked at and not recommended

- **SynRS3D** (69,667 artificial images, about 100 GB): data is CC BY-NC. Rivals that use the model trained on it report tall things about 16 m too low.
- **RS3DBench**: its Swiss part is large, but the card says elevation model without saying whether buildings are in it, and shows no licence in the part read.
- **PHDataset (PhiSat-2)**: 9,475 pairs at 4.75 m, only buildings, licence "other", no Indian city in the parts read. Second choice for coarse photos.
- **Open-Canopy**: France, 360 GB. France is our final test and must stay out.
- **GlobalBuildingAtlas**: height maps are CC BY-NC and estimated by a model.

## Rules for all of them

1. Keep the French, Indian and 150 GAMUS test tiles out. Hold out **Atlanta** completely: it tests a new city, tests lean, and keeps the CC BY-SA photos out of training.
2. One common form: height above ground in metres, a mask for missing values, pixel size, lean, source.
3. Draw evenly from each source, or the largest one decides everything.
4. Look at 20 random pairs per source before training: photo and height must line up.
