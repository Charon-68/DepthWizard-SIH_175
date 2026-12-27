# Rival teams and similar work (26 December 2026)

165 public repositories found by searching GitHub, 128 with a README. The READMEs were searched by keyword and about a dozen were read more closely. Their numbers are their own claims. They use different scenes and rules, so **they cannot be ranked against ours**.

Mentioned in how many READMEs: Depth Anything V2 85, laser 64, SRTM 62, shadows 44, Copernicus 37, GAMUS 37, flood 25, sunlight 20, uncertainty 19, DFC2019 12.
So our base network is the common choice. What is rare: an honest comparison with the plain elevation model.

| Team | What stands out | Their own numbers |
|---|---|---|
| [TerraVista](https://github.com/hima1323/terravista-depthwizard) | Published model RS3DAda without training. Very many disaster tools, ICESat-2 levelling and checks, 8 Indian test scenes, Windows installer, public demo | Tall things (over 20 m) 16 m too low. In India not better than plain Copernicus against laser photons |
| [DepthX](https://github.com/Ritvik-Mod/SIH-2026-DepthX) | Large network (non-commercial V2 Large), told the pixel size, height classes instead of one number. Walk mode, trees, facades | Above ground, 10 Swiss scenes: 3.01 m. Absolute: 5.30 m, **plain Copernicus 4.94 m** |
| [jawaharananth](https://github.com/jawaharananth/depthwizard) | Trained on GAMUS plus DFC2019 satellite photos. Separate building blocks, 7 Indian places, GLB and GeoJSON. Measures the lean of a photo | Absolute, 4 Swiss landscapes: 6.9 / 9.5 / 8.8 / 2.9 m, Copernicus 8.4 / 11.1 / 9.6 / 3.6 m |
| [amey-bauchkar](https://github.com/amey-bauchkar/DepthWizard) | The same idea as ours (coarse model for large shapes, network for detail), CartoDEM, landslide, landing sites | Pooled 3.69 m. Sikkim ground against ICESat-2: 7.61 m, CartoDEM alone 7.98 m |
| [zaidnansari2011](https://github.com/zaidnansari2011/sih2026-depthwizard) | Uncertainty for every pixel, checked. Measurements with plus/minus | 3.46 m per building, 6.0 m per tile |
| [BhuvanT1](https://github.com/BhuvanT1/depthwizard) | Building heights from shadow length and sun position | 3.88 m at one US place |
| [Depth Wizard Studio](https://github.com/sancharimouri/depthwizard-studio) | Search for Sentinel-2 photos inside the app, 74 ready places, desktop app | DFC2019: 3.50 m, three starts |

Similar work outside the hackathon:
- [Geocentric pose](https://github.com/pubgeo/monocular-geocentric-pose): finds height and lean from one angled photo, and straightens it. The model for our fix.
- [Prompt2DEM](https://arxiv.org/abs/2507.09681): gives the coarse elevation model to the network as a hint, instead of adding it afterwards.
- [TSONet](https://arxiv.org/abs/2603.29245) and others: height classes plus a building outline as a second task, against the "tall things too low" error.

## What we should take over (ideas, no code)

| Idea | Why | When |
|---|---|---|
| Height classes plus a building/tree task | Aimed at our largest known error | training |
| Tell the network the pixel size | Photos from 0.35 to 10 m | training |
| Uncertainty layer, plus/minus on measurements | Decided | after training |
| Straighten angled photos | See the plan | after training |
| ICESat-2 check for Indian places | Only real laser heights for India | app |
| CartoDEM as elevation choice | ISRO's own data | app |
| Indian demo places | Judges recognise them | app |
| Landing sites and landslide slopes | Fits the Disaster Management theme, computed from what we already have | app |
| Building list with heights (GeoJSON, CSV) and GLB export | Useful in QGIS and Blender | app |

Leave out: sunlight tools, traffic routing, population counts, voice. Many small tools would take time from accuracy, which is half of the marks.

## Where we can stand out
1. Both comparisons side by side, against laser **and** against the coarse model, also where we lose.
2. One file that opens offline.
3. Angled photos corrected, not only refused. No README we read closely shows this with a measured result.
