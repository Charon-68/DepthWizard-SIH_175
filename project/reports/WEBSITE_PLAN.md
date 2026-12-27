# Website: feature plan and what was built (27 December 2026)

**Decided by Shourya on 27 December: ready scenes first, chosen by us, to show every phase. A visitor's own photo is only an extra.**
Built the same night in `code/website/`, finished page in `website/` (double-click `Open website.command`). Not online: that needs a yes.

What it does: eight places (Vijayawada, St. Gallen, Varanasi, Nesslau, Imphal, Toribari, Atlanta, Washington). Scrolling, the
arrow keys or "Play all steps" lead through result, photo, what the network notices, heights, kinds, terrain from space, joined
surface, photo on top, and the comparison with laser where one exists. Each picture is a real intermediate result
(`website/export.py`). Then accuracy, "Where we lose", downloads, credits. Each place opens in the full 3D view too.
How the places were chosen: varied, open licence, never in training, not in the final test, and they look good. That is a
choice of good examples, and the page says so. **Basel was tried and left out**: its 217 m tower comes out at 44 m. The page
names this under "Where we lose". From the table below, 1 to 4, 9 to 13 are done, except filters on the accuracy part (11).
Look: light, like a paper model on a table. Archivo for headings, B612 (made for cockpits) for text, one magenta mark, a
navigation like the scale of an altimeter. The program's page now has the same colours.

The text below is the plan as it was before.

---

**For whom (my reading, to be corrected):** the SIH judges first. They should understand the project in a minute, fly through a
real scene in two, and try their own photo in five, without installing anything. Afterwards it stays as a public tool.

**It must not** show numbers that are not measured, need an account, or be weaker than the app that runs on a computer.

## Pages

| Page | What a visitor does there |
|---|---|
| Start | A real scene is already turning. A slider pulls the flat photo up into 3D. Two buttons: explore, try your own |
| Explore | Map and list of ready scenes, India first. Each opens the full 3D view |
| Try your own | Give a photo, get heights, 3D view and files |
| Accuracy | Our measured results, to filter and inspect, also where we lose |
| How it works | The steps from photo to surface, each one shown on a real scene |
| Get it | Program for offline use, code, model, documents, table of ISRO's requirements |

## Features

"Exists" means it is in the app or 3D view today and only has to be brought to the website.

### First version
| # | Feature | State |
|---|---|---|
| 1 | Fly, orbit, guided tour, by mouse, keyboard and touch | exists |
| 2 | Click for height, height above ground and slope. Measured line with profile and CSV | exists |
| 3 | Flood level, level places to land, colours by height or slope, light direction | exists |
| 4 | Ready scenes: Imphal, Toribari, St. Gallen, Nesslau, and more Indian places with a licence that allows it | five exist |
| 5 | Your own photo: PNG, JPG, TIFF, GeoTIFF | exists on a computer, new on the web |
| 6 | A look at the file before starting: place, pixel size, bands, and a clear sentence when something will not work | partly |
| 7 | Progress with Cancel | exists |
| 8 | Downloads: both surfaces, height above ground, uncertainty (GeoTIFF), 3D model (GLB), the scene as one offline file | exists, uncertainty needs the final model |
| 9 | Check against your own reference: RMSE, mean error, bias, correlation, map of the differences | exists |
| 10 | Slider between our surface, the plain elevation model and laser, on the same scene | new |
| 11 | Accuracy page: filter by landscape and by laser or SRTM, click a scene to open it in 3D | new, final numbers later |
| 12 | How it works, step by step on one scene | new |
| 13 | A link that opens a ready scene at exactly this view and tool | new |

### Second version
| # | Feature | Note |
|---|---|---|
| 14 | Recent results kept on the visitor's own device | nothing is sent anywhere |
| 15 | Works again without internet after the first visit | |
| 16 | List of buildings with height and probable error (GeoJSON, CSV) | also useful in the app |
| 17 | One-page report of a scene as PDF | |
| 18 | English and Hindi | texts to be checked by a person |
| 19 | Two linked views side by side | |
| 20 | Choose an open drone photo from a map | OpenAerialMap lets only its own site read its list, so this needs a relay |

**Left out:** accounts, a database, chat, traffic or population tools. They cost time and do not help either half of the marks.

## Where a visitor's own photo is worked on

| | A: in the visitor's browser | B: on a free Hugging Face GPU | C: ready scenes only |
|---|---|---|---|
| Photo leaves the computer | no | yes | nothing to upload |
| Cost | none | none, but each visitor gets about 2 GPU minutes a day without login | none |
| Can break on the day of the judging | hardly, it is only files | queue, limit, sleeping | hardly |
| Which network | only a small one: Small is 50 MB, Base about 195 MB in half precision | any | any |
| Speed | not measured yet. Graphics chip in Chrome and Edge, slower on the processor elsewhere | fast after the start | at once |
| Work | reading GeoTIFF and joining the elevation model are rewritten, and must give the same numbers as the Python program | the Python code stays | least |

**My pick, changed on 27 December: C first, then B.** The best network so far (C4b) is a file of 671 MB, which nobody will download
to try a page. A stays possible with the small network (C5, 50 MB), but then the website is less exact than the program (7.04 against
6.81 m on the judged average), and says so.

## Found while checking (27 December)
- Copernicus elevation cannot be read by a web page directly (its server does not allow it). A small free relay is needed, or the visitor gives a file.
- Files on Hugging Face can be read by a web page. So the model can lie there once it is published.
- ONNX Runtime's table names Chrome and Edge for the graphics chip. For Safari and Firefox it lists the processor. To be measured.
- Hugging Face: a free account older than 30 days can host two ZeroGPU Spaces. Ordinary computing Spaces now need a paid plan, static ones are free.
- The app must stay complete without the website. ISRO asks for one application.

## Order
1. Approve this plan. 2. Look: two or three designs to choose from. 3. Site with ready scenes, accuracy, how it works.
4. Trial: S4 in the browser, measure speed and compare the numbers with Python. 5. Your own photo. 6. Test on phone, laptop,
slow connection. 7. Going online: needs Shourya's yes, and so does publishing the model.
