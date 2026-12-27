# Demo script, backup plan and hard questions

@@ marks what waits for the final model and its test. Numbers without @@ are measured with S4 on validation scenes.
Slides: `slides/DepthWizard_slides_DRAFT.pptx`.

## Before you leave home

1. On the demo laptop: `sh start.sh` once with internet. Then switch Wi-Fi off and run all five samples.
2. Copy to a memory stick: the repository, the model file (goes into the folder `models`), and the five
   finished `view.html` files. Each opens in Chrome by a double click, without Python or internet.
3. Record the 3 minutes below as a video, and put it on the stick too.
4. If you know the region of the judges' photos, download its elevation model at home (one GeoTIFF from
   Copernicus, SRTM or CartoDEM) and keep it on the stick.
5. Laptop on its charger. Close other programs: the network needs about 1 GB of memory (0.75 GB measured with S4). With the large network (C4b) 3 GB and
   about 9 s for each 1000 x 1000 pixels on an M1: start each sample once before the talk.

## Three minutes

| Time | Do | Say |
|---|---|---|
| 0:00 | Page is open. Point at the five samples | "One photo from above goes in, a surface model comes out. All of this runs on this laptop. The Wi-Fi is off." |
| 0:15 | Click *Old town on a hillside* | "This is St. Gallen in Switzerland. The network never saw this place." |
| 0:25 | While it works | "A depth network, trained further on laser heights, gives heights above ground. The hills come from a free 30 m elevation model. We join them." |
| 0:40 | The scene opens. Turn it, then *Fly* down a street | "The photo lies on the surface. Walls stand upright, the photo is never stretched over them." |
| 1:10 | Click the abbey roof | "Height above sea level, height above the ground nearby, and the slope. These are the numbers in the exported file, not of the drawing." |
| 1:25 | *Measure* across two streets | "A profile. Red is our estimate, blue is the laser." |
| 1:45 | Key 2, then key 1, then *Difference* | "This is the laser survey, this is ours. Blue is where we are too low. Tall towers are our weak spot, and we show it." |
| 2:05 | Scroll to the table under the view | "We always print the plain elevation model next to us. Against laser we are better. Against another coarse model like SRTM the plain one is better, because it does not show buildings either. So you always get both files, each with its score." |
| 2:20 | *Another photo*, *Imphal, Manipur* | "The same in India, from a drone photo. We have no laser survey here, so this shows a result, not its accuracy." |
| 2:35 | Point at the downloads: GeoTIFF, list of buildings, 3D model | "Heights for QGIS on the grid of the photo, a list of buildings for a map or a table, and a model for Blender or PowerPoint." |
| 2:50 | Stop | "A JPG without a place works too, then the heights are relative and we never write metres. May we try one of your photos?" |

If there is a minute more: *Land* (level ground that is wide enough) and *Flood* (where water would stand). Say each time
that it is a first look, and that nobody has measured how often it is right.

## If something fails

| Trouble | Do |
|---|---|
| No internet for the elevation model | Add your own elevation file or measured points under *Elevation and checking*. Without either, the app gives heights above ground after 10 seconds and says so |
| The app does not start | Open the five `view.html` files from the stick |
| No WebGL on the projector computer | The page shows the photo, and clicking still reads heights. Or show the video |
| The laptop fails | The video |
| A judge's file is refused | The message says why. Most likely it has no coordinates: type its metres per pixel |
| Strange heights on a judge's photo | Ask if it was taken from straight above and how large a pixel is. Say plainly that angled photos do not work |

## The ten hardest questions

1. **How wrong are your heights?** @@TEST@@ On average too low for tall things: @@TALL@@.
2. **Are you better than just using Copernicus?** Against laser, yes, in each of the four landscapes: @@.
   Against SRTM, no: 4.28 m for plain Copernicus, 5.60 m for S4 on the validation scenes, because SRTM does
   not show single buildings. For that case the program also saves the version with the large shapes only. @@FINAL@@
3. **Did you test in India?** Yes, and it is our weak spot so far. The laser satellite ICESat-2 gives single points there. On
   open ground the plain elevation model is closer than S4: 0.70 against 1.34 m in Imphal, 2.07 against 2.43 m near Kochi. On
   41 large roofs and closed crowns in Imphal S4 is closer (2.65 against 3.30 m). @@FINAL: closed squares in Kerala, Chamoli@@
4. **Isn't Copernicus doing all the work?** It gives the hills. It cannot give a house: its cells are 30 m
   wide. The part we add lowers the error against laser from 7.85 to 6.49 m on validation scenes (S4). The
   same network without our training gets 7.66 m, colours alone 7.74 m. @@FINAL@@
5. **You used a ready-made network. What is yours?** The training on heights in metres, one fixed ground
   scale, the join with the elevation model, the zero levels, the measurements, the 3D view.
   The network was made by others (Depth Anything V2 Small, Apache 2.0), as the problem statement suggests.
6. **What happens with 10 m pixels?** The photo still helps, but little: 0.2 m on photos that we reduced to 10 m, 1.0 m at 5 m,
   1.4 m at 0.5 m. We had no photo of a real 10 m sensor with laser heights. @@FINAL@@
7. **How do you know the zero levels are right?** We compared the conversion with test points published by the
   agency that made the sea level models. In India it is within 0.16 m.
8. **Why should I trust the training data?** We found faults in it and wrote them down: the pixel size in the
   GAMUS paper is wrong (0.25 m, not 0.33 m), and buildings are missing in some tiles. Those are left out. In Philadelphia we found
   strips of invented heights in 962 of 2,178 tiles, which the final training does not use.
9. **Can it be used in a flood?** Only to look at. Errors of several metres are larger than most floods are
   deep. The flood view says that it is an illustration.
10. **What if the photo is taken at an angle?** Then the heights are wrong and the program does not notice.
    ISRO said the test photos look straight down. @@FINAL: the new networks have
    seen angled photos and can tell the lean@@
