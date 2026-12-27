# README: what to change when the final model is published

`code/README.md` is the real README and up to date (27 December 2026): real pictures, five samples, all files, Windows, India. The
old draft was replaced by this list. Do these edits in one commit, after the final test and the publishing.

| Place | Now | Then |
|---|---|---|
| Box under the first picture | "Work in progress ..." | delete |
| *Try it*, first line | "and a trained model file" | delete, and add: the first start fetches the model (@@MB@@) |
| *Try it*, commands | `git clone -b depthwizard/v2`, `--model your_model.safetensors` | without both, if `main` is equal |
| The two pictures and their caption | S4: 5.5 and 8.2 m | taken again with the final model, @@ |
| *How good is it so far?* | 12 Swiss validation scenes, S4 | the final test: 24 French scenes, by landscape, with ranges, also where we lose. @@ |
| *Limits*, tall things | about 7 m | @@ |
| *Limits*, straight from above | not noticed | what C5 and C10 show about leaning photos, @@ |
| *Limits*, India | Imphal and Kochi, S4 | the closed squares and Chamoli, @@ |
| List of buildings | 4 of 5 right, a third missing (S4) | measured again, @@ |
| *Credits* | Depth Anything V2 Small, GAMUS, swisstopo | the network that was chosen, and all sources of the final training: GeoNRW, the satellite set |
| Speed and memory | S4: seconds | if the large network is final: about 9 s more for 1000 x 1000 pixels on an M1, 32 s without graphics card, 3 GB of memory, 671 MB to fetch. Measured with random weights on 27 December, measure again |
| `docs/TECHNICAL.md`, `docs/REQUIREMENTS.md`, `src/pipeline.py` (`ABOUT_BUILDINGS`) | the same numbers | the same edits |

The pictures: `scripts.app` with the final model, sample *Old town on a hillside*, 1600 x 900.
