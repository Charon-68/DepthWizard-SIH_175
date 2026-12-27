# The website

One page that shows every step of the program on ready-made places. Each picture in it is an intermediate result of `src/pipeline.py`,
written by `export.py`. The built page lies in `../website/`, outside Git, because of its size.

```
python -m website.fetch                                   # sharp photos, elevation, laser heights
python -m website.export --model MODEL                    # runs the program on each place
python -m website.shrink                                  # light files, which the page loads in the background
python -m website.scores RUN_FOLDER                       # numbers of the accuracy part
cd website && npm ci && npm run build                     # the page
python -m http.server 8123 --directory ../../website      # look at it
```

- `scenes.json` lists the places with source and licence. None was used for training, none belongs to the final test.
- `export.sbatch` does the export on the cluster, for the largest network.
- `film/` makes the video from the same page: `voice.py` speaks (Kokoro-82M, Apache 2.0), `record.mjs` takes the pictures,
  `make.sh` puts both together.
- `node --test test/website.test.mjs` needs no installation.
