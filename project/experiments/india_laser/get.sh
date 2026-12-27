one(){ d=$1; f=atl03/$d.json; [ -s $f ] && return; for k in 1 2; do curl -s -f -m 170 -o $f.part "https://openaltimetry.earthdatacloud.nasa.gov/data/api/icesat2/atl03?date=$d&minx=93.892&miny=24.803&maxx=93.933&maxy=24.841&trackId=759&client=portal&outputFormat=json" && mv $f.part $f && echo "$d $(wc -c < $f)" && return; done; echo "$d failed"; rm -f $f.part; }
export -f one 2>/dev/null
printf '%s\n' 2018-11-16 2019-02-15 2019-05-17 2020-08-14 2020-11-13 2021-02-12 2021-08-13 2022-05-13 2022-08-12 2024-08-09 2025-11-07 | xargs -P 3 -I{} bash -c 'one {}'
