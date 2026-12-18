# Chip indexes of the Dec 16, 2026 pull

The footprints behind every regenerated number in this package (`../results/`), so the same
chips can be pulled again. Coordinates of public data only: no rasters, embeddings or weights.

| folder | from | made by |
|---|---|---|
| `chips/<region>/index.csv` | shared extraction, `data/chips` | `mangrove chips` (commit e46d9e5, `configs/default.yaml`) |
| `test/baja_north/index.csv` | `data/test/chips` | `mangrove --config configs/baja_test.yaml chips` |
| `temporal/<region>/index.csv` | `data/temporal` | `mangrove temporal-chips` (adds up to 100 `change` chips per region) |

Columns: `chip,kind,x0,y1,lon,lat,region,crs` (upper-left corner in the UTM grid of `crs`, 128 px
at 10 m). To pull chips at these footprints: `python ../chips_from_index.py --indexes chips
--data-dir <dir> --regions <regions>`.

Seven of the eleven `chips` indexes (mahakam, matang, mexico_pacific, niger_delta, papua, para,
rufiji) name the same chips at the same grid corners as the October originals on branch
`chip-indexes-original` (the files differ in bytes, so their sha256 does not match); everglades,
jamaica, mekong and sundarbans are not (0, 3, 0 and 0 of 300 footprints shared).
