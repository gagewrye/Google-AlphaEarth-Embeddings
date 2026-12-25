"""Write the 8-class table into each labels.tif as a GEOAPP_CLASSES item, and as class_map.json."""
import json, sys, glob
import rasterio
NAMES = ["mangrove", "other tree", "low vegetation", "water", "bare soil / mud", "building", "road / impervious", "car"]
COL = [(0, 128, 96), (34, 100, 34), (170, 210, 90), (40, 110, 220), (200, 170, 120), (220, 40, 40), (120, 120, 120), (250, 220, 0)]
table = [{"value": i, "name": n, "colour": "#%02x%02x%02x" % c} for i, (n, c) in enumerate(zip(NAMES, COL))]
root = sys.argv[1]
json.dump(table, open(f"{root}/class_map.json", "w"), indent=1)
for p in sorted(glob.glob(f"{root}/Zone_*/labels.tif")):
    with rasterio.open(p, "r+") as d:
        d.update_tags(GEOAPP_CLASSES=json.dumps(table))
    with rasterio.open(p) as d:
        print(p, d.nodata, json.loads(d.tags()["GEOAPP_CLASSES"])[0])
