#!/bin/bash
# Round nine, after E5 (OEM + 0.3 m drone crops) came out best: firm it up with seeds 3-4 (and E4 seeds 3-4, which
# had a dead building seed), and test a smaller external share for the E5 mix (12.5% + 12.5%).
cd "$(dirname "$0")/.." || exit 1
bash diag_external/queue_e4.sh "oem=0.25,drone03=0.25" e5more "E5 extra seeds: OpenEarthMap 25% + training chunks at 0.3 m 25%; seeds 3-4 to firm up the comparison with E0." "3 4"
bash diag_external/queue_e4.sh "drone03=0.25" e4more "E4 extra seeds: training chunks at 0.3 m (25% of crops); seeds 3-4 (E4 seed 1 lost the building class)." "3 4"
bash diag_external/queue_e4.sh "oem=0.125,drone03=0.125" e5s12 "E5 share test: OpenEarthMap 12.5% + training chunks at 0.3 m 12.5% (instead of 25% + 25%); same step count."
echo "queue e5more done" >> logs/ext/eval.log
