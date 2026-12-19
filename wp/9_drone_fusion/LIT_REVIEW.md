# WP9 literature review: adding 10 m satellite context to 0.1 m drone segmentation

Written 2026-12-17, before any training run. (The bottleneck injection had been pencilled in
from the geometry in section 1 before the search finished; the search did not change it, and it
added the two designs it is compared against.) The question it serves: should a drone
mangrove segmenter (0.1 m RGB) also be given Sentinel-2 or the AlphaEarth annual embedding (both
10 m), where should that input enter the network, and what can go wrong with alignment.

**How to read the citations.** Every paper below was opened on its arXiv, publisher or index page
during this review. `[full]` means the full text (or most of it) was read; `[abstract]` means only
the abstract or the index record was seen, so the claim rests on the abstract. Nothing is cited
from memory alone. Things looked for and not found are listed at the end.

## 1. The geometry of the problem

At 0.1 m and 10 m the resolution ratio is 100:1. A 512 px drone tile is 51 m across: about 5 x 5
satellite pixels, 25 values per band. So the satellite input cannot draw a canopy edge. What it
can add is context the drone RGB lacks: near-infrared and short-wave bands, a year of
observations instead of one flight, and (for AlphaEarth) radar and a learned summary. Any gain
should therefore show up as fewer whole-patch mistakes (scrub or other trees called mangrove,
dark water or mud) and not as sharper edges.

## 2. Fusing very-high-resolution imagery with Sentinel-2

- **FLAIR** is the closest large benchmark: 0.2 m aerial patches of 512 px (102 m) paired with a
  40 x 40 px Sentinel-2 time-series patch, of which only about 10 x 10 pixels overlap the aerial
  patch. Its two-branch model (U-Net on the aerial image, U-TAE on the time series) adds the
  satellite features at every encoder level in two forms: cropped and interpolated to the aerial
  grid, and averaged over the patch and passed through an MLP as one vector. Aerial-only scores
  54.7 mIoU, the fused baseline 54.9 +- 0.7, and 56.9 +- 1.1 with all training enhancements. At
  a 50:1 ratio (0.2 m to 10 m) the gain is about 2 points with run-to-run noise near 1.
  Garioud, Gonthier, Landrieu, De Wit, Valette, Poupée, Giordano, Wattrelos (2023), "FLAIR: a
  Country-Scale Land Cover Semantic Segmentation Dataset From Multi-Source Optical Imagery",
  NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2310.13336 `[full]`
  The challenge data paper for the same setup: Garioud, De Wit, Poupée, Valette, Giordano,
  Wattrelos (2023), "FLAIR #2: textural and temporal information for semantic segmentation from
  multi-source optical imagery", arXiv:2305.14467. https://arxiv.org/abs/2305.14467 `[abstract]`
- **FLAIR-HUB** extends this to six aligned modalities over 2,528 km2; the authors report that
  getting a gain from multimodal fusion remains hard.
  Garioud, Giordano, David, Gonthier (2025), "FLAIR-HUB: Large-scale Multimodal Dataset for Land
  Cover and Crop Mapping", arXiv:2506.07080. https://arxiv.org/abs/2506.07080 `[abstract]`
- **M3Fusion** is an early two-branch model joining a 10 m Sentinel-2 time series with one
  very-high-resolution image by concatenating per-branch features.
  Benedetti, Ienco, Gaetano, Osé, Pensa, Dupuy (2018), "M3Fusion: A Deep Learning Architecture for
  Multi-{Scale/Modal/Temporal} satellite data fusion", arXiv:1803.01945.
  https://arxiv.org/abs/1803.01945 `[abstract]`
- **Early against late fusion.** On urban aerial data, early fusion learns better joint features
  but is more sensitive to a bad or missing modality, and late fusion recovers better from an
  ambiguous one.
  Audebert, Le Saux, Lefèvre (2018), "Beyond RGB: Very High Resolution Urban Remote Sensing With
  Multimodal Deep Networks", ISPRS Journal of Photogrammetry and Remote Sensing.
  https://arxiv.org/abs/1711.08681 `[abstract]`
  A general "what, where and how to fuse" comparison of five fusion architectures:
  Hong, Gao, Yokoya, Yao, Chanussot, Du, Zhang (2020), "More Diverse Means Better: Multimodal Deep
  Learning Meets Remote Sensing Imagery Classification", IEEE TGRS.
  https://arxiv.org/abs/2008.05457 `[abstract]`
- **Mixed-resolution pretrained encoders** (OmniSat, AnySat) align aerial images with Sentinel
  time series in self-supervised pretraining. They are a possible later backbone, not a fusion
  recipe for a fixed drone model.
  Astruc, Gonthier, Mallet, Landrieu (2024), "OmniSat: Self-Supervised Modality Fusion for Earth
  Observation", ECCV. https://arxiv.org/abs/2404.08351 `[abstract]`
  Astruc, Gonthier, Mallet, Landrieu (2024), "AnySat: One Earth Observation Model for Many
  Resolutions, Scales, and Modalities", arXiv:2412.14123. https://arxiv.org/abs/2412.14123 `[abstract]`
- **UAV with satellite in practice.** A review sorts UAV and satellite studies into comparison,
  multiscale explanation, model calibration and data fusion, and finds fusion the least used.
  Alvarez-Vanhard, Corpetti, Houet (2021), "UAV & satellite synergies for optical remote sensing
  applications: A literature review", Science of Remote Sensing 3:100019.
  https://doi.org/10.1016/j.srs.2021.100019 `[abstract]`
  For mangroves the usual pattern is the UAV as a label or calibration bridge to Sentinel-2, as in
  Wang, Wan, Liu, Su, Guo, Qiu, Wu (2020), "Estimating aboveground biomass of the mangrove forests
  on northeast Hainan Island in China using an upscaling method from field plots, UAV-LiDAR data
  and Sentinel-2 imagery", Int. J. Applied Earth Observation and Geoinformation 85:101986.
  https://doi.org/10.1016/j.jag.2019.101986 `[abstract]`
  **Correction (2026-12-18).** The first version of this review said we had found no mangrove
  paper that feeds UAV and satellite imagery into one network. That was wrong: the lab that
  collected our drone data published one, described next. What remains true is narrower: we
  found no mangrove or wetland paper that fuses UAV imagery with a satellite input in a
  *segmentation* network (output at the drone's resolution), none that uses free 10 m inputs or
  a foundation-model embedding for it, and none that tests such a fusion on a held-out site.
- **Hicks et al. (2020), the direct precedent.** Hicks, Kastner, Schurgers, Hsu, Aburto (2020),
  "Mangrove Ecosystem Detection using Mixed-Resolution Imagery with a Hybrid-Convolutional
  Neural Network", Tackling Climate Change with Machine Learning workshop at NeurIPS 2020.
  https://www.climatechange.ai/papers/neurips2020/23 `[full; 4 pages plus references]`. The
  longer account is S. D. Hicks (2023), "Remote Sensing of Mangroves using Machine Learning
  based on Satellite and Aerial Imagery", MS thesis, UC San Diego.
  https://escholarship.org/uc/item/4pf2f7tr `[full text extracted and the fusion chapters read:
  sections 3.3-3.4, 4.1, 5, 6.2, 6.3, 7; figures not seen]`.
  - *What it does.* 3 cm RGB orthomosaics from a Phantom 4 Pro over mangroves near La Paz and
    Puerto San Carlos, Baja California Sur (the same region and campaign as our Baja chunks),
    paired with 3 m PlanetScope Dove imagery: R, G, B, NIR plus NDVI and NDWI per pixel (paper
    p. 2). The drone imagery is cut into tiles the size of one PlanetScope pixel, 85 x 85 px
    (thesis p. 46). A pretrained EfficientNet-b0 extracts features from the tile, one dense
    layer takes the six satellite values, the two outputs are concatenated into another dense
    layer and two sigmoid outputs (paper pp. 2-3, thesis pp. 25-26). It is a **tile
    classifier**: one mangrove / not-mangrove decision per 3 m cell, not a segmentation.
  - *Labels and scoring.* Tiles that contain both classes are removed and a tile takes the
    class of the polygon its centre falls in (thesis p. 46), so only pure tiles are trained on
    and scored. Mean IoU and accuracy over 5-fold cross-validation "for all methods" (paper pp.
    3-4): hybrid 0.953 IoU / 0.967 accuracy, drone-only EfficientNet-b0 0.898 / 0.954, random
    forest on the PlanetScope bands plus NDVI 0.824, on NDVI alone 0.730, Global Mangrove Watch
    labels 0.662 (paper Table 1; the thesis gives the same two CNN rows). RMSprop, binary
    cross-entropy, 30 epochs with the best epoch kept (thesis p. 47).
  - *The headline number, checked (2026-12-18).* Hybrid 0.953 against drone-only 0.898 mean IoU,
    in both sources: paper Table 1, p. 4 (hybrid 0.953 / 0.967 accuracy, EfficientNet-b0 CNN
    0.898 / 0.954), and thesis Table 3, printed p. 49 (PDF p. 64; same two rows). The abstract
    rounds it to "a 95% intersection over union (IOU) score". The value 0.949 appears in neither
    document. The two differ only in the Global Mangrove Watch row: 0.662 IoU / 0.794 accuracy in
    the paper, "2020 GMW Labels" 0.621 / 0.719 in the thesis. The paper gives no tile size and
    no rule for mixed tiles; both come from the thesis (p. 46).
  - *What it does not say.* How the folds were drawn for the hybrid model (for the satellite-only
    models the thesis says a different 20% of the data each fold, p. 40, which reads as random;
    nothing indicates folds by site); how many training runs or seeds; any measurement of
    drone-to-satellite registration; any test on a site left out of training; any control
    showing that the model reads the satellite input rather than gaining from added capacity.
  - *How it differs from this package.* Their ratio is the same as ours (3 cm to 3 m against
    0.1 m to 10 m, both 100:1), but each of their tiles sees exactly one satellite pixel and
    produces one label, where our network segments a 51 m tile at 0.1 m using a 5 x 5 pixel
    satellite patch. Their satellite input is commercial 4-band imagery; ours are free. Their
    evaluation is within-region cross-validation on pure tiles; ours holds out whole sites and
    scores every labelled pixel, edges included.
  - *What they proposed next.* The thesis (section 7.2, p. 53) names replacing the tile CNN in
    the hybrid model with a segmentation network such as U-Net or DeepLabV3, so that the output
    has the drone's resolution, as future work; it was not done there. The thesis also says the
    hybrid model was not run on the Jamaica data because the drone imagery there is incomplete
    and of lower quality (section 6.3, p. 52). The fused U-Net in this package is, in effect,
    that proposed next step, run on both regions.
  - We reimplemented their design as a baseline; see the README, "Baseline: the Hicks et al.
    hybrid CNN".

## 3. Where to inject the coarse input

Four places, from most to least expensive:

1. **Input: upsample and concatenate ("full channels").** The satellite bands are resampled to
   the drone grid and stacked with RGB, so every encoder layer processes them at full resolution.
   Simple, but at 100:1 it spends 0.1 m convolutions on a signal that is constant over 100 px,
   and the first layer has to learn that 64 smooth channels sit beside 3 sharp ones.
2. **Deep feature map ("bottleneck").** A ResNet's last stage has stride 32, which is 3.2 m per
   cell at 0.1 m: about three cells per satellite pixel, so this is where the two grids nearly
   match. The satellite map is sampled at those cells, projected with a 1 x 1 convolution and
   mixed in. FLAIR's cropped-and-interpolated path is this idea applied at every level.
3. **Conditioning on a vector (FiLM).** The satellite input is averaged over the tile and a small
   MLP turns it into a per-channel scale and offset for a feature map. It uses no position inside
   the tile at all, so it cannot be hurt by sub-tile misregistration; FLAIR's pooled-vector path
   is a close relative.
   Perez, Strub, de Vries, Dumoulin, Courville (2018), "FiLM: Visual Reasoning with a General
   Conditioning Layer", AAAI. https://arxiv.org/abs/1709.07871 `[abstract]`
   In a segmentation U-Net, conditioned on metadata: Lemay, Gros, Vincent, Liu, Cohen, Cohen-Adad
   (2021), "Benefits of Linear Conditioning with Metadata for Image Segmentation", MIDL.
   https://arxiv.org/abs/2102.09582 `[abstract]` (medical imaging; gains of 5 Dice points, more
   with few labels). We found no remote-sensing segmentation paper that uses FiLM as such.
4. **Output: late fusion or prior-as-mask.** A coarse map gates or reweights the drone logits. An
   example of the prior-as-mask form for mangroves (elevation and coastal-distance mask plus a
   low-tide composite feeding a U-Net, at 2 m, no UAV): Sun, Jiang, Ling, Zhong, Zhang, Song, Xiao
   (2023), "Using Multisource High-Resolution Remote Sensing Data (2 m) with a
   Habitat-Tide-Semantic Segmentation Approach for Mangrove Mapping", Remote Sensing 15(22):5271.
   https://www.mdpi.com/2072-4292/15/22/5271 `[full]`

## 4. Foundation-model embeddings as a side input

- **AlphaEarth Foundations.** 64-dimensional unit-length embeddings at 10 m, released as annual
  layers ("from 2017 through 2024" in the paper; the Earth Engine collection served 2017 to 2024
  for our sites). Inputs are Sentinel-2, Landsat, Sentinel-1 and others. The model takes no
  coordinates. Brown, Kazmierski, Pasquarella and 16 others (2025), "AlphaEarth Foundations: An
  embedding field model for accurate and efficient global mapping from sparse label data",
  arXiv:2507.22291. https://arxiv.org/abs/2507.22291 `[full for the first 100,000 characters of
  the HTML, which includes the method and results sections; the supplement was not read to the end]`
- **The closest experiment to ours** injects AlphaEarth embeddings into a Mask2Former / ResNet-50
  on 4 m RGB (GID24, 512 px patches): an additive bias on encoder self-attention at every stage
  plus a concatenate, 1 x 1 convolution and residual add in the decoder. Reported mIoU: image
  only 39.1, a plain dual encoder 42.3, their method 50.0. It argues against early concatenation
  but does not run it as a baseline, the ratio is 2.5:1 and not 100:1, and it is an unreviewed
  preprint whose baseline numbers differ between two of its tables.
  Lyu, Yang, Cai, Hu, Lu, Qiu, Dong (2026), "Structure-Semantic Decoupled Modulation of Global
  Geospatial Embeddings for High-Resolution Remote Sensing Mapping", arXiv:2604.19591.
  https://arxiv.org/abs/2604.19591 `[full]`
- **Other precomputed embeddings** that could stand in for AlphaEarth: location embeddings
  (Klemmer, Rolf, Robinson, Mackey, Rußwurm (2023), "SatCLIP: Global, General-Purpose Location
  Embeddings with Satellite Imagery", arXiv:2311.17179. https://arxiv.org/abs/2311.17179
  `[abstract]`), open pixel-wise Sentinel-1/2 embeddings (Feng, Atzberger, Jaffer et al. (2025),
  "TESSERA: Temporal Embeddings of Surface Spectra for Earth Representation and Analysis",
  arXiv:2506.20380. https://arxiv.org/abs/2506.20380 `[abstract]`), and random convolutional
  features (Rolf, Proctor, Carleton, Bolliger, Shankar, Ishihara, Recht, Hsiang (2021), "A
  generalizable and accessible approach to machine learning with global satellite imagery",
  Nature Communications. https://arxiv.org/abs/2010.08168 `[abstract]`). Not tested here.

## 5. Alignment problems

**Co-registration.** Sentinel-2 geolocation without refinement was measured at about 10 to 12 m
against a 20 m specification, and the specification for products refined with the Global
Reference Image is 12.5 m (95% circular error), with about 8 m measured over Europe at the time.
Gascon, Bouzinac, Thépaut and others (2017), "Copernicus Sentinel-2A Calibration and Products
Validation Status", Remote Sensing 9(6):584. https://www.mdpi.com/2072-4292/9/6/584 `[full for the
first third]`. The reference image itself: Gaudel, Languille, Delvit, Michel, Cournet, Poulain,
Youssefi (2017), "Sentinel-2 Global Reference Image Validation and Application to Multitemporal
Performances and High Latitude Digital Surface Model", ISPRS Archives XLII-1/W1:447-454.
https://isprs-archives.copernicus.org/articles/XLII-1-W1/447/2017/ `[abstract; it gives no
accuracy figure]`. Drone orthomosaics made without ground control are off by 0.6 m to more than
3 m with consumer GNSS and by centimetres with RTK: Kalacska, Lucanus, Arroyo-Mora, Laliberté,
Elmer, Leblanc, Groves (2020), "Accuracy of 3D Landscape Reconstruction without Ground Control
Points Using Different UAS Platforms", Drones 4(2):13. https://www.mdpi.com/2504-446X/4/2/13
`[full for the first two thirds]`; Štroner, Urban, Reindl, Seidl, Brouček (2020), "Evaluation of
the Georeferencing Accuracy of a Photogrammetric Model Using a Quadrocopter with Onboard GNSS
RTK", Sensors 20(8):2318. https://pmc.ncbi.nlm.nih.gov/articles/PMC7219658/ `[full]`.
So an error of up to one satellite pixel (100 drone pixels) between the two sources is expected
and is mostly the satellite's. The classic result on what that costs is that change detection
needs registration better than a fifth of a pixel to keep error under 10%: Dai, Khorram (1998),
"The effects of image misregistration on the accuracy of remotely sensed change detection", IEEE
TGRS 36(5):1566-1577. https://doi.org/10.1109/36.718860 `[abstract]`. We could not open ESA's
current data-quality reports, so we quote no newer Sentinel-2 figure. Our own measured offsets
are in the README.

**Date and tide.** A drone flight is one moment at one tide; a Sentinel-2 composite and an annual
embedding mix many. With one classifier, mapped mangrove area at one site was 594 ha from a
high-tide image and 861 ha from a low-tide one: Xia, Qin, Li, Huang, Su (2018), "Mapping Mangrove
Forests Based on Multi-Tidal High-Resolution Satellite Imagery", Remote Sensing 10(9):1343.
https://www.mdpi.com/2072-4292/10/9/1343 `[full]`. Composites built from water-index percentiles
are one way to pin the tide: Xia, He, Qin, Xing, Xiao (2022), "An Improved Submerged Mangrove
Recognition Index-Based Method for Mapping Mangrove Forests by Removing the Disturbance of Tidal
Dynamics and S. alterniflora", Remote Sensing 14(13):3112.
https://www.mdpi.com/2072-4292/14/13/3112 `[full]`. Our drone labels mark canopy, which the tide
does not move, so tide enters here only through the satellite input.

**Shortcut learning.** A satellite vector that is nearly constant over a tile also identifies
where the tile is. If test tiles sit beside training tiles, a model can look the answer up by
location. Random splits overstate skill badly when data are spatially autocorrelated: R2 0.53
under random cross-validation against 0.14 under spatial cross-validation for a pan-tropical
biomass map, where coordinates alone did about as well as the predictors (Ploton, Mortier,
Réjou-Méchain and others (2020), "Spatial validation reveals poor predictive performance of
large-scale ecological mapping models", Nature Communications 11:4540.
https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/ `[full]`); up to 28% inflation for drone tree
segmentation with CNNs (Kattenborn, Schiefer, Frey, Feilhauer, Mahecha, Dormann (2022),
"Spatially autocorrelated training and validation samples inflate performance assessment of
convolutional neural networks", ISPRS Open Journal of Photogrammetry and Remote Sensing 5:100018.
https://publikationen.bibliothek.kit.edu/1000156879 (DOI 10.1016/j.ophoto.2022.100018)
`[abstract, from the KIT repository record]`); and the general case for blocked
splits (Roberts, Bahn, Ciuti and others (2017), "Cross-validation strategies for data with
temporal, spatial, hierarchical, or phylogenetic structure", Ecography 40(8):913-929.
https://doi.org/10.1111/ecog.02881 `[abstract]`). Hence our splits: whole sites held out, and
within a site whole spatial clusters of chunks at least 100 m from any training chunk; plus a
control that trains with the satellite input of a random other tile.

**Mixed pixels.** A tile at a stand edge sees satellite pixels that are part mangrove, part
water. Bilinear sampling at 3.2 m cells smooths this but cannot undo it.

### Hypothesis (Gage): AlphaEarth is less sensitive to date and alignment than Sentinel-2

Prior evidence, checked against the AlphaEarth paper:

- *Date.* The paper says each embedding is a summary over a "valid period" set by a pair of
  conditioning timestamps, that the model "support[s] continuous time", and that it keeps
  "robustness to the noise and sparsity inherent to Earth imaging missions". The released layers
  are annual summaries. A flight-month Sentinel-2 composite is a seasonal snapshot by
  construction, so it should move more between seasons. Whether an annual embedding moves less
  from one *year* to the next than a same-season Sentinel-2 composite is not addressed: the paper
  evaluates change detection between two summary periods but makes no statement that embeddings
  of an unchanged place are stable across years.
- *Alignment.* The paper makes no claim about misregistration. It describes the encoder as mixing
  ViT-like spatial self-attention with a "precision" path of 3 x 3 convolutions and a final
  learned resampling, and gives no receptive-field size. An embedding pixel therefore carries
  information from its neighbourhood, and the inputs include coarser sensors resampled to 10 m.
  Both would make the embedding field smoother than Sentinel-2 reflectance, and a smoother field
  loses less when it is shifted. That is a statement about smoothness, not about any built-in
  correction, so the test must compare the autocorrelation of the two inputs at 10 to 30 m
  alongside the shift curves.
- Neither part of the hypothesis is established in the literature we found. The test: on trained
  fused models and on a satellite-only classifier, feed each input shifted by 1 and 2 pixels in
  four directions, and from other years (and, for Sentinel-2, the other season), and compare the
  IoU lost per input with seed noise.

## 6. Design chosen

**Main design: inject at the stride-32 feature map ("bottleneck").** The satellite map is
sampled bilinearly at the centres of the encoder's 3.2 m cells, projected by a 1 x 1 convolution
to 128 channels, concatenated with the 512-channel feature map, mixed by one 3 x 3 convolution
and added back as a residual. Reasons:

- It is where the grids nearly match (section 3), so nothing is upsampled 100 times.
- It keeps what little spatial layout a 5 x 5 pixel patch has, which a pooled vector throws away.
- It adds no input channels, so the drone encoder and its ImageNet weights are untouched and the
  extra cost is one small block at 1/1024 of the pixel count.
- The evidence that fusion at many levels is worth more than this is weak at our ratio: FLAIR's
  all-level fusion gains about 2 points at 50:1, inside two standard deviations of its seed noise.

**Compared against it, for AlphaEarth and for Sentinel-2:**

- **Full channels at the input** (upsample and concatenate), the design the cheap injection has
  to match.
- **FiLM on the same feature map** from the tile-averaged input: the cheapest form, and the one
  that should be least sensitive to misregistration, since it ignores position inside the tile.

All three share the encoder, decoder, schedule and loss. The cost of each (parameters,
multiply-adds, time, memory) is measured in the README.

**Alternative we would test second: late fusion.** (Its post hoc form, with no joint training,
was run later at a reviewer's request; see the README, "Does the network need to be fused at all?".
A jointly trained form joined just before the output, Hicks et al.'s hybrid applied per pixel, was
run in round four; see the README, "Baseline: the Hicks et al. hybrid CNN". The separately trained
form below, with the logit added, was not.) Train the satellite-only classifier
separately, upsample its mangrove logit and add it to the drone logit with a learned weight (or
feed it as one extra input channel). It is the design most robust to a bad auxiliary input
(Audebert et al.), it costs one channel instead of 64, and it lets the satellite branch be trained
on the far larger satellite-only label sets. It was left out because it changes two things at
once (a separately trained branch, and a different training set), which would not be a clean
comparison of arms.

## Looked for and not found

- A mangrove or wetland paper fusing UAV imagery and a satellite input in a segmentation network,
  or testing any UAV-satellite fusion on a held-out site. (An earlier version of this line
  claimed there was no such fusion paper at all; Hicks et al. 2020, section 2, is one. Our search
  had been phrased around Sentinel-2 and segmentation and missed a workshop paper on PlanetScope
  and tile classification.)
- A remote-sensing segmentation paper using FiLM proper to inject a coarse raster.
- Any test of satellite-context fusion at a ratio near 100:1, or a clean early-concatenation
  baseline for embedding injection.
- A current ESA figure for Sentinel-2 absolute geolocation after Collection-1 reprocessing (the
  ESA pages did not open). Search snippets suggest under 8 m; we do not rely on it.
- Publication venues for the arXiv-only entries above were not checked; they are cited as arXiv.

## Search log, round four (2026-12-18)

Searches and fetches made to check the Hicks et al. entry and the FLAIR ratio. No author or
person was contacted.

- `climatechange.ai/papers/neurips2020/23` (workshop page): title, authors, abstract ("a 95%
  intersection over union (IOU) score"), link to the PDF.
- `ccai-papers.s3.us-east-1.amazonaws.com/neurips2020/23/paper.pdf`: downloaded and the text
  extracted (5 pages incl. references). Table 1, p. 4: hybrid 0.953 / 0.967, EfficientNet-b0
  0.898 / 0.954, GMW 0.662 / 0.794, random forest (NDVI) 0.730 / 0.913, random forest (RGB/NIR +
  NDVI) 0.824 / 0.919. Figures were not looked at.
- `escholarship.org/uc/item/4pf2f7tr` (thesis record): the HTML page returned nothing readable
  and a direct download with curl was refused (HTTP 403); the PDF
  (`escholarship.org/content/qt4pf2f7tr/qt4pf2f7tr.pdf`, 74 PDF pages) came through a second
  fetcher and its text was extracted. Read: sections 6.2-6.3 and 7.2 (printed pp. 46-53),
  Table 3 (p. 49), the architecture description (pp. 25-26) and the survey dates (p. 28).
  Printed page = PDF page - 15. Figures were not looked at.
- 0.949 against 0.953: searched both extracted texts for "0.949"; it does not occur. 0.953
  occurs in the paper's Table 1 and the thesis's Table 3 and conclusion (p. 54).
- FLAIR: the ratio follows from the numbers already quoted above (0.2 m aerial, 10 m
  Sentinel-2), so 50:1; the earlier "20:1" was an arithmetic slip, corrected in sections 2 and 6.
