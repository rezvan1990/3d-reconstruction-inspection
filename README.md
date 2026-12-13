# Multi-view reconstruction and 3D inspection

The headline reconstruction is the ETH3D relief, twenty calibrated DSLR views, long edge 640. A plane-sweep is filled, per 64 px tile, with Depth Anything V2 small where a least-squares scale and shift land within 40 mm of the sweep, and a neighbor agrees. On the laser z-buffer for those cameras, voxel 10 mm:

| | Median accuracy | Median completeness | Chamfer | F at 20 mm | Points | s |
| --- | --- | --- | --- | --- | --- | --- |
| Relief, plane-sweep | 14.4 mm | 33.2 mm | 420.2 mm | 0.471 | 216589 | 17.67 |
| Relief, sweep plus Depth Anything fill | 17.2 mm | 21.7 mm | 402.6 mm | 0.518 | 492724 | 25.05 |

Precision at 20 mm is 0.563 and recall is 0.480. F at 10 mm is 0.270, at 50 mm is 0.720. The same-run pipes sweep, which is the previous headline, is kept below so the gain is on one cloud. Every new number is from `results/round2.json`. The first-round rows are still in `results/summary.json`. Python 3.12.3, NumPy 2.2.6, OpenCV 4.11.0, onnxruntime 1.23.2, a 4-core Xeon, no GPU. Seed 0.

## Problem

ETH3D publishes undistorted images, a COLMAP calibration in the laser frame, and the laser with a Meshlab alignment. Distances below are millimetres. The files are metres.

Three training scenes are in the tables.

- **relief**, DSLR, 20 of the images, long edge 640. This is the object-scale scene: a sculpture, with a public laser scan. I wanted a few DTU scans for this. The sample-set URL did not answer, the training archive is about 20 GB, and the scan9 archive that did download has images and cameras and no structured-light cloud. Relief is the laser scene I could actually score.
- **pipes**, DSLR, all 14 images, long edge 640. This is the scene the first headline was measured on.
- **delivery_area**, rig camera 5 only. Those rows are the first round and were not re-run.

The reference for a run is a z-buffer of the laser in that run's cameras, on a 320 px grid, then a voxel average at 10 mm (20 mm on delivery). It is not the official ETH3D occlusion mask. Accuracy is the mean nearest-neighbour distance from the reconstruction to that reference. Completeness is the mean the other way. Chamfer is half the sum of the two means. The medians are in the tables because the mean is the empty tail. F-score at a threshold τ is the harmonic mean of precision and recall at τ.

## Method

The main rows use the ETH3D extrinsics. No similarity is applied. SfM is one pipes ablation: SIFT, essential matrix from the known intrinsics, incremental resection, and a similarity fit to the camera centers only.

The plane-sweep (Collins, 1996) tests fronto-parallel planes. Neighbors are the nearest cameras whose optical axes are within 40 degrees. Depths are spaced in inverse depth. A pixel is kept when the best NCC beats the runner-up by 0.02, and it is dropped unless it reprojects into the nearest neighbor within 2 px.

Depth Anything V2 small is `models/depth_anything_v2_small.onnx`, sha256 `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c`, run in onnxruntime on CPU. The long side is 518 px and both sides are multiples of 14. The output is relative depth. Each 64 px tile with at least 30 sweep pixels gets its own scale and shift onto the sweep. A tile is rejected when the median residual on those pixels is above 40 mm. A new pixel is kept only when at least one neighbor agrees within 2 px and 3% of depth. Sweep pixels are left as they are. The clouds are averaged in a 10 mm voxel. That is a voxel union. The sweep is not replaced by a volume average of the monocular depth.

Registration is FPFH, then several RANSAC hypotheses at least 20 degrees apart, each refined by coarse-to-fine point-to-plane ICP. The plate also scores 180 degree turns about the target's principal axes, because a flip of the flat face still matches most of the points. When the inlier ratio is at least 0.45, the smaller 90th-percentile residual wins. Below that, the higher inlier ratio wins. One more start is the pose as given. Its first ICP threshold opens to the median gap between the clouds, and never past twice the RANSAC threshold.

## What I added

The pieces are standard. The measurements are this run.

- Calibrated poses for the scores. SfM is reported beside them, and a failed similarity stays out of the headline.
- A per-tile scale and shift of Depth Anything onto the sweep, a geometric check on the new pixels, and the same geometric check the sweep already applies to its own pixels.
- Relief, as an object with a laser scan, in millimetres.
- The plate again, eight seeds, defects from 0.5 mm to 5 mm, after the registration change. Clean plates included.
- The pipes cloud, rotated by 12 degrees and translated by (0.25, −0.15, 0.08) m, registered back to the z-buffer.

## Results

### Before and after

The previous headline is the calibrated pipes plane-sweep, 14 views, 640 px, from `results/summary.json`. The same configuration, run again for this round, reproduced that cloud: 49211 points, the same medians, the same F-score, 15.37 s.

| Cloud | Median acc. | Median comp. | Chamfer | F at 20 mm | Recall at 20 mm | Points |
| --- | --- | --- | --- | --- | --- | --- |
| Pipes sweep, previous headline | 18.4 | 152.0 | 279.0 | 0.217 | 0.137 | 49211 |
| Pipes sweep, this run | 18.4 | 152.0 | 279.0 | 0.217 | 0.137 | 49211 |
| Pipes, sweep plus Depth Anything fill | 16.4 | 151.7 | 249.8 | 0.314 | 0.217 | 150429 |
| Relief sweep | 14.4 | 33.2 | 420.2 | 0.471 | 0.375 | 216589 |
| Relief, sweep plus Depth Anything fill | 17.2 | 21.7 | 402.6 | 0.518 | 0.480 | 492724 |

On pipes the F-score at 20 mm goes from 0.217 to 0.314, and the median accuracy from 18.4 mm to 16.4 mm. The median completeness stays at 152 mm. The recall at 20 mm goes from 0.137 to 0.217, which is where the F-score comes from. The Chamfer mean falls from 279.0 mm to 249.8 mm because the mean accuracy falls from 108.9 mm to 64.0 mm. The mean completeness goes from 449.1 mm to 435.7 mm.

On relief the fill is the row I would ship. Median completeness goes from 33.2 mm to 21.7 mm. The median accuracy goes from 14.4 mm to 17.2 mm: the added points sit a little farther from the laser than the sweep points. The Chamfer mean stays near 400 mm because the mean completeness is still the unseen part of the z-buffer.

![Relief input and the fused depth](assets/fused_depth.png)

![Relief cloud](assets/turntable.gif)

![Signed distance to the relief laser, ±50 mm](assets/heatmap.gif)

`assets/reconstruction.ply` is 120000 of the 492724 relief points, 2.2 MB, positions in metres, `deviation` the signed distance in metres. On that decimated file the median absolute deviation is 15.1 mm, the RMSE is 151.0 mm, the fraction beyond 20 mm is 0.395, and the fraction beyond 50 mm is 0.141. [docs/viewer.html](docs/viewer.html) loads it with three.js. From the repo root, `python -m http.server` and open `docs/viewer.html`.

### Pipes, same poses, denser cloud

Fourteen views, calibrated, 640 px, voxel 10 mm.

| Method | Median acc. | Median comp. | Chamfer | F at 20 mm | F at 50 mm | Points | s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Plane-sweep | 18.4 | 152.0 | 279.0 | 0.217 | 0.392 | 49211 | 15.37 |
| Sweep plus Depth Anything fill | 16.4 | 151.7 | 249.8 | 0.314 | 0.426 | 150429 | 19.67 |

At 20 mm the fill has precision 0.566 and recall 0.217. The sweep has precision 0.523 and recall 0.137. The fill kept 490845 hole pixels before the voxel average. Tiles whose sweep residual exceeded 40 mm were not used, so the blank wall, which has no sweep anchors, stays empty. That is why the completeness median does not move.

### Where SfM stands, on the same pipes images

Seed reset, 64 depth planes, the same sweep. Seven of fourteen cameras registered. Median reprojection 0.261 px. The similarity on the camera centers has scale 0.236, median rotation 5.3 degrees, and center RMSE 18.1 mm. After that map the dense cloud has median accuracy 97.9 mm, median completeness 773.4 mm, Chamfer 749.1 mm, and F at 20 mm of 0.021. 29653 points, 9.99 s. This is the same failure as the first-round SfM row. Reprojection inside the model is a fraction of a pixel. The similarity to the ETH3D centers is not a reconstruction, so those poses are not in the headline.

The first-round delivery trajectory is the same kind of failure, and it was not re-run. At 40 views the fitted scale in `results/summary.json` is 0.006 and the rotation is 164 degrees. The median of 34934 mm is the cloud after that fit.

### Plate, known defects

The plate is 120×80×10 mm with a boss of radius 8 mm, sampled at 1.5 mm. A trial adds Gaussian noise of 0.15 mm, a rotation within ±20 degrees, and a translation within ±12 mm, then the multi-hypothesis registration, with the symmetry turns on. Eight seeds. Sizes 0.5, 1, 2, 3, and 5 mm. A hit is a cluster whose centroid lands within the defect radius plus 4 mm. Dent and bump radius is `max(3 mm, 2 × depth)`. Missing radius is the size itself. 128 trials. Median time 3.13 s.

Clean plates, no defect: rotation error 0.013, 0.018, 0.037, 0.130, 0.078, 0.048, 0.022, and 0.165 degrees. Zero clusters at 0.5, 1, 2, and 4 mm. The first round, five seeds, had two flips of 179.98 and 179.95 degrees, and those two raised a cluster at every tolerance (`results/defects.json`).

Hits out of 8:

| Kind | Size mm | 0.5 mm tol | 1 mm | 2 mm | 4 mm |
| --- | --- | --- | --- | --- | --- |
| Dent | 0.5 | 0 | 0 | 0 | 0 |
| Dent | 1 | 0 | 0 | 0 | 0 |
| Dent | 2 | 0 | 0 | 0 | 0 |
| Dent | 3 | 8 | 8 | 0 | 0 |
| Dent | 5 | 8 | 8 | 8 | 6 |
| Bump | 0.5 | 0 | 0 | 0 | 0 |
| Bump | 1 | 0 | 0 | 0 | 0 |
| Bump | 2 | 3 | 0 | 0 | 0 |
| Bump | 3 | 8 | 8 | 0 | 0 |
| Bump | 5 | 8 | 8 | 8 | 4 |
| Missing | 0.5 | 0 | 0 | 0 | 0 |
| Missing | 1 | 0 | 0 | 0 | 0 |
| Missing | 2 | 0 | 0 | 0 | 0 |
| Missing | 3 | 7 | 7 | 0 | 0 |
| Missing | 5 | 8 | 8 | 8 | 0 |

A 5 mm dent is 8/8 at a 2 mm tolerance and 6/8 at 4 mm. A 3 mm dent is 8/8 at 1 mm and 0/8 at 2 mm. Defects of 2 mm and under are not detected, except 3 of 8 bumps of 2 mm at the 0.5 mm tolerance. The noise is 0.15 mm. The clean-plate rotation is under 0.2 degrees. The miss is the depth of the lobe against the tolerance, and the cluster size, not a flipped pose.

![Dent detection against depth and tolerance, eight seeds](assets/defect_detection.png)

### Pipes, a known 12 degree motion

The fused pipes cloud was rotated by 12 degrees about a random axis (seed 0) and translated by (0.25, −0.15, 0.08) m, then registered to the z-buffer of the laser in those cameras. Voxel 50 mm, FPFH radius 200 mm, RANSAC threshold 150 mm, fine threshold 40 mm. Seven hypotheses, 4.55 s.

Recovered rotation error 0.141 degrees. Recovered translation error 15.6 mm. RMSE 0.098 m. Inlier ratio 0.421 at 40 mm. The 90th percentile residual is 0.715 m. The registrar's own flag stays false, because that flag requires an inlier ratio of at least 0.45. The first round, on the sweep against the laser surface, reported a rotation error of 176.5 degrees, RMSE 0.753 m, and inlier ratio 0.125, and its flag was true because the old threshold was 0.05 (`results/summary.json`).

The hypothesis that recovered this motion is the coarse-to-fine ICP from the perturbed pose. The FPFH hypotheses are scored as well. On this repetitive pipe run they are not the ones that landed.

## First round, still in summary.json

Delivery, calibrated plane-sweep, camera 5. Median accuracy stays near 70 mm as the view count goes from 10 to 40. Median completeness goes 330.5, 129.2, 72.8 mm, and F at 100 mm goes 0.224, 0.497, 0.597. MiDaS v2.1 small with a single scale and shift, 20 calibrated views, has median accuracy 628.8 mm. Those rows were not recomputed. The figures `assets/views_ablation.png`, `assets/resolution.png`, `assets/features.png`, `assets/pipes_comparison.png`, and `assets/pipes_midas.png` are that run.

A textured box with true poses, six cameras, the same sweep: median accuracy 3.87 mm, median completeness 150.1 mm, F at 5 mm of 0.209, 0.89 s. The completeness median is the back of the box.

## Running it

`make demo` builds a four-view box with known poses and writes `outputs/demo/turntable.gif`. It does not read ETH3D and it does not write `results/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make demo
```

`python -m recon3d.evaluate` is the first-round grid. `python -m recon3d.round2` is the run that wrote `results/round2.json` and refreshed `assets/turntable.gif`, `assets/heatmap.gif`, `assets/reconstruction.ply`, `assets/fused_depth.png`, and `assets/defect_detection.png`. It expects the ETH3D training archives unpacked under `data/eth3d/raw/` and the Depth Anything file at `models/depth_anything_v2_small.onnx`. Neither file is in the repository.

```bash
docker compose up --build
curl -s localhost:8000/health
```

The API is on port 8000, Gradio on 7860, Streamlit on 8501.

`POST /reconstruct` takes a zip of images, keeps at most 6, scales the long edge to 320, and uses a pinhole prior. The JSON has the registration count, the median reprojection, the timings, and a base64 PLY. There is no laser in the request, so there is no Chamfer distance.

`POST /inspect` takes two PLY files and a tolerance in the same unit as the coordinates. If the out-of-tolerance fraction exceeds `max_fraction` (default 0.02) or a cluster is found, it appends a JSON line to `INSPECT_ALERT_LOG`. If `INSPECT_WEBHOOK_URL` is set, it also POSTs the event.

`GET /savings` multiplies two wall-clock times from `results/summary.json` by the query arguments. The response has `not_a_measurement: true`. Those times are 9.85 s and 1.20 s: the median of the first-round pipes sweeps, and the median of the first-round plate trials. The round-2 plate median is 3.13 s and is not what the calculator reads.

```bash
PYTHONPATH=src python -m uvicorn recon3d.api:app --port 8000
PYTHONPATH=src python app.py
PYTHONPATH=src python -m streamlit run dashboard/app.py
```

```mermaid
flowchart LR
  images[Images] --> feats[SIFT]
  images --> calib[ETH3D poses]
  feats --> sfm[Incremental SfM]
  calib --> sweep[Plane-sweep]
  sfm --> sweep
  calib --> da[Depth Anything V2 small]
  da --> tiles[Per-tile scale and shift]
  sweep --> tiles
  tiles --> union[Voxel union]
  union --> laser[Laser z-buffer]
  laser --> inspect[FPFH RANSAC ICP and tolerance]
  inspect --> log[Alert log]
```

![The same layout as boxes](assets/architecture.png)

## Tests

GitHub Actions runs ruff and pytest. The tests build a box, a plate, and a three-image zip. They do not download ETH3D, MiDaS, or Depth Anything, and they do not import onnxruntime.

```bash
pip install -r requirements-ci.txt
ruff check src tests app.py dashboard
pytest
```

## Layout

```
src/recon3d/sfm.py        incremental SfM, known intrinsics
src/recon3d/mvs.py        plane-sweep and the geometric check
src/recon3d/fusion.py     per-tile Depth Anything fill, voxel union
src/recon3d/mono.py       MiDaS v2.1 small and the scale-shift
src/recon3d/metrics.py    accuracy, completeness, Chamfer, F-score
src/recon3d/register.py   FPFH, multi-hypothesis RANSAC, coarse-to-fine ICP
src/recon3d/inspect.py    signed distance and clusters
src/recon3d/defects.py    the plate and the dents
src/recon3d/round2.py     the run that wrote results/round2.json
src/recon3d/evaluate.py   the first-round grid
src/recon3d/api.py        FastAPI
app.py                    Gradio
dashboard/app.py          Streamlit
docs/viewer.html          three.js viewer
results/                  both rounds
assets/                   figures, the GIF, the PLY
```

## Limitations

The relief fill is the best row I have on an object with a laser scan: median accuracy 17.2 mm, median completeness 21.7 mm, F at 20 mm of 0.518. F at 10 mm is 0.270. A lot of the decimated cloud is still outside 20 mm, which is the 0.395 fraction on the PLY.

On pipes the fill improves the F-score and the median accuracy, and it does not improve the completeness median. The z-buffer still contains the orange wall and the floor. Those tiles have too few sweep anchors, or the fit misses 40 mm, so they are left empty. Recall at 20 mm is the completeness number that moved.

The Chamfer means stay large on both scenes. I would not pick a method from the Chamfer column alone. The medians and the F-score are the numbers I use.

SfM on pipes still registers 7 of 14 cameras and lands at 97.9 mm median accuracy after a similarity of scale 0.236. I am not using estimated poses for the headline.

The pipes registration recovered a 12 degree and 0.30 m motion to 0.14 degrees and 16 mm, and the inlier ratio at 40 mm is 0.421, so the success flag is false. The 90th percentile of 0.715 m is the tail of the fused cloud, the same tail as the completeness median. FPFH on this scene is scored and is not the hypothesis that recovered the pose.

The plate no longer flips. Defects at 2 mm and below are mostly invisible to the cluster test. A tolerance check can only report a lobe that clears the threshold on enough points.

The z-buffer is not ETH3D's occlusion mask. I would not put these F-scores on the ETH3D leaderboard. DTU is not in the tables. `make demo` is a synthetic box.

## References

- Robert T. Collins. A space-sweep approach to true multi-image matching. CVPR 1996. https://doi.org/10.1109/CVPR.1996.517097
- Thomas Schöps, Johannes L. Schönberger, Silvano Galliani, Torsten Sattler, Konrad Schindler, Marc Pollefeys, Andreas Geiger. A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos. CVPR 2017. ETH3D. https://www.eth3d.net
- Johannes L. Schönberger, Jan-Michael Frahm. Structure-from-Motion Revisited. CVPR 2016. https://demuc.de/papers/schoenberger2016sfm.pdf
- René Ranftl, Katrin Lasinger, David Hafner, Konrad Schindler, Vladlen Koltun. Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer. TPAMI 2022. MiDaS. https://github.com/isl-org/MiDaS
- Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao. Depth Anything V2. NeurIPS 2024. The small ONNX hashed above. https://github.com/DepthAnything/Depth-Anything-V2
- Radu Bogdan Rusu, Nico Blodow, Michael Beetz. Fast Point Feature Histograms (FPFH) for 3D Registration. ICRA 2009.
- P. J. Besl, N. D. McKay. A method for registration of 3-D shapes. IEEE TPAMI, 1992.
- Richard Hartley, Andrew Zisserman. Multiple View Geometry in Computer Vision. Cambridge, 2004.

ETH3D, the MiDaS weights, and the Depth Anything weights stay under their own terms and are not in this repository. The code is MIT.
