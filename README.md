# Multi-view reconstruction and 3D inspection

Two public ETH3D training scenes, reconstructed on CPU, then compared with the laser scan. The dense step is a plane-sweep. The second pipeline fits MiDaS v2.1 small to the same poses and fuses the depth. A separate plate, with dents and holes of known size, is where the tolerance check is measured.

Every number below is from one run of this code: Python 3.12.3, NumPy 2.2.6, OpenCV 4.11.0, a 4-core Xeon, no GPU. Seed 0, set again before each configuration. I did not copy a table from a paper. The rows are `results/runs.jsonl`, the aggregates are `results/summary.json`, and the machine record is `results/environment.json`.

## Problem

ETH3D publishes undistorted images, a COLMAP calibration already in the laser frame, and the laser point cloud with a Meshlab alignment. I use two training scenes.

- **pipes**, DSLR, all 14 images. The calibration is one pinhole, 6220×4141, focal length 3430 px. I scale the long edge to 640 px (and, once, to 400).
- **delivery_area**, the four-camera rig. I use only `images_rig_cam5_undistorted`, the widest of the four (917×521, focal length 539 px). There are 237 frames. A count of 10, 20, or 40 is an even sample along that trajectory, so 40 views are about 0.2 m apart and 10 views are about 1 m apart.

The reference for a run is not the whole laser file. Each laser point is projected into the cameras of that run, and a z-buffer keeps the nearest point on each pixel of a 360 px grid. That drops points hidden behind a nearer surface. It is not the official ETH3D occlusion mask, and it still keeps laser points the images see but the reconstruction never fills. Both clouds are then averaged in voxels: 10 mm on pipes, 20 mm on delivery.

Accuracy is the mean nearest-neighbour distance from the reconstruction to that reference. Completeness is the mean the other way. The Chamfer distance I report is half the sum of those two means. The median of each directed distance is in the tables because the mean is pulled by the empty parts of the scene. F-score at a threshold τ is the harmonic mean of precision (reconstruction points within τ of the reference) and recall (reference points within τ of the reconstruction). Distances are millimetres. ETH3D stores metres.

## Method

Intrinsics are the published PINHOLE model, scaled with the image. Two pose sources:

- **Calibrated.** The ETH3D extrinsics, which are already in the laser frame. No similarity is applied to the cloud.
- **SfM.** SIFT or AKAZE, ratio test 0.75, essential matrix from the known intrinsics, then incremental resection and triangulation. The first pair fixes the gauge: identity pose, baseline length 1. A similarity is fit to the camera centers only, not to the laser surface, and applied to the cloud before the distances are measured. The median reprojection of the SfM points, the scale, the median rotation against the ETH3D poses, and the camera-center RMSE are stored on the row.

Plane-sweep (Collins, 1996) tests fronto-parallel planes in the reference camera. Neighbors are the nearest cameras whose optical axes are within 40 degrees. Depths are spaced in inverse depth, with enough planes for about one pixel of disparity at the median baseline, capped at 48 (delivery) or 64 (pipes). A pixel is kept when the best NCC beats the runner-up by 0.02 and the depth reprojects into the nearest neighbor within 2 px. Surviving points are averaged in a voxel the size of the metric voxel above.

MiDaS v2.1 small is the ONNX file `model-small.onnx` from the v2.1 release, sha256 `2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58`. OpenCV DNN runs it at 256 px. Per view, a scale and a shift map the network output onto 1/z at the sparse triangulated points. Views with fewer than 15 anchors, or a non-positive scale, are dropped. The same voxel average is applied.

The inspection of a real cloud is the pipes reconstruction in the laser frame: signed distance along the laser normal, normal pointed toward the nearest camera. A second check applies a known rigid motion to that cloud and asks FPFH RANSAC plus point-to-plane ICP to undo it. That check failed. The detection rates are from a different object, a 120×80×10 mm plate with an 8 mm boss, where the same registration does recover the pose.

## What I added

The pieces are standard: incremental SfM, a plane-sweep, MiDaS scale-and-shift, Chamfer and F-score, FPFH, RANSAC, ICP. The measurements around them are this run.

- The same views and the same poses for plane-sweep and for MiDaS, on pipes and on the rig.
- Calibrated poses against estimated poses. The similarity uses camera centers, so a bad trajectory is visible as a bad scale rather than being hidden by fitting the cloud to the laser.
- View count on one rig camera (10, 20, 40), long edge 320, 480, and 640, and SIFT against AKAZE.
- A z-buffer of the laser as the reference, and both the mean and the median, because they disagree.
- Synthetic dents, bumps, and holes of known size on a plate, five seeds, with the registration error recorded next to the detection.
- The services: FastAPI, Gradio, a Streamlit desk, a log that always writes and a webhook that is optional, and a calculator that multiplies the measured seconds by numbers you type.

## Results

### Pipes

Fourteen views. The 640 px block is the comparison. The 400 px row is the same calibrated sweep with a shorter edge.

| Method | Poses | Median acc. | Median comp. | Chamfer | F at 20 mm | F at 50 mm | Points | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Plane-sweep | Calibrated | 18.4 | 152.0 | 279.0 | 0.217 | 0.392 | 49211 | 15.47 |
| Plane-sweep | SfM | 97.9 | 773.4 | 749.1 | 0.021 | 0.098 | 29653 | 9.85 |
| MiDaS | Calibrated | 144.5 | 59.9 | 173.6 | 0.088 | 0.232 | 386322 | 4.00 |
| MiDaS | SfM | 136.3 | 387.4 | 608.8 | 0.055 | 0.143 | 182301 | 3.76 |
| Plane-sweep, 400 px | Calibrated | 27.0 | 163.5 | 322.2 | 0.149 | 0.350 | 25159 | 5.48 |

At 20 mm the calibrated sweep has precision 0.523 and recall 0.137. MiDaS with the same poses has precision 0.059 and recall 0.172. MiDaS returns 386322 points against 49211, so more of the laser surface is within range of some point, and the median completeness is 59.9 mm against 152.0. Those points are in the wrong place: the median accuracy is 144.5 mm against 18.4. The mean Chamfer goes the other way (173.6 mm for MiDaS, 279.0 mm for the sweep) because completeness dominates the mean. I would not pick MiDaS from the Chamfer column. The F-score at 20 mm and the median accuracy both pick the sweep.

SfM registered 7 of the 14 pipes cameras. Median reprojection was 0.261 px. The similarity that maps those seven centers onto the ETH3D centers has scale 0.236, median rotation 5.3 degrees, and center RMSE 18.1 mm. After that map the dense cloud is still at 97.9 mm median accuracy. Matching the centers did not make the surface right.

![Median accuracy and median completeness on pipes](assets/pipes_comparison.png)

![F-score at 20 mm on pipes](assets/pipes_fscore.png)

One pipes frame, the plane-sweep depth, and the fused cloud projected back into that camera.

![Input, plane-sweep depth, and the reconstruction](assets/pipes_sweep.png)

The same frame with MiDaS instead of the sweep.

![Input, MiDaS metric depth, and the sweep cloud](assets/pipes_midas.png)

### Delivery rig

Calibrated plane-sweep, camera 5, long edge 480 unless the row says otherwise.

| Views | Edge | Median acc. | Median comp. | Chamfer | F at 100 mm | s |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 480 | 82.4 | 330.5 | 668.6 | 0.224 | 4.47 |
| 20 | 480 | 63.9 | 129.2 | 496.3 | 0.497 | 9.76 |
| 40 | 480 | 69.5 | 72.8 | 412.9 | 0.597 | 16.74 |
| 20 | 320 | 63.7 | 156.1 | 512.4 | 0.452 | 5.26 |
| 20 | 640 | 73.4 | 125.9 | 492.8 | 0.491 | 15.65 |

Going from 10 views to 40 does not tighten the median accuracy (82.4, 63.9, 69.5 mm). It does fill the scene: median completeness goes 330.5, 129.2, 72.8 mm, and the F-score at 100 mm goes 0.224, 0.497, 0.597. The rig baseline at one timestamp is 1.6 cm or 6 cm. Along the trajectory the 40-view spacing is about 0.2 m, and a lot of the surface is many metres away, so a one-pixel depth step is already centimetres. 64 mm is in that range. Raising the long edge from 320 to 640 does not buy it: median accuracy is 63.7, 63.9, and 73.4 mm.

MiDaS with the 20 calibrated views is not in that range. Median accuracy 628.8 mm, median completeness 320.9 mm, Chamfer 1134.2 mm, F-score at 100 mm 0.126, 1.95 s. The rig images are 480 px wide and the network sees a 256 px canvas. The scale-and-shift fit does not turn that into a metric room.

![More views fill the delivery scene; the median accuracy stays near 70 mm](assets/views_ablation.png)

![Long edge on the 20-view calibrated sweep](assets/resolution.png)

The delivery frame with the most accepted depth, and the cloud from that camera.

![Delivery input, depth, and reconstruction](assets/delivery_sweep.png)

### Where SfM lost the trajectory

Reprojection inside the SfM model is under a third of a pixel. The failure is the similarity to the ETH3D camera centers.

| Scene | Views | Feature | Registered | Reproj. px | Scale | Rotation deg | Center RMSE mm | Median acc. mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Delivery | 10 | SIFT | 3/10 | 0.115 | 1.127 | 7.3 | 9.9 | 856.8 |
| Delivery | 20 | SIFT | 20/20 | 0.251 | 0.412 | 5.7 | 685.8 | 1029.1 |
| Delivery | 40 | SIFT | 40/40 | 0.310 | 0.006 | 164.2 | 2173.7 | 34933.7 |
| Delivery | 20 | AKAZE | 9/20 | 0.333 | 0.706 | 153.3 | 778.9 | 5233.6 |
| Pipes | 14 | SIFT | 7/14 | 0.261 | 0.236 | 5.3 | 18.1 | 97.9 |

The 40-view delivery scale is 0.006 and the rotation is 164 degrees. The 34933.7 mm median is the distance after that fit. It is not a depth error of 35 m on a cloud that was already in the laser frame. AKAZE on the 20-view trajectory also flips (153 degrees) and registers 9 of 20 cameras. I would not use either row as a reconstruction of the room.

![SIFT against AKAZE on the 20-view delivery trajectory, after the similarity](assets/features.png)

### A box with known faces

Six cameras around a textured box about 0.8 m wide, true poses, the same plane-sweep. Median accuracy 3.87 mm. Median completeness 150.1 mm. Chamfer 98.3 mm. F-score 0.209 at 5 mm and 0.301 at 10 mm. 16327 points, 0.89 s. The completeness median is the back of the box, which none of the six cameras sees. The points that were produced sit a few millimetres off the faces they came from. That is the same code as the ETH3D rows, on a scene where a pixel is a small distance.

### Inspection

On the calibrated pipes sweep, signed distance to the laser, normals toward the cameras: median absolute deviation 12.1 mm, RMSE 212.3 mm. The fraction beyond 20 mm is 0.346, beyond 50 mm is 0.208, beyond 100 mm is 0.149. The 50 mm rule wrote an alert to the log. The RMSE is the tail, the same tail as the mean accuracy. The heatmap uses that signed distance, saturated at 50 mm.

I then rotated that cloud by 12 degrees and translated it by (0.25, −0.15, 0.08) m, and ran FPFH RANSAC and point-to-plane ICP against the laser surface. The recovered rotation was 176.5 degrees off the perturbation, the RMSE was 0.753 m, and the inlier ratio was 0.125. That took 0.92 s. It did not undo the motion. A partial cloud of the pipes against the full laser scan is not a registration this FPFH radius could solve. The plate, below, is the case where the same function does solve it.

![Calibrated pipes cloud](assets/turntable.gif)

![Signed distance to the laser, blue inside, red outside, ±50 mm](assets/heatmap.gif)

`assets/reconstruction.ply` is that cloud: 49211 points, 914 KB, positions in metres, `deviation` the signed distance in metres. [docs/viewer.html](docs/viewer.html) loads it with three.js, PLYLoader, and orbit controls, and switches between the photo color and the deviation. From the repo root, `python -m http.server` and open `docs/viewer.html`.

### Plate, known defects

The plate is 120×80×10 mm with a boss of radius 8 mm, sampled at 1.5 mm. A trial adds Gaussian noise of 0.15 mm, a random rotation within ±20 degrees, and a translation within ±12 mm, then runs the same RANSAC and ICP back to the clean plate. Five seeds. A hit is an out-of-tolerance cluster whose centroid lands within the defect radius plus 4 mm. Seventy trials. Median time 1.20 s.

Dents and bumps, hits out of 5:

| Kind | Size mm | 0.5 mm tol | 1 mm | 2 mm | 4 mm |
| --- | --- | --- | --- | --- | --- |
| Dent | 0.5 | 1 | 1 | 0 | 0 |
| Dent | 1 | 0 | 0 | 0 | 0 |
| Dent | 2 | 1 | 0 | 0 | 0 |
| Dent | 4 | 5 | 5 | 5 | 2 |
| Dent | 8 | 5 | 5 | 5 | 5 |
| Bump | 1 | 0 | 0 | 0 | 0 |
| Bump | 4 | 4 | 4 | 4 | 0 |
| Bump | 8 | 5 | 5 | 5 | 5 |

Missing material, by the radius of the hole:

| Radius mm | 0.5 mm tol | 1 mm | 2 mm | 4 mm |
| --- | --- | --- | --- | --- |
| 4 | 2 | 2 | 1 | 0 |
| 8 | 4 | 4 | 4 | 4 |
| 16 | 4 | 3 | 3 | 3 |

A 4 mm dent is 5/5 at a 2 mm tolerance and 2/5 at a 4 mm tolerance, which is the depth of the dent, so the cosine lobe is only partly past the threshold. A 1 mm dent is not detected. The noise is 0.15 mm and the registration residual on a successful plate trial is a few tenths of a millimetre, so 1 mm is the wrong side of that floor.

Clean plates, no defect: 2 of 5 raised a cluster at every tolerance, including 4 mm. Those two registrations had rotation error 179.98 and 179.95 degrees. The other three had rotation error 0.07, 0.01, and 0.07 degrees, and none of them raised a cluster at 2 mm. The false alarms are flipped registrations, not a threshold sitting on the noise.

![Dent detection against depth and tolerance](assets/defect_detection.png)

## Running it

`make demo` builds a four-view box with known poses, writes `outputs/demo/turntable.gif`, and prints the point count and the time. It does not read ETH3D and it does not write `results/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make demo
```

The tables above are `python -m recon3d.evaluate` after the four ETH3D archives are unpacked under `data/eth3d/raw/` (`scripts/download_eth3d.py` fetches them) and `models/midas_v21_small.onnx` is the v2.1 small model. That command is the one that wrote `results/`.

```bash
docker compose up --build
curl -s localhost:8000/health
```

The API is on port 8000, Gradio on 7860, Streamlit on 8501.

`POST /reconstruct` takes a zip of images. It keeps at most 6, scales the long edge to 320, and uses a pinhole prior (focal length 1.2 times the long edge, or `focal_px` if you pass one). The JSON has the registration count, the median reprojection, the timings, and a base64 PLY. There is no laser in the request, so it does not return a Chamfer distance.

`POST /inspect` takes two PLY files and a tolerance in the same unit as the coordinates. It runs RANSAC, ICP, and the signed distance. If the out-of-tolerance fraction exceeds `max_fraction` (default 0.02) or a cluster is found, it appends a JSON line to `INSPECT_ALERT_LOG` (default `data/qc/alerts.jsonl`). If `INSPECT_WEBHOOK_URL` is set, it also POSTs the event. A dead webhook is recorded and does not drop the log line.

`GET /savings` multiplies the measured seconds by the query arguments. The response has `not_a_measurement: true`.

Without Docker:

```bash
PYTHONPATH=src python -m uvicorn recon3d.api:app --port 8000
PYTHONPATH=src python app.py
PYTHONPATH=src python -m streamlit run dashboard/app.py
```

```mermaid
flowchart LR
  images[Images] --> feats[SIFT or AKAZE]
  images --> calib[ETH3D poses]
  feats --> sfm[Incremental SfM]
  calib --> sweep[Plane-sweep]
  sfm --> sweep
  calib --> midas[MiDaS small]
  sfm --> midas
  midas --> fuse[Scale and shift]
  sweep --> laser[Laser z-buffer]
  fuse --> laser
  laser --> inspect[RANSAC ICP and tolerance]
  inspect --> log[Alert log]
  laser --> api[FastAPI]
  api --> demo[Gradio]
  laser --> desk[Streamlit]
  desk --> calc["Calculator, not a measurement"]
```

![The same layout as boxes](assets/architecture.png)

### Calculator

`GET /savings` and the bottom of the dashboard multiply two measured times by numbers you type: parts per shift, shifts per year, minutes a person would spend on a part, a wage, and an alert rate you assume. The response is marked `not_a_measurement`.

If `results/summary.json` is the file from this run, the two measured times are 9.85 s and 1.20 s. 9.85 s is the median wall time of the three pipes plane-sweep runs (14 views, the 640 px calibrated sweep, the 640 px SfM sweep, and the 400 px calibrated sweep). 1.20 s is the median of the 70 plate trials, registration included. The dollar figure is those two numbers times the wage and the volume you typed. The other defaults on the form are examples.

## Tests

GitHub Actions runs ruff and pytest. The tests build a box, a plate, and a three-image zip. They do not download ETH3D and they do not load MiDaS.

```bash
pip install -r requirements-ci.txt
ruff check src tests app.py dashboard
pytest
```

## Layout

```
src/recon3d/sfm.py        incremental SfM, known intrinsics
src/recon3d/mvs.py        plane-sweep
src/recon3d/mono.py       MiDaS v2.1 small and the scale-shift
src/recon3d/metrics.py    accuracy, completeness, Chamfer, F-score
src/recon3d/register.py   FPFH, RANSAC, point-to-plane ICP
src/recon3d/inspect.py    signed distance and clusters
src/recon3d/defects.py    the plate and the dents
src/recon3d/evaluate.py   the run that wrote results/
src/recon3d/api.py        FastAPI
app.py                    Gradio
dashboard/app.py          Streamlit
docs/viewer.html          three.js viewer
results/                  rows, summary, the plate trials
assets/                   figures, the GIF, the PLY
```

## Limitations

The calibrated pipes sweep is the best row I have: median accuracy 18.4 mm, and recall 0.137 at 20 mm. Most of the laser surface that projects into the fourteen images is not within 20 mm of a reconstructed point. The sweep is fronto-parallel, the depth planes are capped, and textureless pipe and the orange wall drop out. That is a sparse cloud with a usable median, not a complete model.

MiDaS is denser and less accurate. The Chamfer mean rewards the density. I kept the median and the F-score in the table so that trade is visible. The network is the small 2019 model, run at 256 px, aligned with an affine fit to triangulated points. It is not Depth Anything, and it is not a fine-tuned metric depth model.

SfM on the delivery trajectory produces a model whose own reprojection is a fraction of a pixel and whose similarity to the rig path is not a reconstruction. At 40 views the fitted scale is 0.006. I am not claiming a 35 m error for a cloud in the laser frame. The 10-view case only registered 3 cameras, and a 7 degree rotation error at a range of several metres is most of the 857 mm median. Pipes SfM registered half the cameras and landed at 98 mm median after a similarity that did fit the centers to 18 mm. The shape was still wrong.

Global registration of the pipes cloud to the laser did not recover a 12 degree perturbation. The plate did, except for two seeds out of five on the clean plate, which flipped by 180 degrees and then looked like defects. A tolerance check on a failed registration is a false alarm. The detection table includes those seeds.

The z-buffer is not ETH3D's occlusion mask. Completeness here is harsher than the official benchmark where occluded laser points are removed, and it is also not the same sampling. I would not put these F-scores on the ETH3D leaderboard.

`make demo` is a synthetic box. It is not a rerun of the tables.

## References

- Robert T. Collins. A space-sweep approach to true multi-image matching. CVPR 1996. The plane-sweep. https://doi.org/10.1109/CVPR.1996.517097
- Thomas Schöps, Johannes L. Schönberger, Silvano Galliani, Torsten Sattler, Konrad Schindler, Marc Pollefeys, Andreas Geiger. A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos. CVPR 2017. ETH3D. https://www.eth3d.net
- Johannes L. Schönberger, Jan-Michael Frahm. Structure-from-Motion Revisited. CVPR 2016. The pose file format, and the incremental SfM this is a smaller version of. https://demuc.de/papers/schoenberger2016sfm.pdf
- René Ranftl, Katrin Lasinger, David Hafner, Konrad Schindler, Vladlen Koltun. Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer. TPAMI 2022. MiDaS. The small v2.1 weights are the ones hashed above. https://github.com/isl-org/MiDaS
- Radu Bogdan Rusu, Nico Blodow, Michael Beetz. Fast Point Feature Histograms (FPFH) for 3D Registration. ICRA 2009.
- P. J. Besl, N. D. McKay. A method for registration of 3-D shapes. IEEE TPAMI, 1992. The ICP step.
- Richard Hartley, Andrew Zisserman. Multiple View Geometry in Computer Vision. Cambridge, 2004. The essential matrix and the triangulation.

ETH3D and the MiDaS weights stay under their own terms and are not in this repository. The code is MIT.
