<p align="center">
  <img src="https://raw.githubusercontent.com/falkyoung/ScanDy-online/main/images/banner.gif" alt="ScanDy-online: video, object segmentation, online saliency and simulated gaze, in sync" width="100%">
</p>

**ScanDy-online runs the ScanDy scanpath model live on a video stream or webcam.**

[ScanDy](https://github.com/rederoth/ScanDy) [[1](#ref-1), [2](#ref-2)] is a mechanistic model of human gaze in dynamic scenes: it simulates where a person would look next in a video and produces scanpaths of foveations and saccades. ScanDy works offline, on object masks and feature maps precomputed for a whole video. ScanDy-online computes these inputs frame by frame (YOLO segmentation with tracking [[6](#ref-6), [7](#ref-7)], spectral-residual saliency [[4](#ref-4)] and optical flow [[5](#ref-5)]) and splits ScanDy's simulation loop into single steps, so the gaze follows a live camera. The model mathematics are ScanDy's and stay unchanged: with the same inputs and seed, the streaming model reproduces offline ScanDy bit for bit.

It runs in real time on a laptop CPU (no GPU): almost every frame of a 30 FPS video (29.7 FPS), with a median latency of about 36 ms.

- [Installation](#installation)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [What is new compared to ScanDy](#what-is-new-compared-to-scandy)
- [Limitations and outlook](#limitations-and-outlook)
- [License](#license) · [How to cite](#how-to-cite) · [References](#references)

## Installation

Python 3.10 is required (ScanDy pins `Pillow==9.0.0`, which has no wheels for newer Python versions). Tested on Linux. The installation needs about 7 GB of disk space, mostly for PyTorch with CUDA.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install scandy-online
```

From source:

```bash
git clone https://github.com/falkyoung/ScanDy-online.git
cd ScanDy-online
pip install -e ".[test]"
pytest
```

On first use, the YOLO segmentation model (`yolo26n-seg`) is downloaded and exported to OpenVINO once, into `~/.cache/scandy_online` (override with `$SCANDY_ONLINE_CACHE`).

**CPU or GPU.** By default everything runs on the CPU (YOLO via OpenVINO). With `--device gpu` (or `cuda:N`), YOLO runs via PyTorch on an NVIDIA GPU; this needs a CUDA build of PyTorch. Saliency and the ScanDy model always run on the CPU, so a fast CPU still matters with a GPU (see [Hardware](#hardware)).

## Quickstart

### Command line

```bash
scandy-online video.mp4                           # live window with the simulated gaze (q quits)
scandy-online 0                                   # first webcam
scandy-online video.mp4 --segmentation --saliency # show masks and saliency as overlays
scandy-online video.mp4 --no-show --out results/  # save video, foveation table and scanpath
scandy-online video.mp4 --mode stream             # process every frame (identical to offline ScanDy)
```

| Option | Default | Meaning |
|---|---|---|
| `--mode realtime \| stream` | `realtime` | realtime: always the newest frame, dropped frames count as elapsed time · stream: every frame |
| `--seed` | none | random seed of the gaze model |
| `--device` | `cpu` | `cpu`: YOLO via OpenVINO · `gpu` / `cuda:N`: YOLO via PyTorch on an NVIDIA GPU |
| `--size WxH`, `--px-to-dva` | `960x540`, `0.06` | working size and viewing geometry (degrees of visual angle per pixel) |
| `--pipeline` | `threading` | `sequential`, `threading` or `multiprocessing` (see below) |
| `--parallel-perception` | on | run YOLO and saliency at the same time |
| `--ov-threads` | `6` | OpenVINO inference threads |
| `--sal-work-width`, `--sal-flow-width` | `480`, `320` | resolution of the saliency computation |
| `--fast-gaussian` | on | separable Gaussian in the sensitivity module (bit-identical) |
| `--prescale` | off | downscale right after decoding; useful for inputs ≥ 1080p |
| `--tracker` | `tracktrack.yaml` | Ultralytics tracker config |
| `--out DIR` | none | write `.mp4`, foveation table `.csv` and scanpath `.gaze.npz` |
| `--measure PATH` | none | per-frame timestamps of every pipeline stage (`.csv` + `.json`) |
| `--record PATH` | none | gaze, masks and saliency per frame (`.npz`) for `scandy_online.render` |

A recorded run can be rendered as three synchronized versions (gaze | + segmentation | + saliency):

```python
from scandy_online.render import render_side_by_side
render_side_by_side("video.mp4", "run.npz", "side_by_side.mp4")
```

### Python API

```python
from scandy_online import PARAMS_OLL, StreamingObjectModel, ThreadedPipeline, default_model

size = (960, 540)
pipeline = ThreadedPipeline("video.mp4", "realtime", default_model(), size)
model = StreamingObjectModel(*size, fps=pipeline.fps, px_to_dva=0.06, params=PARAMS_OLL)
model.start(seed=1)
try:
    for p in pipeline:                              # one percept per processed frame
        gaze, saccade = model.step(p.label, p.fmap, elapsed_frames=p.k)
finally:
    pipeline.stop()
result = model.finish()                             # scanpath, saccade frames, foveation table
```

A complete walkthrough is in [`examples/getting_started.ipynb`](https://github.com/falkyoung/ScanDy-online/blob/main/examples/getting_started.ipynb): it runs ScanDy-online on the VidCom video *field03* [[3](#ref-3)] (downloaded from [OSF](https://osf.io/83xuc/overview) on first use), renders the three versions, and plots the scanpath and the latency per stage.

## How it works

```mermaid
flowchart LR
  SRC["Video / webcam"] --> GRAB["Frame grabber<br/>(thread, newest frame)"]
  subgraph P["Perception (thread or process)"]
    SEG["YOLO segmentation<br/>+ tracking"]
    SAL["Online saliency<br/>(spectral residual + optical flow)"]
  end
  GRAB --> SEG
  GRAB --> SAL
  SEG --> REG["Object registry"]
  REG --> SD["ScanDy step()<br/>modules I–V"]
  SAL --> SD
  SD --> OUT["Gaze / window / video"]
```

| Module | Role |
|---|---|
| `capture` | Reads the source at its original frame rate. In real-time mode, processing always takes the newest frame and older ones are dropped. |
| `segmentation` | YOLO26n-seg (OpenVINO, CPU) [[6](#ref-6), [7](#ref-7)] with tracking [[8](#ref-8)] → label map with object IDs that stay stable over frames. Classes as in the ScanDy paper: people, vehicles, animals. |
| `saliency` | Spectral residual [[4](#ref-4)] for static saliency, Farnebäck optical flow [[5](#ref-5)] for motion, with the median flow subtracted as camera motion. Needs only the previous frame. |
| `registry` | Creates ScanDy object files as soon as an object appears (ScanDy needs the masks of the whole video). |
| `stream_model` | ScanDy's `ObjectModel` with `start()` / `step()` / `finish()` instead of one loop over the video. Modules I–V (features, sensitivity, inhibition of return, decision, gaze) are ScanDy's. |
| `pipeline` | Runs perception and model as producer and consumer: sequential, threaded or in a separate process. |

**Dropped frames.** In real-time mode one model step can cover k video frames. The per-frame quantities are then scaled as if k single steps had happened (evidence noise ÷ √k, inhibition-of-return decay × k, gaze drift × √k); the modules themselves are unchanged. With k = 1 (stream mode) the result is identical to offline ScanDy.

## What is new compared to ScanDy

| | ScanDy (offline) | ScanDy-online |
|---|---|---|
| Inputs | object masks (detectron2 + deep_sort) and feature maps precomputed for the whole video | computed per frame: YOLO + tracker, spectral residual + Farnebäck flow |
| Simulation | `sgl_vid_run`: one loop over a preloaded video | `start()` / `step()` / `finish()`, one call per frame |
| Objects | `ObjectFile` built from all masks of the video | incremental `ObjectRegistry` |
| Time | every frame | real time: dropped frames handled as elapsed time (k) |
| Execution | single thread | pipelined perception, measured per stage |

### Performance modules

Each module was measured on its own on the VidCom video *field03* (960×540, 30 FPS) on a laptop CPU (AMD Ryzen 7 8845HS, OpenVINO, no GPU), three runs each, alternating with the variant it is compared to. "Exact" means the scanpath does not change at all (tested).

| Module | Idea | Effect | Behavior |
|---|---|---|---|
| Object registry with `np.bincount` | area and centroid of all objects from a few `bincount` passes instead of several passes over each object's mask | registry 4.6 → 1.4 ms | exact |
| Separable Gaussian (module II) | the attention Gaussian from two 1D vectors and broadcasting instead of a full 960×540 grid | `gaussian_2d` 9.7 → 0.6 ms, model step 11.2 → 6.1 ms | exact |
| Pipelining (`--pipeline threading`) | perception computes frame n+1 while ScanDy computes frame n | 17.6 → 22 FPS | exact in stream mode |
| Parallel perception | YOLO and saliency at the same time in two threads | 22 → 25.5 FPS | exact in stream mode |
| OpenVINO threads (`--ov-threads 6`) | leave two cores to saliency and ScanDy | more stable YOLO times, model step 12 → 8 ms in the pipeline | exact |
| Saliency at 480 px | combine and smooth at half resolution, upscale once | saliency 18.6 → 13.7 ms | practically identical maps (r = 1.000) |
| Prescale (`--prescale`) | downscale once right after decoding | 1080p input: 76 → 66 ms latency | maps from the smaller frame |
| Multiprocessing + shared memory | perception in its own process | no gain over threading (OpenVINO and OpenCV release the GIL) | exact in stream mode |

Tried and not adopted: INT8 quantization of YOLO (the default model already runs in BF16 on CPUs with `avx512_bf16`; INT8 saved ~2.5 ms but shifted the simulated gaze behavior); other trackers (BoT-SORT [[10](#ref-10)], ByteTrack [[9](#ref-9)] and OC-SORT [[11](#ref-11)] create 8–11 IDs on *field03* where TrackTrack [[8](#ref-8)] keeps the 3 real objects).

### Hardware

*field03*, real-time mode, steady state (warm-up excluded), mean of three runs per setup.

| Setup | YOLO + tracking | Processed frames | Latency median / p95 |
|---|---|---|---|
| Laptop CPU: AMD Ryzen 7 8845HS (OpenVINO, BF16) | 25 ms | 29.7 FPS | **36 / 67 ms** |
| Server CPU: 2× AMD EPYC 7662 (OpenVINO, FP32, no AVX-512) | 45 ms | 20.8 FPS | 90 / 107 ms |
| Server GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q (PyTorch, CUDA) | 22 ms | **30.1 FPS** (source: 30) | 45 / **63 ms** |

With the GPU, every frame of a 30 FPS source is processed; the laptop CPU drops about 1 %. The GPU itself stays at ~3 % utilization, YOLO26n is a very small network; the remaining time is spent on the CPU (tracker, YOLO pre-/post-processing, saliency, ScanDy). The server's many but slower cores are therefore slower than the laptop on CPU alone (ScanDy model step 11 ms vs. 5 ms). Simulated gaze behavior does not differ measurably between CPU and GPU (number, duration and amplitude of foveations over three seeds).

## Limitations and outlook

- **Parameters.** The default parameters (O_ll) were fitted by Roth et al. [[1](#ref-1)] on the original VidCom inputs (detectron2 masks [this repo uses YOLO], dynamic proto-object saliency [[12](#ref-12)]). Refitting them on online inputs would likely bring the behavior closer to A and to human data.
- **Object memory.** The tracker forgets objects after ~1 s out of view; a returning object counts as new, so inhibition of return is lost. Trackers with appearance re-identification or memory-based trackers such as SAMURAI [[13](#ref-13)] (GPU) are candidates.
- **Hardware.** Measured on one laptop and one server; numbers vary with load and hardware. On CPU, YOLO dominates the latency; with a GPU, the CPU-side stages (tracker, saliency, ScanDy) do. GPU start-up (CUDA initialization) takes a few seconds before the first frame.

## License

ScanDy-online is licensed under the **GNU Affero General Public License v3.0** ([LICENSE](https://github.com/falkyoung/ScanDy-online/blob/main/LICENSE)), because it depends on Ultralytics YOLO (AGPL-3.0). It builds on ScanDy (MIT) by Nicolas Roth; see [THIRD_PARTY_NOTICES.md](https://github.com/falkyoung/ScanDy-online/blob/main/THIRD_PARTY_NOTICES.md). YOLO weights are downloaded on first use and not redistributed.

The banner and the outputs in the example notebook show the video *field03* from the VidCom dataset [[3](#ref-3)], also available at https://osf.io/83xuc/overview. This footage is not covered by the license of this repository.

## How to cite

Please cite the original ScanDy paper [[1](#ref-1)]; if you use ScanDy-online, please also cite this software (see [CITATION.cff](https://github.com/falkyoung/ScanDy-online/blob/main/CITATION.cff)).

```bibtex
@article{roth2023objects,
  title   = {Objects Guide Human Gaze Behavior in Dynamic Real-World Scenes},
  author  = {Roth, Nicolas and Rolfs, Martin and Hellwich, Olaf and Obermayer, Klaus},
  journal = {PLOS Computational Biology},
  year    = {2023},
  volume  = {19},
  number  = {10},
  pages   = {e1011512},
  doi     = {10.1371/journal.pcbi.1011512}
}

@software{scandy_online,
  title   = {ScanDy-online: ScanDy's object-based scanpath model, live on a video stream},
  author  = {Young de Lacerda Tavares, Falk},
  year    = {2026},
  version = {0.1.1},
  url     = {https://github.com/falkyoung/ScanDy-online}
}
```

## References

**Scanpath model**

1. <a id="ref-1"></a>Roth, N., Rolfs, M., Hellwich, O., & Obermayer, K. (2023). Objects guide human gaze behavior in dynamic real-world scenes. *PLOS Computational Biology*, 19(10), e1011512. https://doi.org/10.1371/journal.pcbi.1011512
2. <a id="ref-2"></a>Roth, N. *ScanDy: Simulating realistic human scanpaths in dynamic real-world scenes* (software, MIT). https://github.com/rederoth/ScanDy

**Data**

3. <a id="ref-3"></a>Li, Z., Qin, S., & Itti, L. (2011). Visual attention guided bit allocation in video compression. *Image and Vision Computing*, 29(1), 1–14. https://doi.org/10.1016/j.imavis.2010.07.001 — VidCom videos and eye-tracking data (http://ilab.usc.edu/vagba/dataset/VidCom/), used for the evaluation; videos and derived data prepared for ScanDy by N. Roth: https://osf.io/83xuc/overview (https://doi.org/10.17605/OSF.IO/83XUC)

**Online saliency**

4. <a id="ref-4"></a>Hou, X., & Zhang, L. (2007). Saliency detection: A spectral residual approach. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 1–8. https://doi.org/10.1109/CVPR.2007.383267
5. <a id="ref-5"></a>Farnebäck, G. (2003). Two-frame motion estimation based on polynomial expansion. *Image Analysis (SCIA 2003)*, Lecture Notes in Computer Science 2749, 363–370. https://doi.org/10.1007/3-540-45103-X_50

**Object segmentation and tracking**

6. <a id="ref-6"></a>Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 779–788. https://arxiv.org/abs/1506.02640
7. <a id="ref-7"></a>Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F. C., & Kalfaoglu, M. E. (2026). Ultralytics YOLO26: Unified real-time end-to-end vision models. https://arxiv.org/abs/2606.03748 — software: Jocher, G., Qiu, J., & Chaurasia, A. *Ultralytics YOLO* (AGPL-3.0). https://github.com/ultralytics/ultralytics
8. <a id="ref-8"></a>Shim, K., Ko, K., Yang, Y., & Kim, C. (2025). Focusing on tracks for online multi-object tracking (TrackTrack). *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11687–11696. https://doi.org/10.1109/CVPR52734.2025.01091
9. <a id="ref-9"></a>Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). ByteTrack: Multi-object tracking by associating every detection box. *European Conference on Computer Vision (ECCV)*. https://doi.org/10.1007/978-3-031-20047-2_1
10. <a id="ref-10"></a>Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. (2022). BoT-SORT: Robust associations multi-pedestrian tracking. https://arxiv.org/abs/2206.14651
11. <a id="ref-11"></a>Cao, J., Pang, J., Weng, X., Khirodkar, R., & Kitani, K. (2023). Observation-centric SORT: Rethinking SORT for robust multi-object tracking. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*. https://arxiv.org/abs/2203.14360

**Related and outlook**

12. <a id="ref-12"></a>Molin, J. L., Etienne-Cummings, R., & Niebur, E. (2015). How is motion integrated into a proto-object based visual saliency model? *49th Annual Conference on Information Sciences and Systems (CISS)*, 1–6. https://doi.org/10.1109/CISS.2015.7086902 — low-level feature maps of ScanDy's original inputs.
13. <a id="ref-13"></a>Yang, C.-Y., Huang, H.-W., Chai, W., Jiang, Z., & Hwang, J.-N. (2024). SAMURAI: Adapting Segment Anything Model for zero-shot visual tracking with motion-aware memory. https://arxiv.org/abs/2411.11922

**Software**

OpenVINO (Intel, Apache-2.0) for CPU inference, OpenCV (Bradski, G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools*) for decoding, optical flow and drawing.
