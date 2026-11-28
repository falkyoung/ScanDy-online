# Third-party notices

ScanDy-online is licensed under the GNU Affero General Public License v3.0 (see `LICENSE`).
It builds on the following projects.

## ScanDy (MIT)

`StreamingObjectModel` (`src/scandy_online/stream_model.py`) subclasses ScanDy's `ObjectModel`,
and the bookkeeping in `start()`, `step()` and `finish()` follows ScanDy's `Model.sgl_vid_run`.
`StreamObjectFile` (`src/scandy_online/registry.py`) subclasses ScanDy's `ObjectFile`.
The gaze visualization (`src/scandy_online/viz.py`) reproduces the style of ScanDy's `video_output_gif`.
ScanDy itself is installed as a dependency and not redistributed.

Source: https://github.com/rederoth/ScanDy

```
MIT License

Copyright (c) 2023 rederoth

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Ultralytics YOLO (AGPL-3.0)

Object segmentation and tracking use the `ultralytics` package and YOLO26 weights, both
AGPL-3.0 (https://github.com/ultralytics/ultralytics). Weights are downloaded on first use and
not redistributed with this package.

## Other dependencies

OpenVINO (Apache-2.0), OpenCV (Apache-2.0), NumPy and pandas (BSD-3-Clause), neurolib (MIT).
