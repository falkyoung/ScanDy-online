"""
Command line interface: ``scandy-online <video or webcam index> [options]``.

Defaults are the fastest configuration measured (threaded pipeline, YOLO and saliency in
parallel, 6 OpenVINO threads, saliency at 480 px, separable Gaussian).
"""

import argparse
import socket
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .models import DEFAULT_MODEL, default_model
from .segmentation import resolve_device
from .perf import PerfLog, now
from .pipeline import PIPELINES
from .stream_model import PARAMS_OLL, StreamingObjectModel
from .viz import draw_gaze, draw_saliency, draw_segmentation


def parse_size(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def build_parser():
    ap = argparse.ArgumentParser(prog="scandy-online",
                                 description="Simulate human scanpaths live on a video file or webcam (ScanDy, online).")
    ap.add_argument("source", help="video file or webcam index (e.g. 0)")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    g = ap.add_argument_group("model")
    g.add_argument("--mode", default="realtime", choices=["realtime", "stream"],
                   help="realtime: newest frame only, dropped frames count as elapsed time; "
                        "stream: every frame (identical to offline ScanDy)")
    g.add_argument("--seed", type=int, default=None, help="random seed of the gaze model")
    g.add_argument("--size", type=parse_size, default=(960, 540), help="working size WxH (default 960x540)")
    g.add_argument("--px-to-dva", type=float, default=0.06,
                   help="degrees of visual angle per pixel at the working size (default 0.06)")

    g = ap.add_argument_group("perception")
    g.add_argument("--device", default="cpu",
                   help="cpu (OpenVINO, default) or gpu / cuda:N (PyTorch on an NVIDIA GPU) for YOLO; "
                        "saliency and ScanDy always run on the CPU")
    g.add_argument("--model", default=None,
                   help=f"OpenVINO folder (cpu) or .pt weights (gpu); default: {DEFAULT_MODEL}, prepared on first use")
    g.add_argument("--tracker", default="tracktrack.yaml", help="Ultralytics tracker config (default tracktrack.yaml)")
    g.add_argument("--sal-work-width", type=int, default=480, help="saliency working width (0 = full)")
    g.add_argument("--sal-flow-width", type=int, default=320, help="optical flow width")

    g = ap.add_argument_group("performance")
    g.add_argument("--pipeline", default="threading", choices=list(PIPELINES))
    g.add_argument("--parallel-perception", action=argparse.BooleanOptionalAction, default=True,
                   help="run YOLO and saliency at the same time (default on)")
    g.add_argument("--ov-threads", type=int, default=6, help="OpenVINO inference threads (0 = OpenVINO default)")
    g.add_argument("--fast-gaussian", action=argparse.BooleanOptionalAction, default=True,
                   help="separable Gaussian in module II, bit-identical (default on)")
    g.add_argument("--prescale", action=argparse.BooleanOptionalAction, default=False,
                   help="downscale right after decoding; helps for inputs >= 1080p")

    g = ap.add_argument_group("output")
    g.add_argument("--show", action=argparse.BooleanOptionalAction, default=True, help="live window (q quits)")
    g.add_argument("--segmentation", action="store_true", help="overlay object masks")
    g.add_argument("--saliency", action="store_true", help="overlay the saliency map")
    g.add_argument("--out", type=Path, default=None,
                   help="folder for video, foveation table (.csv) and scanpath (.gaze.npz)")
    g.add_argument("--measure", type=Path, default=None,
                   help="write per-frame timestamps to <MEASURE>.csv and run info to <MEASURE>.json")
    g.add_argument("--record", type=Path, default=None,
                   help="save gaze, masks and saliency per frame (.npz) for scandy_online.render")
    return ap


def run(a):
    source = int(a.source) if str(a.source).isdigit() else Path(a.source)
    size = a.size
    resolve_device(a.device)  # fail early if a GPU is requested but not available
    model_path = Path(a.model) if a.model else default_model(device=a.device)
    name = f"{source.stem if isinstance(source, Path) else f'cam{source}'}_{a.mode}"

    pipeline = PIPELINES[a.pipeline](
        source, a.mode, model_path, size, prescale=a.prescale, parallel=a.parallel_perception,
        ov_threads=a.ov_threads or None, sal_work_width=a.sal_work_width or None,
        sal_flow_width=a.sal_flow_width, tracker=a.tracker, device=a.device)
    fps = pipeline.fps
    model = StreamingObjectModel(size[0], size[1], fps=fps, px_to_dva=a.px_to_dva, params=PARAMS_OLL,
                                 fast_gaussian=a.fast_gaussian)
    model.start(seed=a.seed)

    writer = video = None
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        video = a.out / f"{name}.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    log = PerfLog()
    rec_size = (size[0] // 2, size[1] // 2)
    rec = {"idx": [], "k": [], "gaze": [], "label": [], "fmap": []}

    last_idx, processed, prev_gaze = -1, 0, None
    try:
        for p in pipeline:
            t_recv = now()
            last_idx = p.idx
            gaze = model.gaze  # shown: gaze up to the previous frame, as offline
            model.step(p.label, p.fmap, elapsed_frames=p.k)
            t_scandy = now()

            vis = p.frame.copy()
            if a.saliency:
                vis = draw_saliency(vis, p.fmap)
            if a.segmentation:
                vis = draw_segmentation(vis, p.label)
            vis = draw_gaze(vis, gaze, prev_gaze)
            prev_gaze = gaze
            if writer:
                for _ in range(p.k):  # output video at the original frame rate
                    writer.write(vis)
            quit_pressed = False
            if a.show:
                cv2.imshow("ScanDy online", vis)
                quit_pressed = cv2.waitKey(1) & 0xFF == ord("q")
            if a.measure:
                log.record(p.idx, **p.times, t_recv=t_recv, t_scandy=t_scandy, t_out=now())
            if a.record:  # after t_out, not part of the measured latency
                rec["idx"].append(p.idx)
                rec["k"].append(p.k)
                rec["gaze"].append(gaze)
                rec["label"].append(cv2.resize(p.label, rec_size, interpolation=cv2.INTER_NEAREST))
                rec["fmap"].append(cv2.resize(p.fmap, rec_size, interpolation=cv2.INTER_AREA).astype(np.float16))
            processed += 1
            if quit_pressed:
                break
    finally:
        pipeline.stop()
        if writer:
            writer.release()
        if a.show:
            cv2.destroyAllWindows()
        if a.measure:
            log.save(a.measure, {
                "version": __version__, "source": str(source), "mode": a.mode, "src_fps": fps,
                "n_captured": pipeline.n_captured, "size": list(size), "seed": a.seed,
                "device": a.device, "pipeline": a.pipeline, "parallel_perception": a.parallel_perception,
                "fast_gaussian": a.fast_gaussian, "prescale": a.prescale,
                "saliency": {"work_width": a.sal_work_width, "flow_width": a.sal_flow_width},
                "model": str(model_path), **pipeline.info, "show": a.show,
                "date": datetime.now().isoformat(timespec="seconds"), "hostname": socket.gethostname(),
            })

    n_frames = last_idx + 1
    res = model.finish(n_frames=n_frames)
    print(f"Done: {processed} of {n_frames} frames processed ({n_frames - processed} dropped), "
          f"{len(res['dfov'])} foveations, {len(model.registry) - 1} objects")
    if video:
        res["dfov"].to_csv(video.with_suffix(".csv"), index=False)
        # scanpath: gaze[i] is valid from video frame gaze_frames[i] on
        np.savez(video.with_suffix(".gaze.npz"), gaze=res["gaze"], gaze_frames=res["gaze_frames"], f_sac=res["f_sac"])
        print(f"Video, foveations and scanpath: {video.with_suffix('').resolve()}.*")
    if a.record:
        a.record.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.record, size=size, fps=fps, **{key: np.asarray(v) for key, v in rec.items()})
        print(f"Recording: {a.record.resolve()}")
    return res


def main(argv=None):
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":  # required for the multiprocessing pipeline (spawn re-imports this module)
    sys.exit(main())
