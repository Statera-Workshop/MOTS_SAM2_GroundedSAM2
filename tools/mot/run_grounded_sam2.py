#!/usr/bin/env python3
"""
MOT v1.2 (2026-12-09): Grounded SAM 2 on KITTI-MOTS, zero-shot (no training), evaluated like run_tracker.py.

    python tools/mot/run_grounded_sam2.py --repo <Grounded-SAM-2> --sam2-ckpt <sam2.1_hiera_large.pt> [--causal]

Follows IDEA-Research/Grounded-SAM-2 grounded_sam2_tracking_demo_with_continuous_id.py (commit b7a9c29):
  every `step` (20) frames: Grounding DINO (HF IDEA-Research/grounding-dino-tiny, box/text threshold 0.25) on the
  key frame -> SAM 2.1 image predictor masks from the boxes -> ids by mask IoU > 0.8 against the masks SAM 2 tracked
  into that key frame (new id otherwise) -> the SAM 2.1 video predictor is reset, prompted with these masks and
  propagated over the next `step` frames. No detection on a key frame: the tracked masks are used as prompts.
  Nothing prompted: the chunk is empty. bf16 autocast, TF32, sam2.1_hiera_large, as the demo.
[Unified] text prompt "car. person." (KITTI classes car, pedestrian; "person" -> pedestrian); output box = tight
box of the propagated mask (ObjectInfo.update_box); score 1. Online: frame t uses frames <= t only (SAM 2
propagates forward from the key frame; a key frame's output is overwritten by its own chunk, as the demo).
--video plus (MOTS_SAM2_SAM2Plus): the same pipeline with the SAM 2++ video predictor (MCG-NJU/SAM2-Plus commit
09c9ec4, checkpoint_phase123.pt, sam2.1_hiera_b+_predmasks_decoupled_MAME.yaml, task "mask", non_overlap_masks false,
as its README example). [Unified] SAM 2++ has no detector or new-object logic of its own (it tracks prompted
targets), so the key-frame detection and id logic are those of Grounded SAM 2; the image predictor stays SAM 2.1-L.
--causal: the shortest sequence is re-run on its first t frames; frame t-1 must give the same ids and boxes.
Latency = wall time per frame of the whole pipeline (detector on key frames + segmentation + propagation).
"""

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import config as C  # noqa: E402
from common.mot.evaluate import KITTI_CLASSES, evaluate, load_kittimots  # noqa: E402


def class_of(label):
    words = str(label).lower().replace(".", " ").split()
    for w in words:
        if w in ("car", "cars"):
            return KITTI_CLASSES.index("car")
        if w in ("person", "people", "pedestrian"):
            return KITTI_CLASSES.index("pedestrian")
    return None


def frame_dir(paths, upto=None):
    """SAM 2 reads a folder of <int>.jpg frames: symlinks to the KITTI_MOTS_VOC images."""
    d = tempfile.mkdtemp(prefix="gsam2_")
    for i, p in enumerate(paths[:upto]):
        os.symlink(p, os.path.join(d, f"{i:05d}.jpg"))
    return d


class GroundedSAM2:
    def __init__(self, a):
        import torch
        import importlib.util
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        spec = importlib.util.spec_from_file_location(              # by path: the repo's own sam2/ must not shadow
            "gsam2_mask_dict", str(Path(a.repo).expanduser() / "utils" / "mask_dictionary_model.py"))
        md = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(md)
        self.torch, self.MDM, self.OI, self.a = torch, md.MaskDictionaryModel, md.ObjectInfo, a
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.dev = "cuda"
        # image predictor first: importing sam2_plus switches the hydra config module from sam2 to sam2_plus
        self.image = SAM2ImagePredictor(build_sam2(a.model_cfg, str(Path(a.sam2_ckpt).expanduser()), device=self.dev))
        if a.video == "plus":
            from sam2_plus.build_sam import build_sam2_video_predictor_plus
            self.video = build_sam2_video_predictor_plus(
                config_file=a.plus_cfg, ckpt_path=str(Path(a.plus_ckpt).expanduser()), apply_postprocessing=False,
                hydra_overrides_extra=["++model.non_overlap_masks=false"], vos_optimized=False, task="mask")
        else:
            self.video = build_sam2_video_predictor(a.model_cfg, str(Path(a.sam2_ckpt).expanduser()))
        self.proc = AutoProcessor.from_pretrained(a.gdino)
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(a.gdino).to(self.dev)

    def track(self, paths, upto=None):
        """-> per frame [M, 7] (x1, y1, x2, y2, id, class, score), seconds."""
        from PIL import Image
        torch, MDM, OI, a = self.torch, self.MDM, self.OI, self.a
        n = len(paths) if upto is None else upto
        vdir = frame_dir(paths, n)
        t0 = time.perf_counter()
        state = self.video.init_state(video_path=vdir, offload_video_to_cpu=True, async_loading_frames=True)
        sam2_masks, count, out = MDM(), 0, {}
        for start in range(0, n, a.step):
            image = Image.open(paths[start])
            mask_dict = MDM(promote_type="mask", mask_name=f"mask_{start}.npy")
            inputs = self.proc(images=image, text=a.text, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                outputs = self.gdino(**inputs)
            res = self.proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=a.box_thr, text_threshold=a.text_thr,
                target_sizes=[image.size[::-1]])
            self.image.set_image(np.array(image.convert("RGB")))
            boxes, labels = res[0]["boxes"], res[0].get("text_labels", res[0]["labels"])
            if boxes.shape[0] != 0:
                masks, scores, logits = self.image.predict(point_coords=None, point_labels=None, box=boxes,
                                                           multimask_output=False)
                if masks.ndim == 2:
                    masks = masks[None]
                elif masks.ndim == 4:
                    masks = masks.squeeze(1)
                mask_dict.add_new_frame_annotation(mask_list=torch.tensor(masks).to(self.dev),
                                                   box_list=torch.tensor(boxes), label_list=labels)
                count = mask_dict.update_masks(tracking_annotation_dict=sam2_masks, iou_threshold=0.8,
                                               objects_count=count)
            else:
                mask_dict = sam2_masks
            if len(mask_dict.labels) == 0:
                for f in range(start, min(start + a.step, n)):
                    out[f] = []
                continue
            self.video.reset_state(state)
            for oid, info in mask_dict.labels.items():
                self.video.add_new_mask(state, start, oid, info.mask)
            for f, ids, logits, *_ in self.video.propagate_in_video(state, max_frame_num_to_track=a.step,
                                                                    start_frame_idx=start):
                fm, rows = MDM(), []
                for i, oid in enumerate(ids):
                    info = OI(instance_id=oid, mask=(logits[i] > 0.0)[0],
                              class_name=mask_dict.get_target_class_name(oid))
                    info.update_box()
                    fm.labels[oid] = info
                    c = class_of(info.class_name)
                    if c is not None and info.mask.sum() > 0:
                        rows.append([info.x1, info.y1, info.x2, info.y2, oid, c, 1.0])
                out[f] = rows
                sam2_masks = copy.deepcopy(fm)
        torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        for p in Path(vdir).iterdir():
            p.unlink()
        os.rmdir(vdir)
        return [np.array(out.get(f, []), float).reshape(-1, 7) for f in range(n)], secs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="Grounded-SAM-2 checkout (sam2 package + utils/)")
    ap.add_argument("--sam2-ckpt", required=True)
    ap.add_argument("--model-cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--video", choices=["sam2", "plus"], default="sam2", help="video predictor")
    ap.add_argument("--plus-ckpt", help="SAM 2++ checkpoint_phase123.pt (--video plus)")
    ap.add_argument("--plus-cfg", default="configs/sam2.1/sam2.1_hiera_b+_predmasks_decoupled_MAME.yaml")
    ap.add_argument("--gdino", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--text", default="car. person.")
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--box-thr", type=float, default=0.25)
    ap.add_argument("--text-thr", type=float, default=0.25)
    ap.add_argument("--split", default="val")
    ap.add_argument("--seqs", nargs="*", help="subset of sequences (default: all of the split)")
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default=str(Path("~/mot_logs/track").expanduser()))
    ap.add_argument("--run", default=None, help="default kittimots_grounded_sam2 / kittimots_sam2plus")
    a = ap.parse_args()
    name = "sam2plus" if a.video == "plus" else "grounded_sam2"
    a.run = a.run or f"kittimots_{name}"

    root = C.DATASETS_ROOT / "KITTI_MOTS_VOC"
    gt, ids = load_kittimots(root, a.split)
    if a.seqs:
        gt = {s: gt[s] for s in a.seqs}
    paths = {s: [str(root / "JPEGImages" / f"{i}.jpg") for i in ids[s]] for s in gt}
    m = GroundedSAM2(a)
    pred, secs, frames = {}, 0.0, 0
    for s in gt:
        pred[s], t = m.track(paths[s])
        secs, frames = secs + t, frames + len(paths[s])
        print(f"{s}: {len(paths[s])} frames, {t / len(paths[s]) * 1000:.1f} ms/frame", flush=True)
    causal = None
    if a.causal:
        s = min(gt, key=lambda k: len(paths[k]))
        rng = np.random.default_rng(a.seed)
        upto = int(rng.integers(a.step + 1, len(paths[s]) + 1))
        p, _ = m.track(paths[s], upto=upto)
        x, y = p[upto - 1], pred[s][upto - 1]
        same = len(x) == len(y) and np.array_equal(np.sort(x[:, 4]), np.sort(y[:, 4])) and \
            np.allclose(x[np.argsort(x[:, 4])][:, :4], y[np.argsort(y[:, 4])][:, :4], atol=2)
        causal = "OK" if same else f"FAIL ({s} frame {upto - 1})"
    res = evaluate(gt, pred, KITTI_CLASSES)
    ms = secs / max(frames, 1) * 1000
    rec = {"tracker": name, "run": a.run, "source": "kittimots", "split": a.split,
           "detections": {"model": "grounding-dino-tiny + sam2.1_hiera_large" + (" + SAM 2++ video" if a.video == "plus" else ""), "text": a.text, "step": a.step,
                          "box_thr": a.box_thr, "text_thr": a.text_thr},
           "tracker_ms": {"median": ms, "p95": ms, "frames": frames, "note": "wall time per frame, whole pipeline"},
           "detector_ms": None, "reid_ms": None, "score_thr": None, "causal_check": causal, **res}
    out = Path(a.out).expanduser() / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    mm = res["mean"]
    line = (f"{name} HOTA {mm['HOTA']:.4f}  DetA {mm['DetA']:.4f}  AssA {mm['AssA']:.4f}  "
            f"MOTA {mm['MOTA']:.4f}  IDF1 {mm['IDF1']:.4f}  IDSW {mm['IDSW']:>5}  {ms:.1f} ms/frame"
            + (f"  causal {causal}" if causal else "") + "  | "
            + "  ".join(f"{k} HOTA {v['HOTA']:.3f}" for k, v in res["per_class"].items()))
    print(line)
    with open(out / "summary.txt", "a") as fh:
        fh.write(f"{a.run}  ({time.strftime('%F %T')})\n{line}\n")
    print(f"-> {out}")
    sys.exit(0 if causal in (None, "OK") else 1)


if __name__ == "__main__":
    main()
