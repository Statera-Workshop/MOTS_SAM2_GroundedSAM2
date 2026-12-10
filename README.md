<!-- PAI-SG-LINKS:BEGIN -->
## Project Links

- [Project Portal](https://statera-workshop.github.io/#repo-mots_sam2_groundedsam2)
- [Statera Workshop Portal](https://statera-workshop.github.io/)
<!-- PAI-SG-LINKS:END -->

# MOTS_SAM2_GroundedSAM2

**Grounded SAM 2** - online multi-object tracking on
KITTI-MOTS (box level, car / pedestrian).

- Paper: Ren et al., 2024 (Grounded SAM) + Ravi et al., 2024 (SAM 2); official code: `IDEA-Research/Grounded-SAM-2`
- Principle: zero-shot: Grounding DINO text prompts (car, pedestrian) start tracks, SAM 2 video predictor propagates masks causally; boxes = tight boxes of the masks
- Implementation: tools/mot/run_grounded_sam2.py (official repository pinned at b7a9c29f196e)
- Verification: **Minimal verification** (MOT v1.2): short schedule / one run on KITTI-MOTS val; the full protocol is listed below under *Precise verification*.

### Results (Grounded SAM 2, KITTI-MOTS val, minimal verification)

| run | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | car HOTA | pedestrian HOTA | tracker ms | causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grounded_sam2 | **0.628** | 0.534 | 0.752 | 0.282 | 0.682 | 82 | 0.733 | 0.524 | 104.88 | OK |

Latency in this table: RTX 4090 server (CPU tracker time for tracking-by-detection); the v1.0 tables use an RTX 4070
Laptop GPU, so compare ms values only within one machine.

## Verification history

| date | code | step |
| --- | --- | --- |
| 2026-12-09 | v12_07 | environment mot_gsam2, inference on KITTI-MOTS val, no training, causality check OK |
| 2026-12-09 | v12_18 | minimal results in `results/` (1 run(s)), causality check OK on every run |

Deviations from the official code: online use of the video predictor (frame by frame, no look-ahead).

## Precise verification (to do when the budget allows)

This repository was published after a minimal check. The full protocol of the MOT series:

```bash
bash jobs/env_gsam2.sh && bash jobs/gsam2.sh
bash jobs/gsam2.sh --box-thr 0.25 --text-thr 0.25   # prompt / threshold sweep (val = analysis only)
```

Cost: no training; about 1 h per val pass on an H100 (105 ms / frame measured on an RTX 4090).
After the full run, rebuild this repository with `tools/mot/build_repo_v12.py` (the README switches to
"full verification" automatically when the full results are present).

## Protocol (all MOT_* repositories)

- Online / causal only: the output of frame t must not change when later frames are removed (checked on every run).
- Detectors (tracking-by-detection): 1216 x 384 input, trained from scratch on KITTI-MOTS train (12 sequences),
  30 epochs, Adam 1e-4, effective batch 8, seed 777 (*Physical AI Object Detection* series).
- Metrics: HOTA / DetA / AssA (TrackEval pinned at 12c8791, car / pedestrian mean), MOTA, IDF1, IDSW.
- Official default parameters; frame-based values given for 30 fps are scaled to 10 fps (`[Unified]`).

## Data: KITTI-MOTS (box level, val = 9 sequences, 2,981 frames)

KITTI tracking images (21 training sequences) with instance / track annotations; boxes = tight boxes of the masks,
classes car and pedestrian, ignore regions (id 10000) neither rewarded nor penalised. The annotations are taken from
the **KITTI-STEP** panoptic maps (same sequences and split, car / person instances merged from KITTI-MOTS; frames,
track counts and pedestrian masks match the KITTI-MOTS paper, car masks differ by 39 of 26,899).

```bash
bash tools/mot/get_kitti_mots.sh            # KITTI tracking images + annotations (KITTI-STEP fallback)
python tools/mot/kittimots_to_voc.py        # VOC-layout copy with tracks + count report
UNIFIED_IMAGE_DATASET=kittimots python tools/mot/count_loader.py     # counts as the loaders read them
```

**Licence of the data and of every trained weight here: KITTI / KITTI-MOTS / KITTI-STEP are CC BY-NC-SA 3.0
(non-commercial).**

## Usage

```bash
pip install -r requirements.txt
pip install "git+https://github.com/JonathonLuiten/TrackEval.git@12c8791b303e0a0b50f753af204249e622d0281a"
bash jobs/env_gsam2.sh && bash jobs/gsam2.sh
```

`jobs/*.sh` are the server scripts of the runs (comments in Korean; paths below `$MOT_ROOT`).

## Files

```
common/mot/               trackers (trackers.py v1.0, trackers_v12.py v1.2), core, evaluation, ReID
tools/mot/run_tracker.py  run / time / evaluate trackers on saved detections (+ causality check)
tools/mot/run_grounded_sam2.py
jobs/env_gsam2.sh
jobs/gsam2.sh
results/                  evaluation JSON of this repository
THIRD_PARTY.md            sources and licences
```

## Global Collaboration

Hills Robotics is currently participating in multiple projects in Korea and internationally.

We are actively interested in building relationships with organizations that can complement our technology with global sales networks, distribution channels, system integration capabilities, manufacturing ecosystems, AI infrastructure, robotics technologies, research capabilities, or strategic investment.

Several technology and business collaborations are already underway. Some partners, projects, system architectures, and commercial programs cannot be publicly disclosed because they are subject to confidentiality and business agreements.

We believe that the emerging Physical AI ecosystem cannot be built by a single company.
It requires a global network connecting robotics companies, AI researchers, semiconductor and computing companies, sensor manufacturers, software developers, universities, system integrators, industrial customers, investors, and global distribution partners.

We have now begun our serious exploration of the Physical AI frontier, and we welcome connections with people and organizations who want to build this ecosystem together.

## Research, Contribution, and Donation

The repositories of the Statera Working Group are intended to contribute to the broader technical discussion around Physical AI.

Researchers, engineers, developers, companies, universities, and independent contributors interested in these subjects are welcome to connect with us.

If you would like to collaborate on Physical AI or autonomous robotics, participate in research or technology development, discuss international business cooperation, propose technology or platform integration, contribute technical knowledge, or support this GitHub knowledge initiative through sponsorship or donation, please contact us.

## Contact

**Richard Minsoo Go**
Head of AI, Hills Robotics
Statera Working Group

Personal / Research Contact:
[gominsoo888@gmail.com](mailto:gominsoo888@gmail.com)

Hills Robotics / Business Contact:
[minsoo.go@hillslogis.com](mailto:minsoo.go@hillslogis.com)

Hills Robotics:
https://hillslogis.com/

For inquiries regarding next-generation outdoor autonomous robotic platforms, Physical AI Spider Grid, Intelligence Cabinet, Edge AI, or On-Premise AI architectures that are not yet publicly presented on the company website, please contact us directly.
