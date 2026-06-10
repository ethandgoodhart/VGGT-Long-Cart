# VGGT-Long-Cart

Cross-video relocalization using [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long). Given two driving videos of the same area, this system reconstructs a 3D map from video 1 and relocalizes camera frames from video 2 within that map.

Runs on [Modal](https://modal.com) with an H100 GPU.

![Relocalization result](examples/relocalization_birdseye.png)

## How it works

### 1. 3D Reconstruction (Video 1)

VGGT-Long processes video 1 frames through a chunk-based pipeline:
- Frames are split into overlapping chunks (60 frames, 30 overlap)
- Each chunk is fed through VGGT (a vision transformer) which predicts camera poses, depth, and 3D world points
- Chunks are aligned using Sim3 (scale + rotation + translation) via iteratively reweighted least squares
- SALAD loop closure detects revisited places and optimizes the global pose graph
- Output: colored 3D point cloud + camera poses for every frame

### 2. Cross-Video Relocalization (Video 2 → Video 1 Map)

For each query frame from video 2:

1. **Visual retrieval**: DINOv2 features are extracted for all video 1 map frames and each video 2 query. Cosine similarity finds the most visually similar map frames.
2. **Spatial diversity selection**: From the top-30 visual matches, greedily selects K=5 reference frames that are spatially spread out in the reconstruction (minimum distance threshold), giving a wider baseline for pose estimation.
3. **VGGT inference**: The 5 reference frames + 1 query frame are fed through VGGT together. VGGT predicts relative poses for all 6 frames (the first frame is the reference with identity pose).
4. **Sim3 alignment**: The predicted positions of the 5 reference frames (in VGGT's local coordinate frame) are aligned to their known positions in the reconstruction via Procrustes/Umeyama alignment, estimating scale, rotation, and translation. This transform is applied to the query's predicted position to place it in the reconstruction's coordinate frame.

### 3. Output

- **Annotated PLY**: The video 1 point cloud with video 2 camera positions (red spheres), viewing directions (yellow lines), and video 1 trajectory (green dots) — viewable in MeshLab
- **Bird's eye visualization**: 2D plot showing the video 1 trajectory and relocalized video 2 positions
- **JSON results**: Per-query positions, latencies, DINOv2 similarities, and Sim3 scales

## Performance

| Metric | Value |
|--------|-------|
| Reconstruction (641 frames) | ~6 min |
| Relocalization per query | ~190ms |
| Relocalization throughput | ~5.2 Hz |
| Success rate | 100% (76/76) |
| GPU | H100 (Modal) |

## Prerequisites

- Python 3.10+
- [Modal](https://modal.com) account with GPU access
- `ffmpeg` installed locally
- OpenCV (`pip install opencv-python`)

```bash
pip install modal opencv-python
modal setup  # one-time auth
```

## Usage

### Reconstruct a video (Video 1)

Extract frames from your video into a directory of PNGs:

```bash
mkdir extract_images
ffmpeg -i video1.mp4 -vf "select=not(mod(n\,20))" -vsync vfr extract_images/frame_%06d.png
```

Run VGGT-Long reconstruction on Modal:

```bash
modal run run_modal.py
```

Edit the `images_dir` path in `run_modal.py:main()` to point to your extracted frames. Results (point cloud, camera poses) are saved to `results/`.

### Relocalize another video against the map

Edit `relocalize_modal.py:main()` to set:
- `map_frames_dir`: path to the video 1 extracted frames
- `video2_path`: path to video 2
- `start_time` / `end_time`: time range to relocalize (seconds)
- `query_interval`: frame sampling rate (e.g., 15 = every 15th frame)

```bash
modal run relocalize_modal.py
```

Results are saved to `results/relocalization_v1/`:
- `v1_map_with_v2_poses.ply` — open in MeshLab to see video 2 poses on the video 1 map
- `relocalization_birdseye.png` — bird's eye overview
- `reloc_results.json` — detailed per-query results

### View in MeshLab

```bash
open -a "MeshLab2025.07" results/relocalization_v1/v1_map_with_v2_poses.ply
```

Color legend:
- **Red spheres**: Video 2 camera positions
- **Yellow lines**: Camera viewing direction
- **Green dots**: Video 1 camera trajectory

## Architecture

```
relocalize_modal.py     # Cross-video relocalization pipeline (Modal)
├── Phase 1: VGGT-Long reconstruction of video 1
│   ├── Chunk-based inference (VGGT 1B model)
│   ├── Sim3 inter-chunk alignment
│   └── SALAD loop closure
├── Phase 2: Relocalize video 2 queries
│   ├── DINOv2 visual retrieval
│   ├── Spatial diversity reference selection
│   ├── VGGT 6-frame inference (5 refs + 1 query)
│   └── Procrustes Sim3 alignment to map
└── Output: annotated PLY + visualization + JSON

run_modal.py            # Standalone VGGT-Long reconstruction (Modal)
```

## Credits

- [VGGT](https://github.com/facebookresearch/vggt) — Vision Foundation Model for Generalizable Geometry Estimation
- [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long) — Extended VGGT for long video sequences with loop closure
- [DINOv2](https://github.com/facebookresearch/dinov2) — Visual feature extraction for retrieval
