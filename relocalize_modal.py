"""
Cross-video VGGT-Native Relocalization on Modal.

Phase 1: Reconstruct video 1 with VGGT-Long
Phase 2: Relocalize video 2 query frames (3:07-3:45) against video 1 map
Output: Annotated PLY with video 2 camera poses on video 1 point cloud
"""

import modal
import os
import io
import json
import tarfile
import subprocess

app = modal.App("vggt-relocalize")

vggt_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git", "wget", "curl", "ffmpeg")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "torchaudio==2.5.1",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "numpy==1.26.1",
        "Pillow",
        "huggingface_hub",
        "einops",
        "safetensors==0.5.3",
        "numba==0.61.2",
        "onnxruntime",
        "pyparsing",
        "importlib_metadata",
        "xformers==0.0.28.post3",
        "faiss-gpu-cu12",
        "pandas",
        "prettytable",
        "pytorch-lightning",
        "pytorch-metric-learning",
        "torchmetrics",
        "trimesh",
        "scipy",
        "matplotlib",
        "opencv-python-headless",
        "tqdm",
        "pyyaml",
        "pypose",
        "rich",
    )
    .run_commands("pip install 'numpy<2'")
)

weights_volume = modal.Volume.from_name("vggt-long-weights", create_if_missing=True)


def ensure_weights():
    vggt_weight = "/weights/model.pt"
    salad_weight = "/weights/dino_salad.ckpt"
    dino_weight = "/weights/dinov2_vitb14_pretrain.pth"

    if not os.path.exists(vggt_weight):
        print("Downloading VGGT weights (~5GB)...")
        subprocess.run(
            ["curl", "-L",
             "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt",
             "-o", vggt_weight], check=True)
        weights_volume.commit()

    if not os.path.exists(salad_weight):
        print("Downloading SALAD weights...")
        subprocess.run(
            ["curl", "-L",
             "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt",
             "-o", salad_weight], check=True)
        weights_volume.commit()

    if not os.path.exists(dino_weight):
        print("Downloading DINO weights...")
        subprocess.run(
            ["wget",
             "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
             "-O", dino_weight], check=True)
        weights_volume.commit()


@app.function(
    image=vggt_image,
    gpu="H100",
    timeout=7200,
    volumes={"/weights": weights_volume},
)
def run_relocalization(
    map_tar_bytes: bytes,
    query_tar_bytes: bytes,
    config_yaml: str,
) -> dict:
    import numpy as np
    import torch
    import glob
    import time
    import sys

    repo_dir = "/root/VGGT-Long"
    subprocess.run(
        ["git", "clone", "https://github.com/DengKaiCQ/VGGT-Long.git", repo_dir],
        check=True,
    )
    os.chdir(repo_dir)
    sys.path.insert(0, repo_dir)
    sys.path.insert(0, os.path.join(repo_dir, "base_models"))

    ensure_weights()

    weights_dir = os.path.join(repo_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    for f in ["model.pt", "dino_salad.ckpt", "dinov2_vitb14_pretrain.pth"]:
        src = f"/weights/{f}"
        dst = os.path.join(weights_dir, f)
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(src, dst)

    # =========================================================
    # PHASE 1: Reconstruct video 1 with VGGT-Long
    # =========================================================
    print("\n" + "=" * 60)
    print("PHASE 1: VGGT-Long Reconstruction (Video 1)")
    print("=" * 60)

    map_dir = "/root/map_images"
    os.makedirs(map_dir, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(map_tar_bytes), mode="r:gz") as tar:
        tar.extractall(map_dir)
    map_files = sorted(glob.glob(os.path.join(map_dir, "*.png")))
    print(f"Extracted {len(map_files)} video 1 frames")

    config_path = os.path.join(repo_dir, "configs", "reloc_config.yaml")
    with open(config_path, "w") as f:
        f.write(config_yaml)

    t0 = time.time()
    result = subprocess.run(
        ["python", "-u", "vggt_long.py", "--image_dir", map_dir, "--config", config_path],
        capture_output=True, text=True,
    )
    print(result.stdout[-3000:])
    if result.returncode != 0:
        print("STDERR:", result.stderr[-2000:])
        raise RuntimeError(f"VGGT-Long failed: {result.stderr[-1000:]}")
    reconstruction_time = time.time() - t0
    print(f"\nReconstruction took {reconstruction_time:.1f}s")

    exps_dir = os.path.join(repo_dir, "exps")
    exp_dirs = sorted(glob.glob(os.path.join(exps_dir, "*", "*")))
    if not exp_dirs:
        raise RuntimeError("No experiment output found")
    output_dir = exp_dirs[-1]

    # Load reconstruction results
    poses_file = os.path.join(output_dir, "camera_poses.txt")
    raw_poses = np.loadtxt(poses_file)
    recon_c2w = [raw_poses[i].reshape(4, 4) for i in range(raw_poses.shape[0])]
    print(f"Loaded {len(recon_c2w)} reconstruction poses")

    recon_positions = np.array([c2w[:3, 3] for c2w in recon_c2w])

    # =========================================================
    # PHASE 2: Relocalize video 2 queries against video 1 map
    # =========================================================
    print("\n" + "=" * 60)
    print("PHASE 2: Relocalize Video 2 against Video 1 Map")
    print("=" * 60)

    query_dir = "/root/query_images"
    os.makedirs(query_dir, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(query_tar_bytes), mode="r:gz") as tar:
        tar.extractall(query_dir)
    query_files = sorted(glob.glob(os.path.join(query_dir, "*.png")))
    print(f"Extracted {len(query_files)} video 2 query frames")

    from base_models.vggt.models.vggt import VGGT
    from base_models.vggt.utils.load_fn import load_and_preprocess_images
    from base_models.vggt.utils.pose_enc import pose_encoding_to_extri_intri

    print("Loading VGGT model...")
    model = VGGT()
    state_dict = torch.load("/weights/model.pt", map_location="cuda")
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model = model.to("cuda")
    dtype = torch.bfloat16

    # Build DINOv2 retrieval index over video 1 map frames
    print("Building DINOv2 retrieval index over video 1 map frames...")
    import torchvision.transforms as T
    from PIL import Image as PILImage

    try:
        dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False)
    except Exception:
        sys.path.insert(0, os.path.join(repo_dir, "LoopModels"))
        from dinov2.dinov2.models.vision_transformer import vit_base
        dino_model = vit_base(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)
    dino_state = torch.load("/weights/dinov2_vitb14_pretrain.pth", map_location="cuda")
    dino_model.load_state_dict(dino_state, strict=False)
    dino_model = dino_model.to("cuda").eval()

    dino_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def extract_dino_feature(img_path):
        img = PILImage.open(img_path).convert("RGB")
        tensor = dino_transform(img).unsqueeze(0).to("cuda")
        with torch.no_grad():
            feat = dino_model(tensor)
        return feat[0].cpu().numpy()

    map_features = []
    for i, mp in enumerate(map_files):
        feat = extract_dino_feature(mp)
        map_features.append(feat)
        if i % 100 == 0:
            print(f"  Map features: {i}/{len(map_files)}")
    map_features = np.array(map_features)
    map_features = map_features / (np.linalg.norm(map_features, axis=1, keepdims=True) + 1e-8)
    print(f"Map feature index: {map_features.shape}")

    K = 5

    def w2c_34_to_position(w2c_34):
        R = w2c_34[:3, :3]
        t = w2c_34[:3, 3]
        return -R.T @ t

    def procrustes_sim3(src, dst):
        n = src.shape[0]
        src_mean = src.mean(0)
        dst_mean = dst.mean(0)
        src_c = src - src_mean
        dst_c = dst - dst_mean
        src_spread = np.sqrt(np.sum(src_c**2) / n)
        if src_spread < 1e-6:
            return 1.0, np.eye(3), dst_mean - src_mean
        H = src_c.T @ dst_c / n
        U, S, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1, 1, d])
        R = Vt.T @ D @ U.T
        src_var = np.sum(src_c**2) / n
        s = np.trace(np.diag(S) @ D) / src_var
        t_vec = dst_mean - s * R @ src_mean
        return s, R, t_vec

    reloc_results = []

    for qi, query_path in enumerate(query_files):
        query_name = os.path.basename(query_path)

        query_feat = extract_dino_feature(query_path)
        query_feat = query_feat / (np.linalg.norm(query_feat) + 1e-8)
        similarities = map_features @ query_feat

        top_30_indices = np.argsort(-similarities)[:30]
        selected = [top_30_indices[0]]
        for candidate in top_30_indices[1:]:
            if len(selected) >= K:
                break
            cand_pos = recon_c2w[candidate][:3, 3]
            min_dist = min(
                np.linalg.norm(cand_pos - recon_c2w[s][:3, 3])
                for s in selected
            )
            if min_dist > 0.02 or len(selected) < 3:
                selected.append(candidate)
        for idx in top_30_indices:
            if len(selected) >= K:
                break
            if idx not in selected:
                selected.append(idx)

        top_k_indices = np.array(selected[:K])
        ref_paths = [map_files[i] for i in top_k_indices]
        top_sims = [float(similarities[i]) for i in top_k_indices]

        all_paths = ref_paths + [query_path]

        t_start = time.time()
        try:
            images = load_and_preprocess_images(all_paths).to("cuda")
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=dtype):
                    predictions = model(images)

            pose_enc = predictions["pose_enc"]
            extrinsics, intrinsics = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
            t_elapsed = time.time() - t_start

            all_local_positions = []
            for fi in range(extrinsics.shape[1]):
                pos = w2c_34_to_position(extrinsics[0, fi].cpu().numpy())
                all_local_positions.append(pos)

            ref_local_positions = np.array(all_local_positions[:K])
            query_local_pos = np.array(all_local_positions[K])
            ref_global_positions = np.array([recon_c2w[i][:3, 3] for i in top_k_indices])

            scale, R_align, t_align = procrustes_sim3(ref_local_positions, ref_global_positions)
            query_position = scale * (R_align @ query_local_pos) + t_align

            query_w2c = extrinsics[0, K].cpu().numpy()
            query_R_local = query_w2c[:3, :3]
            query_R_global = R_align @ query_R_local.T
            forward_dir = query_R_global[:, 2]

            reloc_results.append({
                "query_name": query_name,
                "pred_position": query_position.tolist(),
                "forward_dir": forward_dir.tolist(),
                "latency_ms": t_elapsed * 1000,
                "ref_map_indices": top_k_indices.tolist(),
                "ref_similarities": top_sims,
                "sim3_scale": float(scale),
                "success": True,
            })

            print(f"  Query {qi}/{len(query_files)}: {query_name} -> "
                  f"pos=[{query_position[0]:.3f}, {query_position[1]:.3f}, {query_position[2]:.3f}], "
                  f"scale={scale:.2f}, lat={t_elapsed*1000:.0f}ms, top_sim={top_sims[0]:.3f}")

        except Exception as e:
            import traceback
            t_elapsed = time.time() - t_start
            reloc_results.append({
                "query_name": query_name,
                "latency_ms": t_elapsed * 1000,
                "success": False,
                "error": str(e),
            })
            print(f"  Query {qi} FAILED: {e}")
            traceback.print_exc()

    # =========================================================
    # Build annotated PLY: video 1 point cloud + video 2 poses
    # =========================================================
    print("\nBuilding annotated PLY...")
    import trimesh

    pcd_dir = os.path.join(output_dir, "pcd")
    combined_ply = os.path.join(pcd_dir, "combined_pcd.ply")

    pc = trimesh.load(combined_ply)
    pts = np.array(pc.vertices)
    colors = np.array(pc.colors)[:, :3]
    print(f"Video 1 point cloud: {len(pts)} points")

    annotation_pts = []
    annotation_colors = []

    successful = [r for r in reloc_results if r["success"]]

    for r in successful:
        pos = np.array(r["pred_position"])
        fwd = np.array(r["forward_dir"])
        fwd = fwd / (np.linalg.norm(fwd) + 1e-8)

        # Red sphere for camera position
        for rad in np.linspace(0, 0.015, 4):
            if rad == 0:
                annotation_pts.append(pos)
                annotation_colors.append([255, 0, 0])
            else:
                for _ in range(80):
                    offset = np.random.randn(3)
                    offset = offset / np.linalg.norm(offset) * rad
                    annotation_pts.append(pos + offset)
                    annotation_colors.append([255, 0, 0])

        # Yellow arrow for forward direction
        for t in np.linspace(0.02, 0.12, 30):
            annotation_pts.append(pos + fwd * t)
            annotation_colors.append([255, 255, 0])

    # Green markers for video 1 trajectory
    for i in range(0, len(recon_positions), 3):
        pos = recon_positions[i]
        for rad in np.linspace(0, 0.008, 3):
            if rad == 0:
                annotation_pts.append(pos)
                annotation_colors.append([0, 200, 0])
            else:
                for _ in range(20):
                    offset = np.random.randn(3)
                    offset = offset / np.linalg.norm(offset) * rad
                    annotation_pts.append(pos + offset)
                    annotation_colors.append([0, 200, 0])

    annotation_pts = np.array(annotation_pts)
    annotation_colors = np.array(annotation_colors, dtype=np.uint8)
    print(f"Annotation points: {len(annotation_pts)} (red=v2 cameras, yellow=direction, green=v1 trajectory)")

    all_pts = np.vstack([pts, annotation_pts])
    all_colors = np.vstack([colors, annotation_colors])
    all_colors_rgba = np.hstack([all_colors, np.full((len(all_colors), 1), 255, dtype=np.uint8)])

    # Export annotated PLY
    annotated_pc = trimesh.PointCloud(vertices=all_pts, colors=all_colors_rgba)
    annotated_ply_path = "/root/annotated_map.ply"
    annotated_pc.export(annotated_ply_path)

    output_files = {}
    with open(annotated_ply_path, "rb") as f:
        output_files["v1_map_with_v2_poses.ply"] = f.read()

    # Also save the raw video 1 point cloud
    with open(combined_ply, "rb") as f:
        output_files["v1_combined_pcd.ply"] = f.read()

    # Camera poses from reconstruction
    with open(os.path.join(output_dir, "camera_poses.txt"), "rb") as f:
        output_files["v1_camera_poses.txt"] = f.read()

    output_files["reloc_results.json"] = json.dumps({
        "reconstruction_time_s": reconstruction_time,
        "num_map_frames": len(map_files),
        "num_query_frames": len(query_files),
        "num_successful": len(successful),
        "num_refs_per_query": K,
        "avg_latency_ms": float(np.mean([r["latency_ms"] for r in reloc_results])),
        "per_query": reloc_results,
    }, indent=2).encode()

    # Visualization
    print("Generating visualization...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if successful:
        pred_positions = np.array([r["pred_position"] for r in successful])
        recon_xy = recon_positions[:, [0, 2]]
        pred_xy = pred_positions[:, [0, 2]]

        fig, axes = plt.subplots(1, 2, figsize=(20, 10))

        ax = axes[0]
        ax.plot(recon_xy[:, 0], recon_xy[:, 1], 'b-', linewidth=0.5, alpha=0.4, label='Video 1 trajectory')
        ax.scatter(recon_xy[0, 0], recon_xy[0, 1], c='blue', s=100, marker='s', zorder=5, label='Video 1 start')
        ax.scatter(pred_xy[:, 0], pred_xy[:, 1], c='red', s=60, zorder=5, label='Video 2 relocalized (3:07-3:45)')
        ax.plot(pred_xy[:, 0], pred_xy[:, 1], 'r--', linewidth=0.5, alpha=0.5)
        ax.set_xlabel('X'); ax.set_ylabel('Z')
        ax.set_title('Bird\'s Eye: Video 2 on Video 1 Map')
        ax.legend(); ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

        ax = axes[1]
        pad = 0.15 * max(pred_xy[:, 0].ptp(), pred_xy[:, 1].ptp(), 0.5)
        x_min, x_max = pred_xy[:, 0].min() - pad, pred_xy[:, 0].max() + pad
        y_min, y_max = pred_xy[:, 1].min() - pad, pred_xy[:, 1].max() + pad
        mask = ((recon_xy[:, 0] >= x_min - pad) & (recon_xy[:, 0] <= x_max + pad) &
                (recon_xy[:, 1] >= y_min - pad) & (recon_xy[:, 1] <= y_max + pad))
        ax.plot(recon_xy[mask, 0], recon_xy[mask, 1], 'b-', linewidth=1, alpha=0.5, label='Video 1')
        ax.scatter(pred_xy[:, 0], pred_xy[:, 1], c='red', s=80, zorder=5, label='Video 2')
        ax.plot(pred_xy[:, 0], pred_xy[:, 1], 'r--', linewidth=1, alpha=0.5)
        for i in range(len(pred_xy)):
            ax.annotate(str(i), (pred_xy[i, 0], pred_xy[i, 1]),
                       fontsize=8, ha='center', va='bottom', color='darkred', fontweight='bold')
        ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
        ax.set_xlabel('X'); ax.set_ylabel('Z')
        ax.set_title('Zoomed: Relocalized Video 2')
        ax.legend(); ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150)
        plt.close()
        output_files["relocalization_birdseye.png"] = buf.getvalue()

    print(f"\nCollected {len(output_files)} output files")
    return output_files


@app.local_entrypoint()
def main():
    import numpy as np

    map_frames_dir = os.path.expanduser("~/Programming/VGGT-Long/extract_images_v1")
    video2_path = os.path.expanduser("~/Downloads/slam_eval_data_2/front-wide.mp4")
    output_dir = os.path.expanduser("~/Programming/VGGT-Long/results/relocalization_v1")
    os.makedirs(output_dir, exist_ok=True)

    # Pack video 1 map frames
    map_files = sorted([f for f in os.listdir(map_frames_dir) if f.endswith(".png")])
    print(f"Video 1 map frames: {len(map_files)}")

    print("Packing video 1 map frames...")
    map_tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=map_tar_buffer, mode="w:gz") as tar:
        for fname in map_files:
            fpath = os.path.join(map_frames_dir, fname)
            tar.add(fpath, arcname=fname)
    map_tar_bytes = map_tar_buffer.getvalue()
    print(f"Map tar: {len(map_tar_bytes) / 1024 / 1024:.1f} MB")

    # Extract video 2 query frames (3:07 to 3:45)
    import cv2
    print("\nExtracting video 2 query frames (3:07-3:45)...")
    cap = cv2.VideoCapture(video2_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video 2: {total_frames} frames, {fps:.0f} fps")

    start_time = 3 * 60 + 7
    end_time = 3 * 60 + 45
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    query_interval = 15

    query_tar_buffer = io.BytesIO()
    query_count = 0
    with tarfile.open(fileobj=query_tar_buffer, mode="w:gz") as tar:
        for idx in range(start_frame, end_frame, query_interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            fname = f"query_{idx:06d}.png"
            _, buf = cv2.imencode(".png", frame)
            info = tarfile.TarInfo(name=fname)
            info.size = len(buf)
            tar.addfile(info, io.BytesIO(buf.tobytes()))
            query_count += 1
    cap.release()
    query_tar_bytes = query_tar_buffer.getvalue()
    print(f"Query frames: {query_count}")
    print(f"Query tar: {len(query_tar_bytes) / 1024 / 1024:.1f} MB")

    config_yaml = """
Weights:
  model: 'VGGT'
  VGGT: './weights/model.pt'
  DBoW: './weights/ORBvoc.txt'
  SALAD: './weights/dino_salad.ckpt'
  DNIO: './weights/dinov2_vitb14_pretrain.pth'

Model:
  chunk_size: 60
  overlap: 30
  loop_chunk_size: 20
  loop_enable: True
  useDBoW: False
  delete_temp_files: True
  align_method: 'numba'
  using_sim3: True
  reference_frame_mid: False
  calib: False
  h: 480
  w: 640

  IRLS:
    delta: 0.1
    max_iters: 5
    tol: 1e-9

  Pointcloud_Save:
    sample_ratio: 0.02
    conf_threshold_coef: 0.75
    use_confidence_filtering: true

Loop:
  DBoW:
    thresh: 0.034
    num_repeat: 3
    NMS: 25

  SALAD:
    image_size: [336, 336]
    batch_size: 32
    similarity_threshold: 0.85
    top_k: 5
    use_nms: True
    nms_threshold: 25

  SIM3_Optimizer:
    lang_version: 'python'
    max_iterations: 30
    lambda_init: 1e-6
"""

    print("\n" + "=" * 60)
    print("Submitting to Modal H100...")
    print("=" * 60)

    results = run_relocalization.remote(
        map_tar_bytes=map_tar_bytes,
        query_tar_bytes=query_tar_bytes,
        config_yaml=config_yaml,
    )

    print(f"\nReceived {len(results)} result files")
    for name, data in results.items():
        path = os.path.join(output_dir, name)
        with open(path, "wb") as f:
            f.write(data)
        size_str = f"{len(data) / 1024:.1f} KB" if len(data) < 1024 * 1024 else f"{len(data) / 1024 / 1024:.1f} MB"
        print(f"  Saved {name} ({size_str})")

    reloc_json_path = os.path.join(output_dir, "reloc_results.json")
    if os.path.exists(reloc_json_path):
        with open(reloc_json_path) as f:
            reloc = json.load(f)
        print("\n" + "=" * 60)
        print("RELOCALIZATION SUMMARY")
        print("=" * 60)
        print(f"Reconstruction time (video 1): {reloc['reconstruction_time_s']:.1f}s")
        print(f"Video 1 map frames: {reloc['num_map_frames']}")
        print(f"Video 2 query frames: {reloc['num_query_frames']}")
        print(f"Successful: {reloc['num_successful']}/{reloc['num_query_frames']}")
        print(f"Avg latency: {reloc['avg_latency_ms']:.1f}ms")

    ply_path = os.path.join(output_dir, "v1_map_with_v2_poses.ply")
    if os.path.exists(ply_path):
        print(f"\nAnnotated PLY: {ply_path}")
        print("Red = video 2 camera positions, Yellow = view direction, Green = video 1 trajectory")

    print(f"\nAll results saved to: {output_dir}")
