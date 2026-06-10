import modal
import os

app = modal.App("vggt-long")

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
        "gradio",
        "pypose",
        "rich",
    )
    .run_commands("pip install 'numpy<2'")
)

weights_volume = modal.Volume.from_name("vggt-long-weights", create_if_missing=True)


@app.function(
    image=vggt_image,
    gpu="H100",
    timeout=7200,
    volumes={"/weights": weights_volume},
)
def run_vggt_long(image_tar_bytes: bytes, config_yaml: str) -> dict:
    import subprocess
    import tarfile
    import io
    import glob
    import shutil
    import yaml

    repo_dir = "/root/VGGT-Long"
    subprocess.run(
        ["git", "clone", "https://github.com/DengKaiCQ/VGGT-Long.git", repo_dir],
        check=True,
    )
    os.chdir(repo_dir)

    # Extract images
    image_dir = os.path.join(repo_dir, "extract_images")
    os.makedirs(image_dir, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(image_tar_bytes), mode="r:gz") as tar:
        tar.extractall(image_dir)
    num_images = len(glob.glob(os.path.join(image_dir, "*.png")))
    print(f"Extracted {num_images} images")

    # Download weights if not cached
    weights_dir = os.path.join(repo_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)

    vggt_weight = "/weights/model.pt"
    salad_weight = "/weights/dino_salad.ckpt"
    dino_weight = "/weights/dinov2_vitb14_pretrain.pth"

    if not os.path.exists(vggt_weight):
        print("Downloading VGGT weights (~5GB)...")
        subprocess.run(
            [
                "curl",
                "-L",
                "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt",
                "-o",
                vggt_weight,
            ],
            check=True,
        )
        weights_volume.commit()
    else:
        print("VGGT weights found in cache")

    if not os.path.exists(salad_weight):
        print("Downloading SALAD weights...")
        subprocess.run(
            [
                "curl",
                "-L",
                "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt",
                "-o",
                salad_weight,
            ],
            check=True,
        )
        weights_volume.commit()
    else:
        print("SALAD weights found in cache")

    if not os.path.exists(dino_weight):
        print("Downloading DINO weights...")
        subprocess.run(
            [
                "wget",
                "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
                "-O",
                dino_weight,
            ],
            check=True,
        )
        weights_volume.commit()
    else:
        print("DINO weights found in cache")

    # Symlink weights
    for f in ["model.pt", "dino_salad.ckpt", "dinov2_vitb14_pretrain.pth"]:
        src = f"/weights/{f}"
        dst = os.path.join(weights_dir, f)
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(src, dst)

    # Write config
    config_path = os.path.join(repo_dir, "configs", "modal_config.yaml")
    with open(config_path, "w") as f:
        f.write(config_yaml)

    print("Starting VGGT-Long inference...", flush=True)
    result = subprocess.run(
        ["python", "-u", "vggt_long.py", "--image_dir", image_dir, "--config", config_path],
        capture_output=True,
        text=True,
    )
    print(result.stdout, flush=True)
    if result.returncode != 0:
        print("STDERR:", result.stderr, flush=True)
        raise RuntimeError(f"VGGT-Long failed with code {result.returncode}\n{result.stderr[-2000:]}")

    # Find the output directory
    exps_dir = os.path.join(repo_dir, "exps")
    exp_dirs = sorted(glob.glob(os.path.join(exps_dir, "*", "*")))
    if not exp_dirs:
        raise RuntimeError("No experiment output found")
    output_dir = exp_dirs[-1]
    print(f"Output directory: {output_dir}")

    # Collect results into a tar
    results = {}

    # Get PLY files
    pcd_dir = os.path.join(output_dir, "pcd")
    combined_ply = os.path.join(pcd_dir, "combined_pcd.ply")
    if os.path.exists(combined_ply):
        with open(combined_ply, "rb") as f:
            results["combined_pcd.ply"] = f.read()

    # Get camera poses
    poses_file = os.path.join(output_dir, "camera_poses.txt")
    if os.path.exists(poses_file):
        with open(poses_file, "rb") as f:
            results["camera_poses.txt"] = f.read()

    poses_ply = os.path.join(output_dir, "camera_poses.ply")
    if os.path.exists(poses_ply):
        with open(poses_ply, "rb") as f:
            results["camera_poses.ply"] = f.read()

    # Get intrinsics
    intrinsics_file = os.path.join(output_dir, "intrinsic.txt")
    if os.path.exists(intrinsics_file):
        with open(intrinsics_file, "rb") as f:
            results["intrinsic.txt"] = f.read()

    # Get loop closure visualization
    sim3_png = os.path.join(output_dir, "sim3_opt_result.png")
    if os.path.exists(sim3_png):
        with open(sim3_png, "rb") as f:
            results["sim3_opt_result.png"] = f.read()

    # Get config copy
    for f in glob.glob(os.path.join(output_dir, "*.yaml")):
        with open(f, "rb") as fh:
            results[os.path.basename(f)] = fh.read()

    # Also grab individual ply chunks
    for f in sorted(glob.glob(os.path.join(pcd_dir, "*_pcd.ply"))):
        name = os.path.basename(f)
        with open(f, "rb") as fh:
            results[name] = fh.read()

    print(f"Collected {len(results)} result files")
    return results


@app.local_entrypoint()
def main():
    import tarfile
    import io

    images_dir = os.path.expanduser("~/VGGT-Long/extract_images")
    output_dir = os.path.expanduser("~/VGGT-Long/results")
    os.makedirs(output_dir, exist_ok=True)

    # Create tar of images
    print("Packing images...")
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w:gz") as tar:
        for fname in sorted(os.listdir(images_dir)):
            if fname.endswith(".png"):
                tar.add(os.path.join(images_dir, fname), arcname=fname)
    tar_bytes = tar_buffer.getvalue()
    print(f"Image tar size: {len(tar_bytes) / 1024 / 1024:.1f} MB")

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
  h: 388
  w: 518

  IRLS:
    delta: 0.1
    max_iters: 5
    tol: 1e-9

  Pointcloud_Save:
    sample_ratio: 0.015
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

    print("Submitting to Modal H100...")
    results = run_vggt_long.remote(tar_bytes, config_yaml)

    print(f"Received {len(results)} result files")
    for name, data in results.items():
        path = os.path.join(output_dir, name)
        with open(path, "wb") as f:
            f.write(data)
        print(f"  Saved {name} ({len(data) / 1024:.1f} KB)")

    print(f"\nResults saved to {output_dir}")
    combined_ply = os.path.join(output_dir, "combined_pcd.ply")
    if os.path.exists(combined_ply):
        print(f"Point cloud: {combined_ply}")
