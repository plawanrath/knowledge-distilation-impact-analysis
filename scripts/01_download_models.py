"""Download teacher and student models from HuggingFace and convert to MLX format."""
import os
import subprocess
import yaml


def download_models(config_path="config.yaml"):
    cfg = yaml.safe_load(open(config_path))
    models_dir = cfg["distillation"]["models_dir"]

    teachers_dir = os.path.join(models_dir, "teachers")
    students_dir = os.path.join(models_dir, "students")
    os.makedirs(teachers_dir, exist_ok=True)
    os.makedirs(students_dir, exist_ok=True)

    # Download teachers
    print("=" * 60)
    print("Downloading teacher models...")
    print("=" * 60)
    for model_cfg in cfg["teachers"]:
        out = os.path.join(teachers_dir, f"{model_cfg['name']}-bf16")
        if os.path.exists(out):
            print(f"Skipping {out} (already exists)")
            continue
        print(f"Downloading {model_cfg['hf_path']} -> {out}")
        cmd = [
            "python", "-m", "mlx_lm", "convert",
            "--hf-path", model_cfg["hf_path"],
            "--mlx-path", out,
        ]
        try:
            subprocess.run(cmd, check=True)
            print(f"Done: {out}")
        except subprocess.CalledProcessError as e:
            print(f"ERROR: Failed to download {model_cfg['hf_path']} (exit code {e.returncode})")
            print(f"  If this is a gated model, visit https://huggingface.co/{model_cfg['hf_path']} to request access.")
            continue

    # Download students
    print("\n" + "=" * 60)
    print("Downloading student models...")
    print("=" * 60)
    for model_cfg in cfg["students"]:
        out = os.path.join(students_dir, f"{model_cfg['name']}-bf16")
        if os.path.exists(out):
            print(f"Skipping {out} (already exists)")
            continue
        print(f"Downloading {model_cfg['hf_path']} -> {out}")
        cmd = [
            "python", "-m", "mlx_lm", "convert",
            "--hf-path", model_cfg["hf_path"],
            "--mlx-path", out,
        ]
        try:
            subprocess.run(cmd, check=True)
            print(f"Done: {out}")
        except subprocess.CalledProcessError as e:
            print(f"ERROR: Failed to download {model_cfg['hf_path']} (exit code {e.returncode})")
            continue

    print("\nAll model downloads complete.")


if __name__ == "__main__":
    download_models()
