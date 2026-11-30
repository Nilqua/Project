import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BASE_DIR = os.path.join(PROJECT_ROOT, "Dataset", "ThaiH2H")


def mix_pair(left_file, audio_dir, mixed_dir):
    idx = left_file.split("_")[0]
    right_file = f"{idx}_right.wav"
    out_file = f"{idx}_mixed.wav"

    left_path = os.path.join(audio_dir, left_file)
    right_path = os.path.join(audio_dir, right_file)
    out_path = os.path.join(mixed_dir, out_file)

    if not os.path.exists(right_path) or os.path.exists(out_path):
        return

    cmd = [
        "ffmpeg", "-y", "-i", left_path, "-i", right_path,
        "-filter_complex", "amix=inputs=2:duration=longest",
        "-ac", "1",      # Ensure mono output
        "-ar", "16000",  # Set 16kHz for speech models
        out_path,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description="Mix stereo left/right H2H audio pairs into 16kHz mono.")
    parser.add_argument("--base_dir", default=DEFAULT_BASE_DIR, help="Path to ThaiH2H dataset folder")
    args = parser.parse_args()

    audio_dir = os.path.join(args.base_dir, "audiofiles")
    mixed_dir = os.path.join(args.base_dir, "mixed_audio")
    os.makedirs(mixed_dir, exist_ok=True)

    left_files = [f for f in os.listdir(audio_dir) if f.endswith("_left.wav")]
    print(f"Mixing {len(left_files)} pairs of audio...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        executor.map(lambda f: mix_pair(f, audio_dir, mixed_dir), left_files)

    print(f"Finished mixing audio to {mixed_dir}")


if __name__ == "__main__":
    main()
