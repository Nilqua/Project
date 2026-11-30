import argparse
import os
import torch
from dotenv import load_dotenv
from pyannote.audio import Pipeline

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
HF_TOKEN = os.environ["HF_TOKEN"]
DEFAULT_AUDIO_PATH = os.path.join(PROJECT_ROOT, "Dataset", "ThaiH2H", "mixed_audio", "1_mixed.wav")

def run_diarization(audio_path):
    print(f"Loading pyannote pipeline... (This might take a while for the first time)")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=HF_TOKEN
    )

    # ส่งเข้า GPU ถ้ามี
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(device)

    print(f"Analyzing audio: {audio_path}")
    diarization = pipeline(audio_path)

    # พิมพ์ผลลัพธ์ว่าใครพูดช่วงไหนบ้าง
    print("Diarization Results:")
    # เวอร์ชันใหม่ return DiarizeOutput ต้องดึง .speaker_diarization ออกมาก่อน
    annotation = diarization.speaker_diarization
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        print(f"[{turn.start:05.1f}s - {turn.end:05.1f}s] Speaker {speaker}")
    return annotation

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run pyannote speaker diarization on a mixed call audio file.")
    parser.add_argument("--audio_path", default=DEFAULT_AUDIO_PATH, help="Path to input audio file")
    args = parser.parse_args()
    run_diarization(args.audio_path)
