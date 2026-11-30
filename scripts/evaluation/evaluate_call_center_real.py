#!/usr/bin/env python3
"""
Evaluate real Call Center conversation using trained Wav2Vec2 model:
- Uses Sliding Window (Window: 4.0s, Hop: 1.0s) with Batched GPU Inference.
- Calculates Continuous Expected Valence from Softmax Probabilities.
- Produces dynamic, realistic Emotion Timeline, Phase Shift, and KPI graphs.
"""

import os
import csv
import argparse
import numpy as np
import librosa
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForAudioClassification

plt.switch_backend('Agg')
plt.rcParams['font.family'] = ['Arundina Sans', 'DejaVu Sans', 'sans-serif']

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "Models", "best_wav2vec_both.pt")
DEFAULT_MODEL_NAME = "airesearch/wav2vec2-large-xlsr-53-th"
DEFAULT_LABELING_DIR = os.path.join(PROJECT_ROOT, "Dataset", "h2h_labeling")
DEFAULT_AUDIO_DIR = os.path.join(DEFAULT_LABELING_DIR, "audio")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "real_calls")

CLASSES = ["Angry", "Frustrated", "Happy", "Neutral", "Sad"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

VALENCE_MAP = {
    "Angry": -2.0,
    "Frustrated": -1.0,
    "Sad": -0.5,
    "Neutral": 0.0,
    "Happy": 1.0
}

WINDOW_SEC = 4.0
HOP_SEC = 1.0


def load_model(model_path, model_name, device):
    print(f"Loading Wav2Vec2 Feature Extractor ({model_name})...")
    fe = AutoFeatureExtractor.from_pretrained(model_name)
    
    print(f"Instantiating model from config...")
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=len(CLASSES),
        label2id=CLASS_TO_IDX,
        id2label=IDX_TO_CLASS
    )
    model = AutoModelForAudioClassification.from_config(config)
    
    print(f"Loading trained weights from: {model_path}...")
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("Model loaded successfully into evaluation mode.")
    return model, fe


def get_active_spans_from_csv(call_csv):
    """Get active speech time spans for customer and agent."""
    cust_spans = []
    agent_spans = []
    with open(call_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            start = float(r["start_sec"])
            end = float(r["end_sec"])
            spk = r["speaker"].lower()
            if spk == "customer":
                cust_spans.append((start, end))
            else:
                agent_spans.append((start, end))
    return cust_spans, agent_spans


def scan_channel_sliding_window(wav, sr, model, fe, device, active_spans=None, batch_size=4):
    total_samples = len(wav)
    win_samples = int(WINDOW_SEC * sr)
    hop_samples = int(HOP_SEC * sr)
    
    timestamps = []
    chunks = []
    
    t = 0
    while t + win_samples <= total_samples:
        start_sec = t / sr
        end_sec = (t + win_samples) / sr
        mid_sec = (start_sec + end_sec) / 2.0
        chunk = wav[t : t + win_samples]
        
        rms = np.sqrt(np.mean(chunk**2))
        
        is_active = True
        if active_spans:
            # Overlap with active speech (buffer of 0.5s)
            is_active = any(not (end_sec < s - 0.5 or start_sec > e + 0.5) for s, e in active_spans)
        
        if is_active and rms > 0.003:
            timestamps.append(mid_sec)
            chunks.append(chunk)
        t += hop_samples

    if not chunks:
        return np.array([]), np.array([]), [], []

    valences = []
    emotions = []
    probs_list = []
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        inputs = fe(
            batch_chunks,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=win_samples,
            return_attention_mask=True,
            do_normalize=True
        )
        input_values = inputs.input_values.to(device)
        attention_mask = inputs.attention_mask.to(device)
        
        with torch.no_grad():
            outputs = model(input_values=input_values, attention_mask=attention_mask)
            batch_probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()
        
        for p in batch_probs:
            # Continuous Expected Valence
            v = sum(p[idx] * VALENCE_MAP[CLASSES[idx]] for idx in range(len(CLASSES)))
            dom_idx = np.argmax(p)
            valences.append(v)
            emotions.append(CLASSES[dom_idx])
            probs_list.append(p)
            
    return np.array(timestamps), np.array(valences), emotions, probs_list


def smooth_curve(times, values, window_len=5):
    """Light moving average smoothing for organic curve."""
    if len(values) < window_len:
        return values
    kernel = np.ones(window_len) / window_len
    smoothed = np.convolve(values, kernel, mode='same')
    smoothed[0] = values[0]
    smoothed[-1] = values[-1]
    return smoothed


def calculate_qa_score(cust_times, cust_valences, agent_times, agent_valences, agent_emotions, total_duration):
    p1_limit = total_duration * 0.20
    p3_limit = total_duration * 0.80

    # Customer phases
    p1_vals = cust_valences[cust_times <= p1_limit]
    p2_vals = cust_valences[(cust_times > p1_limit) & (cust_times <= p3_limit)]
    p3_vals = cust_valences[cust_times > p3_limit]

    p1_mean = float(np.mean(p1_vals)) if len(p1_vals) > 0 else float(cust_valences[0])
    p2_mean = float(np.mean(p2_vals)) if len(p2_vals) > 0 else p1_mean
    p3_mean = float(np.mean(p3_vals)) if len(p3_vals) > 0 else float(cust_valences[-1])

    # Agent demeanor
    agent_angry_count = sum(1 for e in agent_emotions if e == "Angry")
    agent_frust_count = sum(1 for e in agent_emotions if e == "Frustrated")
    total_agent_windows = max(1, len(agent_emotions))

    # Calculate percentage
    angry_pct = (agent_angry_count / total_agent_windows) * 100
    frust_pct = (agent_frust_count / total_agent_windows) * 100

    if angry_pct > 5.0:
        agent_score = -2.0
        agent_note = f"Hostile tone detected ({angry_pct:.1f}% of windows)"
        flagged = True
    elif frust_pct > 25.0:
        agent_score = -0.5
        agent_note = f"Mild irritation detected ({frust_pct:.1f}% of windows)"
        flagged = False
    else:
        agent_score = +1.0
        agent_note = "Calm & Professional composure maintained"
        flagged = False

    # Customer shift
    shift = p3_mean - p1_mean
    if p1_mean < -0.3 and p3_mean >= 0.2:
        cust_score = +1.0
        cust_note = "Outstanding De-escalation (Negative -> Happy)"
    elif p1_mean < -0.3 and p3_mean >= -0.4:
        cust_score = +0.5
        cust_note = "Successful De-escalation (Negative -> Neutral)"
    elif p1_mean >= -0.3 and p3_mean >= 0.3:
        cust_score = +1.0
        cust_note = "Value-Added Service (Neutral -> Happy)"
    elif p1_mean >= -0.4 and p3_mean >= -0.4:
        cust_score = 0.0
        cust_note = "Standard Service (Neutral -> Neutral)"
    elif p1_mean < -0.4 and p3_mean < -0.4:
        cust_score = -1.0
        cust_note = "Unresolved Dispute (Negative -> Negative)"
    else:
        cust_score = -2.0
        cust_note = "Service Degradation (Neutral -> Negative)"
        flagged = True

    base_score = 3.0
    raw_final = base_score + agent_score + cust_score
    final_score = max(0.0, min(5.0, raw_final))

    if flagged:
        status_text = "FLAGGED FOR SUPERVISOR REVIEW"
        status_color = "#E63946"
    elif final_score >= 4.5:
        status_text = "PASSED - EXCELLENT SERVICE QUALITY"
        status_color = "#2A9D8F"
    else:
        status_text = "PASSED - STANDARD QUALITY"
        status_color = "#457B9D"

    # Distribution based on continuous valence ranges
    dist = {
        "Angry": round(float(np.mean(cust_valences < -1.5)) * 100, 1),
        "Frustrated": round(float(np.mean((cust_valences >= -1.5) & (cust_valences < -0.5))) * 100, 1),
        "Sad": round(float(np.mean((cust_valences >= -0.5) & (cust_valences < -0.15))) * 100, 1),
        "Neutral": round(float(np.mean((cust_valences >= -0.15) & (cust_valences < 0.4))) * 100, 1),
        "Happy": round(float(np.mean(cust_valences >= 0.4)) * 100, 1)
    }

    return {
        "final_score": final_score,
        "base_score": base_score,
        "agent_score": agent_score,
        "agent_note": agent_note,
        "cust_score": cust_score,
        "cust_note": cust_note,
        "status_text": status_text,
        "status_color": status_color,
        "flagged": flagged,
        "p1_mean": p1_mean,
        "p2_mean": p2_mean,
        "p3_mean": p3_mean,
        "shift": shift,
        "dist": dist
    }


def plot_real_timeline(c_times, c_vals, a_times, a_vals, total_duration, cid, save_paths):
    fig, ax = plt.subplots(figsize=(15, 6), dpi=300)
    fig.patch.set_facecolor('#FAF9F6')
    ax.set_facecolor('#FFFFFF')

    # Color background zones
    ax.axhspan(0.5, 1.3, facecolor='#E8F5E9', alpha=0.5, label='_nolegend_')
    ax.axhspan(-0.25, 0.5, facecolor='#F8F9FA', alpha=0.5, label='_nolegend_')
    ax.axhspan(-0.75, -0.25, facecolor='#FFF3E0', alpha=0.5, label='_nolegend_')
    ax.axhspan(-1.5, -0.75, facecolor='#FFEBEE', alpha=0.5, label='_nolegend_')
    ax.axhspan(-2.3, -1.5, facecolor='#FFCDD2', alpha=0.5, label='_nolegend_')

    # Smooth the curves slightly for organic visualization
    c_smooth = smooth_curve(c_times, c_vals, window_len=5)
    a_smooth = smooth_curve(a_times, a_vals, window_len=5)

    # Plot lines
    ax.plot(c_times, c_smooth, color='#E63946', linewidth=2.8,
            label='Customer Emotion (Left Channel)', alpha=0.9)
    ax.plot(a_times, a_smooth, color='#1D3557', linewidth=2.8,
            label='Agent Emotion (Right Channel)', alpha=0.9)

    ax.axhline(0, color='#8D99AE', linestyle='--', linewidth=1.2, alpha=0.7)

    ax.set_yticks([-2.0, -1.0, -0.5, 0.0, 1.0])
    ax.set_yticklabels(['Angry (-2)', 'Frustrated (-1)', 'Sad (-0.5)', 'Neutral (0)', 'Happy (+1)'],
                       fontsize=10, fontweight='medium')
    ax.set_ylim(-2.3, 1.3)
    ax.set_xlim(0, total_duration + 2)
    ax.set_xlabel('Call Timeline (Seconds)', fontsize=11, fontweight='bold', labelpad=8)
    ax.set_ylabel('Emotion Valence', fontsize=11, fontweight='bold', labelpad=8)
    ax.set_title('Emotion Graph', fontsize=14, fontweight='bold', pad=12, color='#1D3557')

    ax.grid(True, linestyle=':', alpha=0.5, color='#CBD5E1')
    ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
    plt.tight_layout()

    for p in save_paths:
        plt.savefig(p, bbox_inches='tight')
        print(f"Saved: {p}")
    plt.close()


def plot_real_phase(qa, cid, save_paths):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    fig.patch.set_facecolor('#FAF9F6')
    ax.set_facecolor('#FFFFFF')

    means = [qa["p1_mean"], qa["p2_mean"], qa["p3_mean"]]
    phases = ['Initial Phase\n(Opening 20%)', 'Mid Phase\n(Investigation 60%)', 'Final Phase\n(Closing 20%)']

    colors = []
    for m in means:
        if m < -0.8:
            colors.append('#E63946')
        elif m < 0.2:
            colors.append('#F4A261')
        else:
            colors.append('#2A9D8F')

    bars = ax.bar(phases, means, color=colors, width=0.52, edgecolor='#1D3557', linewidth=1.2, alpha=0.85)
    ax.axhline(0, color='#8D99AE', linestyle='--', linewidth=1.2)

    for bar, val in zip(bars, means):
        y_pos = val + 0.12 if val >= 0 else val - 0.22
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:+.2f}",
                ha='center', va='bottom' if val < 0 else 'top',
                fontsize=12, fontweight='bold', color='#1D3557')

    shift = qa["shift"]
    arrow_color = '#2A9D8F' if shift >= 0 else '#E63946'
    shift_label = f"+{shift:.2f} Valence Shift\n(De-escalation Success)" if shift >= 0 else f"{shift:.2f} Negative Shift"

    ax.annotate('', xy=(2, means[2] + 0.25), xytext=(0, means[0] + 0.25),
                arrowprops=dict(arrowstyle="->", color=arrow_color, lw=3, mutation_scale=20))
    ax.text(1.0, max(means) + 0.45, shift_label,
            ha='center', va='bottom', fontsize=11, fontweight='bold', color=arrow_color,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFFFFF", ec=arrow_color, lw=1.5))

    ax.set_ylim(-2.2, 1.8)
    ax.set_yticks([-2.0, -1.0, 0.0, 1.0])
    ax.set_yticklabels(['Angry (-2.0)', 'Frustrated (-1.0)', 'Neutral (0.0)', 'Happy (+1.0)'], fontsize=10)
    ax.set_ylabel('Customer Average Valence', fontsize=11, fontweight='bold', labelpad=8)
    ax.set_title('Phase-Based Emotion Shift', fontsize=14, fontweight='bold', pad=12, color='#1D3557')
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    plt.tight_layout()
    for p in save_paths:
        plt.savefig(p, bbox_inches='tight')
        print(f"Saved: {p}")
    plt.close()


def plot_real_kpi(qa, cid, save_paths):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300, gridspec_kw={'width_ratios': [1.2, 1]})
    fig.patch.set_facecolor('#FAF9F6')
    ax1.set_facecolor('#FFFFFF')
    ax2.set_facecolor('#FFFFFF')

    # LEFT: Scorecard
    ax1.axis('off')
    final_score = qa["final_score"]
    status_text = qa["status_text"]
    status_col = qa["status_color"]

    ax1.text(0.05, 0.95, "SERVICE QUALITY EVALUATION", fontsize=11, fontweight='bold', color='#6C757D')
    ax1.text(0.05, 0.86, f"{final_score:.1f} / 5.0", fontsize=34, fontweight='bold', color=status_col)

    badge = patches.FancyBboxPatch((0.05, 0.72), 0.88, 0.09, boxstyle="round,pad=0.03",
                                  facecolor=status_col, alpha=0.15, edgecolor=status_col, lw=1.5)
    ax1.add_patch(badge)
    ax1.text(0.08, 0.75, f"STATUS: {status_text}", fontsize=9.5, fontweight='bold', color=status_col)

    ax1.text(0.05, 0.62, "Score Breakdown (Base 3.0 Standard):", fontsize=11, fontweight='bold', color='#1D3557')

    rows = [
        ("Base SLA Score (Standard)", f"{qa['base_score']:+.1f}", "#1D3557"),
        (f"Agent Demeanor: {qa['agent_note']}", f"{qa['agent_score']:+.1f}", "#2A9D8F" if qa['agent_score'] >= 0 else "#E63946"),
        (f"Customer Shift: {qa['cust_note']}", f"{qa['cust_score']:+.1f}", "#2A9D8F" if qa['cust_score'] >= 0 else "#E63946")
    ]

    y_start = 0.52
    for label, val, col in rows:
        ax1.text(0.05, y_start, f"- {label}", fontsize=9, color='#333333')
        ax1.text(0.92, y_start, val, fontsize=10, fontweight='bold', color=col, ha='right')
        y_start -= 0.09

    ax1.plot([0.05, 0.92], [y_start + 0.02, y_start + 0.02], color='#CBD5E1', lw=1.5)
    ax1.text(0.05, y_start - 0.06, "FINAL SERVICE SCORE (Clamped [0, 5])", fontsize=11, fontweight='bold', color='#1D3557')
    ax1.text(0.92, y_start - 0.06, f"{final_score:.1f} ★", fontsize=13, fontweight='bold', color=status_col, ha='right')

    # RIGHT: Donut Chart
    dist = qa["dist"]
    filtered = {k: v for k, v in dist.items() if v > 0}
    labels = list(filtered.keys())
    sizes = list(filtered.values())
    color_map = {"Neutral": "#8D99AE", "Happy": "#2A9D8F", "Frustrated": "#F4A261", "Angry": "#E63946", "Sad": "#9A8C98"}
    colors = [color_map[l] for l in labels]

    wedges, texts, autotexts = ax2.pie(sizes, labels=labels, autopct='%1.0f%%', startangle=140,
                                       colors=colors, textprops=dict(fontsize=10, fontweight='bold', color='#1D3557'),
                                       wedgeprops=dict(width=0.42, edgecolor='white', linewidth=2))

    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(9)

    ax2.set_title("Customer Emotion Distribution (% Call Time)", fontsize=12, fontweight='bold', pad=14, color='#1D3557')

    plt.tight_layout()
    for p in save_paths:
        plt.savefig(p, bbox_inches='tight')
        print(f"Saved: {p}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate Real Call Center Audio with Sliding Window")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--labeling_dir", default=DEFAULT_LABELING_DIR)
    parser.add_argument("--audio_dir", default=None)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--call_id", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    cid = args.call_id
    audio_dir = args.audio_dir or os.path.join(args.labeling_dir, "audio")
    call_csv = os.path.join(args.labeling_dir, f"call_{cid}_labeling.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, fe = load_model(args.model_path, args.model_name, device)

    # 1. Load active speech spans
    cust_spans, agent_spans = get_active_spans_from_csv(call_csv)

    # 2. Load audio
    cust_audio_file = os.path.join(audio_dir, f"call_{cid}_left_customer.wav")
    agent_audio_file = os.path.join(audio_dir, f"call_{cid}_right_agent.wav")
    
    print(f"Loading Customer audio: {cust_audio_file}")
    cust_wav, sr = librosa.load(cust_audio_file, sr=16000)
    print(f"Loading Agent audio   : {agent_audio_file}")
    agent_wav, sr = librosa.load(agent_audio_file, sr=16000)
    
    total_duration = max(len(cust_wav), len(agent_wav)) / sr
    print(f"Call duration: {total_duration:.2f}s ({total_duration/60:.2f} min)")

    # 3. Sliding window scan (Window 4s, Hop 1s)
    print(f"\nScanning Customer channel with Sliding Window (4.0s / hop 1.0s, batch_size={args.batch_size})...")
    c_times, c_vals, c_emotions, c_probs = scan_channel_sliding_window(
        cust_wav, sr, model, fe, device, active_spans=cust_spans, batch_size=args.batch_size
    )
    print(f"Customer points generated: {len(c_times)} windows (Valence range: {c_vals.min():.2f} to {c_vals.max():.2f})")

    print(f"\nScanning Agent channel with Sliding Window (4.0s / hop 1.0s, batch_size={args.batch_size})...")
    a_times, a_vals, a_emotions, a_probs = scan_channel_sliding_window(
        agent_wav, sr, model, fe, device, active_spans=agent_spans, batch_size=args.batch_size
    )
    print(f"Agent points generated: {len(a_times)} windows (Valence range: {a_vals.min():.2f} to {a_vals.max():.2f})")

    # 4. QA Scoring
    qa = calculate_qa_score(c_times, c_vals, a_times, a_vals, a_emotions, total_duration)

    os.makedirs(args.output_dir, exist_ok=True)

    # 5. Plot Graphs
    g1_paths = [os.path.join(args.output_dir, f"real_graph1_timeline_call{cid}.png")]
    g2_paths = [os.path.join(args.output_dir, f"real_graph2_phase_call{cid}.png")]
    g3_paths = [os.path.join(args.output_dir, f"real_graph3_kpi_call{cid}.png")]

    plot_real_timeline(c_times, c_vals, a_times, a_vals, total_duration, cid, g1_paths)
    plot_real_phase(qa, cid, g2_paths)
    plot_real_kpi(qa, cid, g3_paths)

    print("\n" + "=" * 70)
    print(f"SLIDING WINDOW EVALUATION COMPLETED FOR CALL #{cid}")
    print(f"Total Customer Windows: {len(c_times)} | Total Agent Windows: {len(a_times)}")
    print(f"Final Score: {qa['final_score']:.1f} / 5.0 | Status: {qa['status_text']}")
    print(f"Phase 1: {qa['p1_mean']:+.2f} -> Phase 3: {qa['p3_mean']:+.2f} (Shift: {qa['shift']:+.2f})")
    print("=" * 70)


if __name__ == "__main__":
    main()
