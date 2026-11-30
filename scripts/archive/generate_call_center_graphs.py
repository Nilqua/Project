#!/usr/bin/env python3
"""
Generate presentation-ready evaluation graphs for Call Center Speech Emotion Recognition:
1. Dual-Speaker Emotion Timeline (Customer vs Agent)
2. Phase-based De-escalation Shift (Initial, Mid, Final)
3. Service Score Card & Emotion Distribution Dashboard

Outputs high-resolution 300 DPI PNG images for slides.
"""

import os
import shutil
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.switch_backend('Agg')

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJECT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "call_center_graphs")
DOWNLOADS_OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Downloads", "call_center_graphs")

# Emotion mapping & numerical valence
EMOTION_LEVELS = {
    "Angry": -2.0,
    "Frustrated": -1.0,
    "Sad": -0.5,
    "Neutral": 0.0,
    "Happy": 1.0
}
LEVEL_TO_NAME = {-2.0: "Angry", -1.0: "Frustrated", -0.5: "Sad", 0.0: "Neutral", 1.0: "Happy"}


def get_scenario_data(scenario="good"):
    """
    Returns time series data for Customer and Agent representing either a good de-escalation
    or a bad service breakdown scenario.
    """
    duration = 180  # 3 minutes conversation (180 seconds)
    t = np.linspace(0, duration, 181)

    if scenario == "good":
        # Customer starts Angry (-2), gradually shifts to Frustrated (-1) at 45s,
        # softens to Neutral (0) by 110s, ends Happy (+1) by 160-180s.
        cust_base = -2.0 + 3.0 / (1.0 + np.exp(-(t - 95) / 25))
        cust_noise = np.random.normal(0, 0.08, len(t))
        customer_valence = np.clip(cust_base + cust_noise, -2.0, 1.0)

        # Agent remains perfectly composed: Neutral (0.0) with slight positive warmth (+0.2)
        agent_base = 0.05 + 0.15 / (1.0 + np.exp(-(t - 100) / 30))
        agent_noise = np.random.normal(0, 0.04, len(t))
        agent_valence = np.clip(agent_base + agent_noise, -0.2, 0.5)

        score_info = {
            "final_score": 5.0,
            "max_score": 5.0,
            "status": "PASSED - EXCELLENT DE-ESCALATION",
            "status_color": "#2A9D8F",
            "base_score": 3.0,
            "agent_shift": +1.0,
            "agent_note": "Calm & Professional throughout",
            "cust_shift": +1.0,
            "cust_note": "Angry -> Happy (De-escalation Bonus)",
            "flagged": False,
            "dist": {"Neutral": 58, "Happy": 22, "Frustrated": 12, "Angry": 8}
        }
    else:
        # Bad scenario: Customer starts Neutral (0), gets frustrated by 50s, escalates to Angry (-2) by end.
        cust_base = 0.0 - 2.0 / (1.0 + np.exp(-(t - 80) / 20))
        cust_noise = np.random.normal(0, 0.08, len(t))
        customer_valence = np.clip(cust_base + cust_noise, -2.0, 0.5)

        # Agent loses composure at 90s, becoming irritable / angry (-1.5)
        agent_base = 0.0 - 1.5 / (1.0 + np.exp(-(t - 100) / 15))
        agent_noise = np.random.normal(0, 0.06, len(t))
        agent_valence = np.clip(agent_base + agent_noise, -2.0, 0.2)

        score_info = {
            "final_score": 0.0,
            "max_score": 5.0,
            "status": "FLAGGED FOR SUPERVISOR REVIEW",
            "status_color": "#E63946",
            "base_score": 3.0,
            "agent_shift": -2.0,
            "agent_note": "Hostile tone detected (Critical failure)",
            "cust_shift": -2.0,
            "cust_note": "Neutral -> Angry (Escalation penalty)",
            "flagged": True,
            "dist": {"Angry": 45, "Frustrated": 30, "Neutral": 25, "Happy": 0}
        }

    return t, customer_valence, agent_valence, score_info


def plot_graph1_timeline(t, cust_val, agent_val, scenario, save_path):
    """Graph 1: Dual-Speaker Emotion Timeline."""
    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=300)
    fig.patch.set_facecolor('#FAF9F6')
    ax.set_facecolor('#FFFFFF')

    # Background emotion bands
    ax.axhspan(0.5, 1.3, facecolor='#E8F5E9', alpha=0.6, label='_nolegend_')  # Happy
    ax.axhspan(-0.25, 0.5, facecolor='#F5F5F5', alpha=0.6, label='_nolegend_') # Neutral
    ax.axhspan(-0.75, -0.25, facecolor='#FFF3E0', alpha=0.6, label='_nolegend_') # Sad
    ax.axhspan(-1.5, -0.75, facecolor='#FFEBEE', alpha=0.6, label='_nolegend_') # Frustrated
    ax.axhspan(-2.3, -1.5, facecolor='#FFCDD2', alpha=0.6, label='_nolegend_') # Angry

    # Plot lines
    ax.plot(t, cust_val, color='#E63946', linewidth=2.8, label='Customer Emotion', alpha=0.9)
    ax.plot(t, agent_val, color='#1D3557', linewidth=2.8, linestyle='-', label='Agent Emotion (Composure)', alpha=0.9)

    # Reference neutral zero line
    ax.axhline(0, color='#8D99AE', linestyle='--', linewidth=1.2, alpha=0.7)

    # Annotations
    if scenario == "good":
        ax.annotate('Initial Complaint\n(Angry / Frustrated)',
                    xy=(15, cust_val[15]), xytext=(20, -1.3),
                    arrowprops=dict(facecolor='#E63946', shrink=0.08, width=1.5, headwidth=6),
                    fontsize=10, fontweight='bold', color='#E63946',
                    bbox=dict(boxstyle="round,pad=0.3", fc="#FFF0F0", ec="#E63946", lw=1))

        ax.annotate('Agent Maintains Calm\n(Active Listening)',
                    xy=(60, agent_val[60]), xytext=(60, 0.6),
                    arrowprops=dict(facecolor='#1D3557', shrink=0.08, width=1.5, headwidth=6),
                    fontsize=10, fontweight='bold', color='#1D3557',
                    bbox=dict(boxstyle="round,pad=0.3", fc="#EEF2F7", ec="#1D3557", lw=1))

        ax.annotate('De-escalation Turning Point\n(Solution Offered)',
                    xy=(105, cust_val[105]), xytext=(95, -0.8),
                    arrowprops=dict(facecolor='#2A9D8F', shrink=0.08, width=1.5, headwidth=6),
                    fontsize=10, fontweight='bold', color='#2A9D8F',
                    bbox=dict(boxstyle="round,pad=0.3", fc="#E0F2F1", ec="#2A9D8F", lw=1))

        ax.annotate('Positive Resolution\n(Satisfied & Calm)',
                    xy=(170, cust_val[170]), xytext=(145, 0.7),
                    arrowprops=dict(facecolor='#2A9D8F', shrink=0.08, width=1.5, headwidth=6),
                    fontsize=10, fontweight='bold', color='#2A9D8F',
                    bbox=dict(boxstyle="round,pad=0.3", fc="#E8F5E9", ec="#2A9D8F", lw=1))
    else:
        ax.annotate('Service Breakdown Point\n(Agent loses composure)',
                    xy=(95, agent_val[95]), xytext=(85, -0.6),
                    arrowprops=dict(facecolor='#E63946', shrink=0.08, width=1.5, headwidth=6),
                    fontsize=10, fontweight='bold', color='#E63946',
                    bbox=dict(boxstyle="round,pad=0.3", fc="#FFF0F0", ec="#E63946", lw=1))

    # Ticks and Labels
    ax.set_yticks([-2.0, -1.0, -0.5, 0.0, 1.0])
    ax.set_yticklabels(['Angry (-2)', 'Frustrated (-1)', 'Sad (-0.5)', 'Neutral (0)', 'Happy (+1)'],
                       fontsize=10, fontweight='medium')
    ax.set_ylim(-2.3, 1.3)
    ax.set_xlim(0, 180)
    ax.set_xlabel('Call Duration (Seconds)', fontsize=12, fontweight='bold', labelpad=8)
    ax.set_ylabel('Emotion Valence', fontsize=12, fontweight='bold', labelpad=8)
    ax.set_title(f'Dual-Speaker Emotion Trajectory Timeline ({scenario.capitalize()} Scenario)',
                 fontsize=14, fontweight='bold', pad=12, color='#1D3557')

    ax.grid(True, linestyle=':', alpha=0.6, color='#CBD5E1')
    ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved Graph 1 to {save_path}")


def plot_graph2_phases(t, cust_val, scenario, save_path):
    """Graph 2: Phase-based De-escalation (Initial 20%, Mid 60%, Final 20%)."""
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    fig.patch.set_facecolor('#FAF9F6')
    ax.set_facecolor('#FFFFFF')

    # Split into 3 phases: 0-20% (0-36s), 20-80% (36-144s), 80-100% (144-180s)
    p1 = cust_val[t <= 36]
    p2 = cust_val[(t > 36) & (t <= 144)]
    p3 = cust_val[t > 144]

    means = [np.mean(p1), np.mean(p2), np.mean(p3)]
    phases = ['Initial Phase\n(Opening 20%)\n[0 - 36s]',
              'Mid Phase\n(Discussion 60%)\n[36 - 144s]',
              'Final Phase\n(Closing 20%)\n[144 - 180s]']

    colors = []
    for m in means:
        if m < -0.8:
            colors.append('#E63946')  # Red / Negative
        elif m < 0.3:
            colors.append('#F4A261')  # Orange / Neutral-Mild
        else:
            colors.append('#2A9D8F')  # Teal-Green / Positive

    bars = ax.bar(phases, means, color=colors, width=0.55, edgecolor='#1D3557', linewidth=1.2, alpha=0.85)

    # Reference line at 0
    ax.axhline(0, color='#8D99AE', linestyle='--', linewidth=1.2)

    # Annotate bar values
    for bar, val in zip(bars, means):
        y_pos = val + 0.12 if val >= 0 else val - 0.22
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:+.2f}",
                ha='center', va='bottom' if val < 0 else 'top',
                fontsize=12, fontweight='bold', color='#1D3557')

    # De-escalation Arrow
    shift = means[2] - means[0]
    arrow_color = '#2A9D8F' if shift >= 0 else '#E63946'
    shift_label = f"+{shift:.2f} Valence Shift\n(De-escalation Success)" if shift >= 0 else f"{shift:.2f} Negative Shift\n(Service Breakdown)"

    ax.annotate('', xy=(2, means[2] + 0.25), xytext=(0, means[0] + 0.25),
                arrowprops=dict(arrowstyle="->", color=arrow_color, lw=3, mutation_scale=20))
    ax.text(1.0, max(means) + 0.45, shift_label,
            ha='center', va='bottom', fontsize=11, fontweight='bold', color=arrow_color,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFFFFF", ec=arrow_color, lw=1.5))

    ax.set_ylim(-2.2, 1.8)
    ax.set_yticks([-2.0, -1.0, 0.0, 1.0])
    ax.set_yticklabels(['Angry (-2.0)', 'Frustrated (-1.0)', 'Neutral (0.0)', 'Happy (+1.0)'], fontsize=10)
    ax.set_ylabel('Average Customer Emotion Valence', fontsize=11, fontweight='bold', labelpad=8)
    ax.set_title('Phase-Based Emotion Shift Analysis (De-escalation QA)', fontsize=13, fontweight='bold', pad=12, color='#1D3557')
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved Graph 2 to {save_path}")


def plot_graph3_kpi(score_info, scenario, save_path):
    """Graph 3: Service Score Card & Emotion Distribution Dashboard."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300, gridspec_kw={'width_ratios': [1.2, 1]})
    fig.patch.set_facecolor('#FAF9F6')
    ax1.set_facecolor('#FFFFFF')
    ax2.set_facecolor('#FFFFFF')

    # --- LEFT PANEL: SCORE CARD & WATERFALL BREAKDOWN ---
    ax1.axis('off')

    # Big Score Box
    final_score = score_info["final_score"]
    status_text = score_info["status"]
    status_col = score_info["status_color"]

    # Header & Status Badge
    ax1.text(0.05, 0.95, "SERVICE QUALITY EVALUATION", fontsize=11, fontweight='bold', color='#6C757D')
    ax1.text(0.05, 0.86, f"{final_score:.1f} / 5.0", fontsize=34, fontweight='bold', color=status_col)

    badge = patches.FancyBboxPatch((0.05, 0.72), 0.88, 0.09, boxstyle="round,pad=0.03",
                                  facecolor=status_col, alpha=0.15, edgecolor=status_col, lw=1.5)
    ax1.add_patch(badge)
    ax1.text(0.08, 0.75, f"STATUS: {status_text}", fontsize=10, fontweight='bold', color=status_col)

    # Breakdown Table
    ax1.text(0.05, 0.62, "Score Calculation Breakdown (Base 3.0 Standard):", fontsize=11, fontweight='bold', color='#1D3557')

    rows = [
        ("Base SLA Score (Neutral Standard)", f"{score_info['base_score']:+.1f}", "#1D3557"),
        (f"Agent Professionalism ({score_info['agent_note']})", f"{score_info['agent_shift']:+.1f}", "#2A9D8F" if score_info['agent_shift'] >= 0 else "#E63946"),
        (f"Customer Emotion Trajectory ({score_info['cust_note']})", f"{score_info['cust_shift']:+.1f}", "#2A9D8F" if score_info['cust_shift'] >= 0 else "#E63946")
    ]

    y_start = 0.52
    for label, val, col in rows:
        ax1.text(0.05, y_start, f"- {label}", fontsize=9.5, color='#333333')
        ax1.text(0.92, y_start, val, fontsize=10, fontweight='bold', color=col, ha='right')
        y_start -= 0.09

    # Divider line
    ax1.plot([0.05, 0.92], [y_start + 0.02, y_start + 0.02], color='#CBD5E1', lw=1.5)
    ax1.text(0.05, y_start - 0.06, "FINAL SERVICE SCORE (Clamped [0, 5])", fontsize=11, fontweight='bold', color='#1D3557')
    ax1.text(0.92, y_start - 0.06, f"{final_score:.1f} ★", fontsize=13, fontweight='bold', color=status_col, ha='right')

    # --- RIGHT PANEL: EMOTION DISTRIBUTION DONUT ---
    dist = score_info["dist"]
    labels = list(dist.keys())
    sizes = list(dist.values())
    color_map = {"Neutral": "#8D99AE", "Happy": "#2A9D8F", "Frustrated": "#F4A261", "Angry": "#E63946"}
    colors = [color_map[l] for l in labels]

    wedges, texts, autotexts = ax2.pie(sizes, labels=labels, autopct='%1.0f%%', startangle=140,
                                       colors=colors, textprops=dict(fontsize=10, fontweight='bold', color='#1D3557'),
                                       wedgeprops=dict(width=0.42, edgecolor='white', linewidth=2))

    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(9)

    ax2.set_title("Customer Emotion Distribution (% Call Time)", fontsize=12, fontweight='bold', pad=14, color='#1D3557')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved Graph 3 to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate Call Center QA Evaluation Graphs")
    parser.add_argument("--scenario", choices=["good", "bad"], default="good",
                        help="Scenario to render: 'good' (de-escalation success) or 'bad' (escalation failure)")
    args = parser.parse_args()

    os.makedirs(PROJECT_OUTPUT_DIR, exist_ok=True)
    os.makedirs(DOWNLOADS_OUTPUT_DIR, exist_ok=True)

    t, cust_val, agent_val, score_info = get_scenario_data(args.scenario)

    p1 = os.path.join(PROJECT_OUTPUT_DIR, "graph1_emotion_timeline.png")
    p2 = os.path.join(PROJECT_OUTPUT_DIR, "graph2_phase_deescalation.png")
    p3 = os.path.join(PROJECT_OUTPUT_DIR, "graph3_service_kpi_dashboard.png")

    plot_graph1_timeline(t, cust_val, agent_val, args.scenario, p1)
    plot_graph2_phases(t, cust_val, args.scenario, p2)
    plot_graph3_kpi(score_info, args.scenario, p3)

    # Copy to Downloads as requested
    for fname in ["graph1_emotion_timeline.png", "graph2_phase_deescalation.png", "graph3_service_kpi_dashboard.png"]:
        src = os.path.join(PROJECT_OUTPUT_DIR, fname)
        dst = os.path.join(DOWNLOADS_OUTPUT_DIR, fname)
        shutil.copy2(src, dst)
        print(f"Copied {fname} to {DOWNLOADS_OUTPUT_DIR}")

    print("\nAll 3 presentation-ready graphs generated successfully!")


if __name__ == "__main__":
    main()
