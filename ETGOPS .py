"""
ETGOPS - Figure Generation Suite
=================================
Reproduces the sensitivity-analysis and component-ablation figures
reported for ETGOPS (Enhanced Topological Generative Oversampling).

This script is a VISUALIZATION layer only: it reads experiment
results from ./results/*.csv and renders the corresponding
publication figures. It does not implement the ETGOPS algorithm
itself (persistent homology / bridge-vertex identification /
LID-weighted Dirichlet sampling) — see the accompanying method
implementation for that.

Usage
-----
    python ETGOPS_figures.py

Inputs
------
    results/ablation_results.csv     (Component, G-Mean, F1-Score, AUC, Accuracy)
    results/sensitivity_results.csv  (Metric, Dataset, eps_0.1 ... eps_0.9)

Outputs
-------
    figures/sensitivity_analysis.png / .pdf
    figures/ablation_heatmap.png
    figures/ablation_degradation_bar_chart.png
    figures/ablation_comparison_table.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================================
# PATHS (relative — safe to share)
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUTPUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

ABLATION_CSV = os.path.join(RESULTS_DIR, "ablation_results.csv")
SENSITIVITY_CSV = os.path.join(RESULTS_DIR, "sensitivity_results.csv")

# Publication-quality font parameters
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

print("=" * 70)
print("ETGOPS - FIGURE GENERATION SUITE")
print(f"Reading results from : {RESULTS_DIR}")
print(f"Writing figures to   : {OUTPUT_DIR}")
print("=" * 70)


# ============================================================================
# PART 1: SENSITIVITY ANALYSIS (epsilon)
# ============================================================================

def load_sensitivity_data():
    df = pd.read_csv(SENSITIVITY_CSV)
    eps_cols = [c for c in df.columns if c.startswith("eps_")]
    epsilon_values = [float(c.replace("eps_", "")) for c in eps_cols]

    gmean_data = {}
    f1_data = {}
    for _, row in df.iterrows():
        values = [row[c] for c in eps_cols]
        if row["Metric"] == "G-Mean":
            gmean_data[row["Dataset"]] = values
        elif row["Metric"] == "F1-Score":
            f1_data[row["Dataset"]] = values

    return epsilon_values, gmean_data, f1_data


def create_sensitivity_plot(epsilon_values, gmean_data, f1_data):
    """Sensitivity of G-Mean / F1 to the Vietoris-Rips filtration radius epsilon."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

    # ----- LEFT: G-Mean vs epsilon -----
    ax1 = axes[0]
    for idx, (dataset, values) in enumerate(gmean_data.items()):
        ax1.plot(epsilon_values, values, 'o-', linewidth=2.5, markersize=7,
                  color=colors[idx % len(colors)], label=f'Dataset {dataset}',
                  markerfacecolor='white', markeredgewidth=2)

    ax1.axvspan(0.35, 0.65, alpha=0.15, color='green', label='Optimal ε Range')
    ax1.set_xlabel('Filtration Radius (ε)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('G-Mean Score', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Sensitivity Analysis: G-Mean vs ε', fontsize=13, fontweight='bold', pad=15)
    ax1.set_xlim(0.05, 0.95)
    ax1.set_ylim(0.55, 0.95)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='lower left', ncol=2, frameon=True, fancybox=True, shadow=True, fontsize=8)
    ax1.annotate('Optimal ε ≈ 0.4-0.6', xy=(0.5, 0.72), xytext=(0.5, 0.68),
                 fontsize=9, ha='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # ----- RIGHT: F1 vs epsilon -----
    ax2 = axes[1]
    for idx, (dataset, values) in enumerate(f1_data.items()):
        ax2.plot(epsilon_values, values, 's-', linewidth=2.5, markersize=7,
                  color=colors[(idx + 2) % len(colors)], label=f'Dataset {dataset}',
                  markerfacecolor='white', markeredgewidth=2)

    ax2.axvspan(0.35, 0.65, alpha=0.15, color='green')
    ax2.set_xlabel('Filtration Radius (ε)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax2.set_title('(b) Sensitivity Analysis: F1-Score vs ε', fontsize=13, fontweight='bold', pad=15)
    ax2.set_xlim(0.05, 0.95)
    ax2.set_ylim(0.55, 0.95)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(loc='lower left', ncol=2, frameon=True, fancybox=True, shadow=True, fontsize=8)

    plt.suptitle('ETGOPS: Sensitivity Analysis of Filtration Radius ε',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    for ext in ("png", "pdf"):
        save_path = os.path.join(OUTPUT_DIR, f"sensitivity_analysis.{ext}")
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {save_path}")

    plt.close(fig)


# ============================================================================
# PART 2: ABLATION STUDY
# ============================================================================

def load_ablation_data():
    df = pd.read_csv(ABLATION_CSV)
    metrics = ['G-Mean', 'F1-Score', 'AUC', 'Accuracy']
    full_performance = df.iloc[0][metrics].values.astype(float)

    degradation_rows = []
    for i in range(len(df)):
        current = df.iloc[i][metrics].values.astype(float)
        if i == 0:
            deg = np.zeros(len(metrics))
        else:
            deg = (full_performance - current) / full_performance * 100
        degradation_rows.append(np.round(deg, 1))

    degradation_df = pd.DataFrame(degradation_rows, columns=metrics)
    degradation_df.insert(0, 'Component', df['Component'])
    return df, degradation_df, metrics


def create_ablation_heatmap(df, degradation_df, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    components = df['Component'].tolist()

    perf_matrix = df[metrics].values.astype(float)
    deg_matrix = degradation_df[metrics].values.astype(float)

    # Absolute performance
    im1 = axes[0].imshow(perf_matrix, cmap='YlOrRd', aspect='auto', vmin=0.5, vmax=0.9)
    axes[0].set_xticks(np.arange(len(metrics)))
    axes[0].set_yticks(np.arange(len(components)))
    axes[0].set_xticklabels(metrics, fontsize=11, fontweight='bold')
    axes[0].set_yticklabels(components, fontsize=10)
    axes[0].set_title('(a) Absolute Performance', fontsize=13, fontweight='bold', pad=15)
    for i in range(len(components)):
        for j in range(len(metrics)):
            color = "white" if perf_matrix[i, j] > 0.7 else "black"
            axes[0].text(j, i, f'{perf_matrix[i, j]:.3f}', ha="center", va="center",
                         color=color, fontsize=9, fontweight='bold')
    plt.colorbar(im1, ax=axes[0]).set_label('Performance Score', fontsize=10)

    # Degradation relative to full ETGOPS
    im2 = axes[1].imshow(deg_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=50)
    axes[1].set_xticks(np.arange(len(metrics)))
    axes[1].set_yticks(np.arange(len(components)))
    axes[1].set_xticklabels(metrics, fontsize=11, fontweight='bold')
    axes[1].set_yticklabels(components, fontsize=10)
    axes[1].set_title('(b) Performance Degradation (%)', fontsize=13, fontweight='bold', pad=15)
    for i in range(len(components)):
        for j in range(len(metrics)):
            color = "white" if deg_matrix[i, j] > 25 else "black"
            axes[1].text(j, i, f'{deg_matrix[i, j]:.1f}%', ha="center", va="center",
                         color=color, fontsize=9, fontweight='bold')
    plt.colorbar(im2, ax=axes[1]).set_label('Degradation (%)', fontsize=10)

    plt.suptitle('Component Ablation Study: Performance Impact', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, "ablation_heatmap.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def create_degradation_bar_chart(degradation_df, metrics):
    components = degradation_df['Component'][1:].tolist()
    deg_values = degradation_df[metrics].values[1:, :].astype(float)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(components))
    width = 0.2
    colors = ['#d62728', '#e377c2', '#ff7f0e', '#2ca02c']

    for idx, metric in enumerate(metrics):
        offset = width * idx
        bars = ax.bar(x + offset, deg_values[:, idx], width, label=metric,
                      color=colors[idx], edgecolor='black', linewidth=1)
        for bar, val in zip(bars, deg_values[:, idx]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                   f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xlabel('Component Configuration (Removed Feature)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Performance Degradation (%)', fontsize=12, fontweight='bold')
    ax.set_title('Component Ablation: Performance Degradation from Full ETGOPS',
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(components, fontsize=10, rotation=15, ha='right')
    ax.axhline(y=20, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Critical threshold (20%)')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 55)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "ablation_degradation_bar_chart.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def create_comparison_table(df, degradation_df, metrics):
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.axis('tight')
    ax.axis('off')

    headers = ['Component']
    for m in metrics:
        headers += [m, f'{m}\nDegradation']

    table_data = []
    for i in range(len(df)):
        row = [df.iloc[i]['Component']]
        for m in metrics:
            row.append(f"{df.iloc[i][m]:.3f}")
            row.append(f"{degradation_df.iloc[i][m]:.1f}%")
        table_data.append(row)

    table = ax.table(cellText=table_data, colLabels=headers, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    deg_cols = [2, 4, 6, 8]
    for i in range(len(df)):
        for col_idx, m in zip(deg_cols, metrics):
            deg_val = degradation_df.iloc[i][m]
            if deg_val > 30:
                color = '#ffcccc'
            elif deg_val > 15:
                color = '#ffffcc'
            else:
                color = '#ccffcc'
            table[(i + 1, col_idx)].set_facecolor(color)

    for j in range(len(headers)):
        table[(0, j)].set_facecolor('#4472C4')
        table[(0, j)].set_text_props(color='white', fontweight='bold')

    ax.set_title('Component Ablation Study: Detailed Performance Comparison',
                fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, "ablation_comparison_table.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n[1] Sensitivity analysis...")
    epsilon_values, gmean_data, f1_data = load_sensitivity_data()
    create_sensitivity_plot(epsilon_values, gmean_data, f1_data)

    print("\n[2] Ablation study...")
    df, degradation_df, metrics = load_ablation_data()
    create_ablation_heatmap(df, degradation_df, metrics)
    create_degradation_bar_chart(degradation_df, metrics)
    create_comparison_table(df, degradation_df, metrics)

    print("\n" + "=" * 70)
    print(f"ALL FIGURES SAVED TO: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
