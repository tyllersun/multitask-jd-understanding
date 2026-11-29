"""Generate opening performance bar charts and mobile-safe rendered equation PNGs for READMEs."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / 'docs' / 'figures'
EQ_DIR = ROOT / 'docs' / 'equations'

PALETTE = {
    'navy': '#0F172A',
    'slate': '#334155',
    'muted': '#64748B',
    'grid': '#E2E8F0',
    'border': '#CBD5E1',
    'blue': '#2563EB',
    'teal': '#0D9488',
    'amber': '#D97706',
    'purple': '#7C3AED',
    'rose': '#DC2626',
    'indigo': '#4F46E5',
    'sky': '#0284C7',
    'emerald': '#059669',
}


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial Unicode MS', 'Heiti TC', 'Hiragino Sans', 'DejaVu Sans'],
        'mathtext.fontset': 'stix',
        'axes.unicode_minus': False,
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
        'axes.grid': True,
        'grid.color': '#E2E8F0',
        'grid.linestyle': '--',
        'grid.linewidth': 0.7,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': '#FFFFFF',
        'axes.facecolor': '#F8FAFC',
        'savefig.facecolor': '#FFFFFF',
        'savefig.dpi': 220,
    })


def generate_fig0a() -> Path:
    """Create 2x2 hero performance comparison bar chart."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), gridspec_kw={'hspace': 0.38, 'wspace': 0.30})
    fig.suptitle(
        'XData Unified Multi-Task Model: Key Performance Benchmarks by Concrete Upgrade',
        fontsize=15.5,
        fontweight='bold',
        color=PALETTE['navy'],
        y=0.975,
    )

    # Panel A: Verbatim Skill Extraction Progression (Golden 300 Strict F1 %)
    ax = axes[0, 0]
    labels_a = [
        'Lexicon Rules (Body Only)',
        'Lexicon Rules (Overall)',
        '+ Multi-Window & PCGrad (INT8)',
        '+ Dynamic Chunking & 1D ChunkRoPE',
        '+ Error-Driven 2K Human Audit',
        '+ 20K Detoxified Human Dataset',
        '+ Read-Only Multi-Query Attention',
        '+ 75K Neural AL (768d Mixed INT8)',
        '+ 95K Multi-Source Gap Closure (768d)',
        '+ 145K Wave 5 V5 93-Class (768d)',
    ]
    vals_a = [19.5, 31.5, 36.8, 42.8, 54.1, 58.0, 60.9, 63.9, 64.5, 64.6]
    colors_a = [
        '#94A3B8', '#94A3B8', '#60A5FA', '#3B82F6',
        '#2563EB', '#0EA5E9', '#0D9488', '#059669', '#047857', '#065F46',
    ]
    y_pos = np.arange(len(labels_a))
    bars = ax.barh(y_pos, vals_a, height=0.64, color=colors_a, edgecolor='none', zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=9.2, color=PALETTE['navy'])
    ax.set_xlim(0, 88)
    ax.set_xlabel('Golden 300 Strict Skill F1 (%)', fontsize=10, color=PALETTE['slate'], fontweight='bold')
    ax.set_title('A. Verbatim Skill Extraction Gain (0% Hallucination)', fontsize=11.5, fontweight='bold', color=PALETTE['navy'], loc='left', pad=10)
    ax.grid(axis='x', zorder=0)
    ax.grid(axis='y', visible=False)
    for i, (bar, v) in enumerate(zip(bars, vals_a)):
        txt = f'{v:.1f}%  (69.3% Relaxed)' if i == len(vals_a) - 1 else f'{v:.1f}%'
        weight = 'bold' if i >= len(vals_a) - 2 else 'normal'
        ax.text(v + 0.9, bar.get_y() + bar.get_height() / 2, txt, va='center', ha='left', fontsize=8.8, fontweight=weight, color=PALETTE['navy'])

    # Panel B: Zero-Gemini Selective Routing (Tier1_Test 1,633, alpha=0.08)
    ax = axes[0, 1]
    labels_b = [
        'All Samples\n(No Routing)',
        'Conformal\nSingleton',
        'Same-L1\nHedge',
        'Top-20% Margin\nHuman Audit',
    ]
    acc_b = [87.5, 95.0, 98.6, 95.6]
    notes_b = ['100% cov', '76.6% cov', '143 rows\n(L1 acc)', '100% cov\n(eff. L2)']
    x_b = np.arange(len(labels_b))
    colors_b = ['#64748B', PALETTE['blue'], PALETTE['teal'], PALETTE['purple']]
    bars_b = ax.bar(x_b, acc_b, width=0.54, color=colors_b, zorder=3)
    ax.set_xticks(x_b)
    ax.set_xticklabels(labels_b, fontsize=9.5, color=PALETTE['navy'])
    ax.set_ylim(75, 106)
    ax.set_ylabel('Accuracy (%)', fontsize=10, color=PALETTE['slate'], fontweight='bold')
    ax.set_title('B. Zero-Gemini Conformal Routing (Tier1_Test 1,633)', fontsize=11.5, fontweight='bold', color=PALETTE['navy'], loc='left', pad=10)
    ax.grid(axis='y', zorder=0)
    ax.grid(axis='x', visible=False)
    for bar, v, note in zip(bars_b, acc_b, notes_b):
        cx = bar.get_x() + bar.get_width() / 2
        ax.text(cx, v + 0.8, f'{v:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold', color=PALETTE['navy'])
        ax.text(cx, 78.2, note, ha='center', va='bottom', fontsize=8.5, color='#FFFFFF', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#1E293B', edgecolor='none', alpha=0.72))

    # Panel C: Open-Set (OOT) Recall @ 95% In-Taxonomy Retention
    ax = axes[1, 0]
    suites = ['Golden 300\n(Blind Eval)', 'Tier1_Test\n(1,633 JDs)', 'Unseen Silver Test\n(2,135 JDs)']
    native_oot = [22.2, 66.7, 37.8]
    energy_oot = [55.6, 71.4, 62.2]
    hybrid_oot = [66.7, 85.7, 67.1]
    x_c = np.arange(len(suites))
    w_c = 0.25
    b1 = ax.bar(x_c - w_c, native_oot, width=w_c, label='Native Softmax p_oot', color='#94A3B8', zorder=3)
    b2 = ax.bar(x_c, energy_oot, width=w_c, label='Free Energy Score', color=PALETTE['amber'], zorder=3)
    b3 = ax.bar(x_c + w_c, hybrid_oot, width=w_c, label='OOF Hybrid OSR / LW-Maha', color=PALETTE['teal'], zorder=3)
    ax.set_xticks(x_c)
    ax.set_xticklabels(suites, fontsize=9.8, color=PALETTE['navy'])
    ax.set_ylim(0, 102)
    ax.set_ylabel('OOT Recall @ 95% Retention (%)', fontsize=10, color=PALETTE['slate'], fontweight='bold')
    ax.set_title('C. Open-Set (OOT) Recall @ 95% In-Taxonomy Retention', fontsize=11.5, fontweight='bold', color=PALETTE['navy'], loc='left', pad=10)
    ax.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', edgecolor=PALETTE['border'], fontsize=8.8)
    ax.grid(axis='y', zorder=0)
    ax.grid(axis='x', visible=False)
    for idx, bar in enumerate(b1):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f'{native_oot[idx]:.1f}%', ha='center', va='bottom', fontsize=8.5, color=PALETTE['slate'])
    for idx, bar in enumerate(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f'{energy_oot[idx]:.1f}%', ha='center', va='bottom', fontsize=8.5, color='#92400E')
    for idx, bar in enumerate(b3):
        lbl = f'{hybrid_oot[idx]:.1f}%\n(3.0x)' if idx == 0 else f'{hybrid_oot[idx]:.1f}%'
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, lbl, ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#0F766E')

    # Panel D: Outlier-Aware Mixed INT8 Quantization (Max Drift vs CJK Recall)
    ax = axes[1, 1]
    regimes_d = [
        'Naive\nPer-Tensor\nINT8',
        'Per-Tensor +\nFP32 Heads\nOnly',
        'Per-Channel\nINT8\n(All Layers)',
        'Per-Channel +\nFP32 FFN out\n& Heads',
    ]
    drifts_d = [3.973, 3.992, 2.487, 0.873]
    cjk_r_d = [19.4, 19.4, 27.1, 27.3]
    x_d = np.arange(len(regimes_d))
    w_d = 0.34

    ax_r = ax.twinx()
    ax_r.spines['top'].set_visible(False)
    ax_r.spines['left'].set_visible(False)
    ax_r.spines['right'].set_color(PALETTE['border'])

    bd1 = ax.bar(x_d - w_d / 2, drifts_d, width=w_d, color=PALETTE['rose'], alpha=0.88, label='Max L2 Logit Drift (Lower is Better)', zorder=3)
    bd2 = ax_r.bar(x_d + w_d / 2, cjk_r_d, width=w_d, color=PALETTE['blue'], alpha=0.90, label='CJK Skill Recall % (FP32 Ref = 28.7%)', zorder=3)
    ax_r.axhline(28.7, color=PALETTE['blue'], linestyle=':', linewidth=1.2, alpha=0.75, zorder=2)

    ax.set_xticks(x_d)
    ax.set_xticklabels(regimes_d, fontsize=9.0, color=PALETTE['navy'])
    ax.set_ylim(0, 4.9)
    ax_r.set_ylim(0, 35.5)
    ax.set_ylabel('Max L2 Logit Drift', fontsize=10, color=PALETTE['rose'], fontweight='bold')
    ax_r.set_ylabel('CJK Skill Recall (%)', fontsize=10, color=PALETTE['blue'], fontweight='bold')
    ax.set_title('D. Mixed INT8 Outlier Fix (-78.0% Logit Drift)', fontsize=11.5, fontweight='bold', color=PALETTE['navy'], loc='left', pad=10)
    ax.grid(axis='y', zorder=0)
    ax.grid(axis='x', visible=False)
    ax_r.grid(False)

    for i, bar in enumerate(bd1):
        txt = f'{drifts_d[i]:.3f}\n(-78%)' if i == 3 else f'{drifts_d[i]:.3f}'
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, txt, ha='center', va='bottom', fontsize=8.3, fontweight='bold' if i == 3 else 'normal', color='#991B1B')
    for i, bar in enumerate(bd2):
        ax_r.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f'{cjk_r_d[i]:.1f}%', ha='center', va='bottom', fontsize=8.5, fontweight='bold' if i >= 2 else 'normal', color='#1E40AF')

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper right', frameon=True, facecolor='#FFFFFF', edgecolor=PALETTE['border'], fontsize=8.2)

    fig.subplots_adjust(top=0.90, bottom=0.07, left=0.18, right=0.95)
    out = FIG_DIR / 'fig0a_hero_performance_overview.png'
    fig.savefig(out, dpi=220, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    return out


def generate_fig0b() -> Path:
    """Create 1x2 cross-paradigm efficiency & Tier-1 attribute scaling bar chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={'wspace': 0.24})
    fig.suptitle(
        'Cross-Paradigm Parameter Efficiency & Multi-Task Attribute Scaling by Change',
        fontsize=15.0,
        fontweight='bold',
        color=PALETTE['navy'],
        y=0.98,
    )

    # Panel A: Cross-Paradigm Efficiency (Unseen Test)
    models = [
        'TF-IDF / Lexicon\nRules (0M)',
        'E5 1-Win Linear\n/ BIO (118M)',
        'Dual XLM-R-base\nModels (556M)',
        'Multi-Window\n+ PCGrad (120M)',
        'SP-DyChunk + RoPE\n+ ZoneGate (121M)',
    ]
    role_mf1 = [85.3, 70.2, 87.4, 88.8, 89.7]
    skill_f1 = [32.4, 7.3, 40.6, 48.4, 47.8]
    x1 = np.arange(len(models))
    w1 = 0.35
    b_r = ax1.bar(x1 - w1 / 2, role_mf1, width=w1, color=PALETTE['blue'], label='Role L2 Macro-F1 (%)', zorder=3)
    b_s = ax1.bar(x1 + w1 / 2, skill_f1, width=w1, color=PALETTE['teal'], label='Skill Term F1 (%)', zorder=3)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(models, fontsize=8.8, color=PALETTE['navy'])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel('Score (%)', fontsize=10, color=PALETTE['slate'], fontweight='bold')
    ax1.set_title('A. Cross-Paradigm Efficiency (121M vs 556M Dual XLM-R)', fontsize=11.5, fontweight='bold', color=PALETTE['navy'], loc='left', pad=10)
    ax1.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', edgecolor=PALETTE['border'], fontsize=8.8)
    ax1.grid(axis='y', zorder=0)
    ax1.grid(axis='x', visible=False)
    for i, bar in enumerate(b_r):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f'{role_mf1[i]:.1f}%', ha='center', va='bottom', fontsize=8.6, fontweight='bold' if i == 4 else 'normal', color=PALETTE['navy'])
    for i, bar in enumerate(b_s):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f'{skill_f1[i]:.1f}%', ha='center', va='bottom', fontsize=8.6, fontweight='bold' if i >= 3 else 'normal', color='#0F766E')
    ax1.annotate(
        '-39.6% T4 latency\nvs 4-win (7.94 ms/doc)',
        xy=(4 - w1 / 2, 93.8),
        xytext=(3.05, 101.0),
        fontsize=8.3,
        fontweight='bold',
        color='#1D4ED8',
        ha='center',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#EFF6FF', edgecolor='#93C5FD'),
        arrowprops=dict(arrowstyle='->', color='#2563EB', lw=1.2),
    )

    # Panel B: 9-Head Tier-1 Attribute Scaling by Architectural Change (Tier1_Test 1,633)
    milestones = [
        'Flat Linear\nHeads',
        '+ Zone Pool\n& CORAL',
        '+ Read-Only\nMulti-Query',
        '+ Dual-Field\nMeta',
        '+ 768d\nBackbone',
        '+ 95K Wave 3\nGap Closure',
    ]
    series = {
        'Industry MF1': ([20.6, 45.3, 53.6, 62.8, 67.2, 65.1], PALETTE['blue']),
        'Seniority MF1': ([16.3, 59.4, 69.8, 69.6, 73.0, 72.9], PALETTE['teal']),
        'Manager MF1': ([33.0, 63.5, 68.4, 69.7, 71.6, 69.6], PALETTE['amber']),
        'AI Cal MF1': ([30.1, 67.1, 69.1, 65.7, 75.1, 80.2], PALETTE['purple']),
        'Hybrid Set F1': ([62.6, 78.4, 82.1, 83.4, 81.8, 86.2], PALETTE['indigo']),
    }
    x2 = np.arange(len(milestones))
    w2 = 0.155
    offsets = np.linspace(-2 * w2, 2 * w2, len(series))
    for off, (name, (vals, col)) in zip(offsets, series.items()):
        bars = ax2.bar(x2 + off, vals, width=w2, label=name, color=col, zorder=3)
        # Annotate first, best, and last bar values to avoid clutter
        best_idx = int(np.argmax(vals))
        for idx in {0, best_idx, len(vals) - 1}:
            bar = bars[idx]
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f'{vals[idx]:.0f}',
                ha='center',
                va='bottom',
                fontsize=7.3,
                fontweight='bold' if idx in (best_idx, len(vals) - 1) else 'normal',
                color=PALETTE['navy'],
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(milestones, fontsize=8.6, color=PALETTE['navy'])
    ax2.set_ylim(0, 102)
    ax2.set_ylabel('Score (%)', fontsize=10, color=PALETTE['slate'], fontweight='bold')
    ax2.set_title('B. 9-Head Tier-1 Attribute Scaling (Tier1_Test 1,633)', fontsize=11.5, fontweight='bold', color=PALETTE['navy'], loc='left', pad=10)
    ax2.legend(loc='upper left', ncol=3, frameon=True, facecolor='#FFFFFF', edgecolor=PALETTE['border'], fontsize=8.0)
    ax2.grid(axis='y', zorder=0)
    ax2.grid(axis='x', visible=False)

    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98)
    out = FIG_DIR / 'fig0b_milestone_multitask_bars.png'
    fig.savefig(out, dpi=220, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    return out


def _render_equation_card(filename: str, lines: list[str], *, title: str = '', width_in: float = 10.5, height_in: float = 1.6, fontsize: int = 18) -> Path:
    """Render clean white-card equation PNG compatible with GitHub Mobile and Dark/Light Mode."""
    EQ_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(width_in, height_in), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    card = FancyBboxPatch(
        (0.015, 0.06), 0.97, 0.88,
        boxstyle='round,pad=0.01,rounding_size=0.04',
        facecolor='#F8FAFC',
        edgecolor='#CBD5E1',
        linewidth=1.5,
    )
    ax.add_patch(card)

    if title:
        ax.text(0.035, 0.82, title, ha='left', va='center', fontsize=10.5, fontweight='bold', color='#475569')
        y_start = 0.45 if len(lines) == 1 else 0.54
    else:
        y_start = 0.50 if len(lines) == 1 else 0.65

    step = 0.34 if len(lines) == 2 else 0.25
    for idx, expr in enumerate(lines):
        y = y_start - idx * step
        ax.text(0.50, y, expr, ha='center', va='center', fontsize=fontsize, color='#0F172A')

    out = EQ_DIR / filename
    fig.savefig(out, dpi=220, facecolor='#FFFFFF', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)

    # Ensure crisp white opaque background with small uniform padding
    with Image.open(out) as im:
        rgb = im.convert('RGB')
        rgb.save(out, format='PNG', optimize=True)
    return out


def generate_equations() -> list[Path]:
    specs = [
        (
            'eq01_chunkrope_fusion.png',
            [r'$H = H_{\mathrm{local}} + \tanh(\mathbf{g}_{\mathrm{ctx}}) \odot \mathrm{LayerNorm}(\mathbf{X}^{(2)})[:,\,:,\,\mathrm{None},\,:]$'],
            'Cross-Chunk Gated Fusion (Step-0 Identity Warm-Start)',
            10.8, 1.45, 17,
        ),
        (
            'eq02_spherical_emeans_ema.png',
            [
                r'$\alpha_t = \alpha_{\min} + \frac{1}{2}(\alpha_{\max} - \alpha_{\min})\left(1 + \cos\left(\frac{\pi t}{T}\right)\right)$',
                r'$\mathbf{c}_j \leftarrow \mathrm{normalize}\left(\mathbf{c}_j + \alpha_t (\bar{\mathbf{z}}_j - \mathbf{c}_j)\right)$',
            ],
            'Cosine-Annealed Spherical OOT EMA Update',
            10.2, 2.05, 17,
        ),
        (
            'eq03_orthogonal_split.png',
            [r'$\mathbf{c}_{\pm} = \mathrm{normalize}\left(\mathbf{c}_{\mathrm{donor}} \pm 0.04\,\mathbf{n}_{\perp}\right)$'],
            'Dead OOT Prototype Orthogonal Splitting (dead_frac = 0.18)',
            9.2, 1.45, 17,
        ),
        (
            'eq04_pu_globalpointer_loss.png',
            [r'$\mathcal{L}_{\mathrm{PU}} = \log\left(1 + \sum_{(s,d)\in\mathcal{P}} e^{m_+ - s_{s,d}}\right) + \log\left(1 + \sum_{(s,d)\in\mathcal{N}\setminus\mathcal{U}} e^{s_{s,d} + \delta_{\mathrm{neg}}\,\mathbb{I}[(s,d)\in\mathcal{H}_{\mathrm{neg}}]}\right)$'],
            'Asymmetric Positive-Unlabeled (PU) Banded GlobalPointer Loss',
            12.2, 1.70, 16,
        ),
        (
            'eq05_tier1_composite_loss.png',
            [r'$\mathcal{L}_{\mathrm{T1}} = 0.90\,\mathcal{L}_{\mathrm{ind}} + 0.85\,\mathcal{L}_{\mathrm{sen}} + 0.70\,\mathcal{L}_{\mathrm{mgr}} + 1.05\,\mathcal{L}_{\mathrm{ai}} + 0.65\,\mathcal{L}_{\mathrm{hyb}} + 0.75\,\mathcal{L}_{\mathrm{sec}}$'],
            'Tier-1 Multi-Task Composite Loss',
            11.4, 1.45, 17,
        ),
        (
            'eq06_pcgrad_projection.png',
            [
                r'$\mathbf{g}_{\mathrm{comb}} = \left(\mathbf{g}_s - \frac{\mathbf{g}_s^\top \mathbf{g}_r}{\|\mathbf{g}_r\|_2^2}\,\mathbf{g}_r\right) + \left(\mathbf{g}_r - \frac{\mathbf{g}_s^\top \mathbf{g}_r}{\|\mathbf{g}_s\|_2^2}\,\mathbf{g}_s\right) \quad (\mathrm{if}\;\mathbf{g}_s^\top \mathbf{g}_r < 0)$',
                r'$\mathbf{g}_{\mathrm{comb}} = \mathbf{g}_s + \mathbf{g}_r \quad (\mathrm{otherwise})$',
            ],
            'Symmetric Encoder-Only PCGrad Projection',
            11.8, 2.05, 16,
        ),
        (
            'eq07_joint_calibrated_prob.png',
            [r'$p_{\mathrm{joint}}(c \mid x) = \mathrm{softmax}\left(\log p_{\mathrm{L2}}(x) + \alpha_{\mathrm{cal}} \log p_{\mathrm{L1}}(\pi(c) \mid x)\right)_c$'],
            'Hierarchical L1/L2 Calibrated Joint Probability',
            10.8, 1.45, 17,
        ),
        (
            'eq08_conformal_quantile_set.png',
            [
                r'$\hat{q}_{1-\alpha} = \mathrm{Quantile}\left(\{s_i\}_{i=1}^{n_{\mathrm{cal}}},\; \min\left(1,\; \frac{\lceil (n_{\mathrm{cal}}+1)(1-\alpha) \rceil}{n_{\mathrm{cal}}}\right)\right)$',
                r'$\mathcal{C}_\alpha(x) = \{c \in \mathcal{Y}_{\mathrm{L2}} : 1 - p_{\mathrm{joint}}(c \mid x) \leq \hat{q}_{1-\alpha}\}, \quad \mathbb{P}(Y_{\mathrm{new}} \in \mathcal{C}_\alpha(X_{\mathrm{new}})) \geq 1 - \alpha$',
            ],
            'Finite-Sample Split Conformal Quantile & Prediction Set (LAC)',
            11.8, 2.15, 16,
        ),
        (
            'eq09_mahalanobis_distance.png',
            [r'$d_{\mathrm{Maha}}(\mathbf{z}) = \min_{c} \sqrt{(\mathbf{z} - \mu_c)^\top \hat{\Sigma}_{\mathrm{LW}}^{-1} (\mathbf{z} - \mu_c)}$'],
            'Out-of-Fold Ledoit-Wolf Shrinkage Mahalanobis Distance',
            9.6, 1.55, 17,
        ),
        (
            'eq10_free_energy.png',
            [r'$E(x) = -\log \sum_{c=1}^{|\mathcal{Y}_{\mathrm{L2}}|} \exp(s_{\mathrm{L2},\,c})$'],
            'Unscaled Free Energy Score',
            8.2, 1.55, 18,
        ),
        (
            'eq11_spherical_oot_margin.png',
            [r'$m_{\mathrm{sph}}(\mathbf{z}) = \max_{m \in \mathcal{M}_{\mathrm{valid}}} \mathbf{z}^\top \mathbf{w}_{\mathrm{oot},\,m} - \max_{c} \mathbf{z}^\top \mathbf{w}_{\mathrm{l2},\,c}$'],
            'Spherical OOT Cosine Margin (Non-Collapsed Prototypes)',
            10.2, 1.55, 17,
        ),
    ]
    paths = []
    for fname, lines, title, w, h, fs in specs:
        paths.append(_render_equation_card(fname, lines, title=title, width_in=w, height_in=h, fontsize=fs))
    return paths


def generate_acl_flowchart() -> Path:
    """Create a mobile-safe PNG closed-loop flowchart for Zero-Gemini ACL."""
    fig = plt.figure(figsize=(16.0, 6.8), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    ax.text(
        50, 95.2,
        'Zero-Gemini Active Continuous Learning (ACL) Closed-Loop Pipeline',
        ha='center', va='center', fontsize=15.0, fontweight='bold', color=PALETTE['navy'],
    )

    def draw_box(cx: float, cy: float, w: float, h: float, title: str, lines: list[str], *, fill: str, edge: str, title_col: str = '#0F172A'):
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle='round,pad=0.3,rounding_size=1.4',
            facecolor=fill, edgecolor=edge, linewidth=1.7, zorder=3,
        )
        ax.add_patch(box)
        total = 1 + len(lines)
        line_gap = min(4.3, (h - 2.2) / max(total, 1))
        top_y = cy + (total - 1) * line_gap / 2.0
        ax.text(cx, top_y, title, ha='center', va='center', fontsize=10.2, fontweight='bold', color=title_col, zorder=4)
        for idx, txt in enumerate(lines, start=1):
            ax.text(cx, top_y - idx * line_gap, txt, ha='center', va='center', fontsize=8.6, color='#334155', zorder=4)

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, *, color: str = '#475569', rad: float = 0.0, label: str = '', lx: float = 0, ly: float = 0):
        ax.annotate(
            '', xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle='-|>,head_length=0.55,head_width=0.35',
                color=color, lw=1.8,
                connectionstyle=f'arc3,rad={rad}',
            ),
            zorder=2,
        )
        if label:
            ax.text(lx, ly, label, ha='center', va='center', fontsize=8.2, fontweight='bold', color=color,
                    bbox=dict(boxstyle='round,pad=0.22', facecolor='#FFFFFF', edgecolor='none', alpha=0.9), zorder=5)

    # Top-left: Checkpoint & Dev Split (shifted right slightly to leave x=0..5 clear for return loop)
    draw_box(16.5, 77.5, 21.0, 15.0, '768d Native Checkpoint', ['75K / 95K Human AL', 'Weights Frozen for Export'], fill='#EFF6FF', edge='#2563EB', title_col='#1E3A8A')
    draw_box(16.5, 52.5, 21.0, 15.0, 'Held-Out dev Split (1,098)', ['Zero Company Overlap', 'vs Train / Test / Golden'], fill='#F0FDFA', edge='#0D9488', title_col='#134E4A')

    # Top-mid-left: Export & Calibration
    draw_box(41.5, 77.5, 20.5, 15.0, 'export_onnx_v97.py', ['Per-Channel Mixed INT8', 'FP32 FFN out.dense & Heads', 'x86 reduce_range=True'], fill='#F8FAFC', edge='#64748B')
    draw_box(41.5, 52.5, 20.5, 15.0, 'build_v97_acl_calibration.py', ['Split Conformal (LAC)', 'OOF LW-Mahalanobis OSR', 'Multi-View P(L1 | Ind)'], fill='#F8FAFC', edge='#64748B')

    # Top-mid-right: ONNX + ACL Bundle
    draw_box(65.5, 65.0, 19.0, 18.0, 'Production Bundle', ['xdata_unified_v97_int8.onnx', '+ acl_calibration.npz', '+ model_manifest.json'], fill='#F5F3FF', edge='#7C3AED', title_col='#4C1D95')

    # Top-right: Serving Runtime
    draw_box(88.5, 65.0, 18.5, 18.0, 'Serving Runtime', ['Singleton Local Accept', 'Same-L1 Hedge / Hybrid OSR', 'Optimistic Partial Commit'], fill='#ECFDF5', edge='#059669', title_col='#064E3B')

    # Bottom row (Right to Left feedback loop)
    draw_box(88.5, 21.0, 18.5, 16.5, 'ALSidecarLedger', ['Low-Margin + Multi-View', 'OSR Risk Priority Queue', '64-Bit SimHash Filter'], fill='#FFFBEB', edge='#D97706', title_col='#78350F')
    draw_box(57.0, 21.0, 23.0, 16.5, 'Human Audit / Sheet Clusters', ['Top-50/200/500 Term Clustering', '(41.8x / 21.2x / 12.3x Leverage)', 'Zero-Leakage Verified Labels'], fill='#FEF2F2', edge='#DC2626', title_col='#7F1D1D')
    draw_box(22.0, 21.0, 27.5, 16.5, 'flywheel_sampler.py', ['KG Entity/Group Holdout Guard', 'Silver-Poison Guard + 70/30 Replay', '8-Gate Canary Promotion'], fill='#EFF6FF', edge='#2563EB', title_col='#1E3A8A')

    # Arrows: Top flow
    draw_arrow(27.3, 77.5, 30.9, 77.5, color='#2563EB')
    draw_arrow(27.3, 52.5, 30.9, 52.5, color='#0D9488')
    draw_arrow(52.1, 77.5, 55.7, 68.5, color='#475569')
    draw_arrow(52.1, 52.5, 55.7, 61.5, color='#475569')
    draw_arrow(75.3, 65.0, 78.9, 65.0, color='#7C3AED')

    # Arrows: Clockwise feedback loop
    draw_arrow(88.5, 55.6, 88.5, 29.7, color='#D97706', label='Yellow / Uncertain', lx=88.5, ly=42.8)
    draw_arrow(78.9, 21.0, 68.9, 21.0, color='#DC2626')
    draw_arrow(45.1, 21.0, 36.1, 21.0, color='#2563EB')

    # Outer-left return path: flywheel_sampler.py -> 768d Native Checkpoint
    ax.plot([7.9, 2.5, 2.5], [21.0, 21.0, 77.5], color='#2563EB', lw=1.8, zorder=2)
    draw_arrow(2.5, 77.5, 5.7, 77.5, color='#2563EB')
    ax.text(2.5, 49.0, 'Retrain\n(8-Gate Pass)', ha='center', va='center', fontsize=8.2, fontweight='bold', color='#1D4ED8',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#EFF6FF', edgecolor='#93C5FD'), zorder=5)

    out = FIG_DIR / 'fig_acl_closed_loop.png'
    fig.savefig(out, dpi=220, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)
    return out


def generate_fig8_v100_v5() -> Path:
    """Create 1x2 V5 93-class blind holdout F1 & 837K full-corpus OOT reduction chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={'wspace': 0.26})
    fig.suptitle(
        'V10.0 (Exp 14): 93-Class V5 Taxonomy Expansion & 837,573-Job Full-Corpus Audit',
        fontsize=15.0,
        fontweight='bold',
        color=PALETTE['navy'],
        y=0.98,
    )

    # Panel A: V5 New-12 Blind Holdout Per-Class F1 (n=648)
    new12_items = [
        ('general_affairs_secretary (n=40)', 73.85),
        ('electrical_control_rd_engineer (n=40)', 82.35),
        ('part_time_general_intern (n=40)', 83.33),
        ('allied_health_specialist (n=40)', 84.06),
        ('sales_assistant_trade (n=40)', 86.49),
        ('real_estate_land_developer (n=40)', 87.32),
        ('skilled_trades_technician (n=40)', 88.00),
        ('dental_clinic_assistant (n=40)', 89.41),
        ('aesthetic_fitness_consultant (n=35)', 90.91),
        ('insurance_underwriting_claims (n=13)', 91.67),
        ('rehab_therapist (n=40)', 97.56),
        ('optometrist (n=30)', 98.31),
    ]
    labels_1 = [x[0] for x in new12_items]
    f1_1 = [x[1] for x in new12_items]
    cols_1 = [PALETTE['amber'] if v < 80 else (PALETTE['teal'] if v < 90 else PALETTE['emerald']) for v in f1_1]
    y1 = np.arange(len(labels_1))
    bars1 = ax1.barh(y1, f1_1, height=0.66, color=cols_1, zorder=3)
    ax1.axvline(87.77, color=PALETTE['navy'], linestyle='--', linewidth=1.3, zorder=4)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(labels_1, fontsize=8.8, color=PALETTE['navy'])
    ax1.set_xlim(50, 108)
    ax1.set_xlabel('Company-Disjoint Blind Holdout F1 (%)', fontsize=10, color=PALETTE['slate'], fontweight='bold')
    ax1.set_title('A. V5 New-12 Holdout F1 (v5_new12_test, n=648)', fontsize=11.5, fontweight='bold', color=PALETTE['navy'], loc='left', pad=10)
    ax1.grid(axis='x', zorder=0)
    ax1.grid(axis='y', visible=False)
    for bar, v in zip(bars1, f1_1):
        x_txt = v + 1.0 if abs(v - 87.77) < 2.0 else v + 0.7
        ax1.text(x_txt, bar.get_y() + bar.get_height() / 2, f'{v:.1f}%', va='center', ha='left', fontsize=8.5, fontweight='bold', color=PALETTE['navy'],
                 bbox=dict(boxstyle='square,pad=0.08', facecolor='#F8FAFC', edgecolor='none', alpha=0.85))
    ax1.text(
        106.5, 0.20,
        'New-12 Macro-F1: 87.77%\nOOT Recall: 95.00%\nOOT AUROC: 0.9697',
        ha='right', va='bottom', fontsize=8.3, fontweight='bold', color='#0F172A',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor=PALETTE['border']),
    )

    # Panel B: Full-Corpus 837,573-Job OOT Rate (V9.9 81-cls vs V10.0 93-cls)
    sources = [
        'All DB\n(837.6K)',
        '104\n(720.9K)',
        'Cake\n(88.3K)',
        'LinkedIn\n(19.6K)',
        'TaiwanJobs\n(6.1K)',
        'Yourator\n(2.6K)',
    ]
    v99_oot = [8.46, 8.98, 5.34, 4.29, 5.50, 7.46]
    v100_oot = [5.60, 5.60, 5.77, 5.85, 2.97, 6.04]
    x2 = np.arange(len(sources))
    w2 = 0.36
    b_v99 = ax2.bar(x2 - w2 / 2, v99_oot, width=w2, color='#94A3B8', label='V9.9 (Exp 13, 81-class)', zorder=3)
    b_v100 = ax2.bar(x2 + w2 / 2, v100_oot, width=w2, color=PALETTE['blue'], label='V10.0 (Exp 14, 93-class V5)', zorder=3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sources, fontsize=9.0, color=PALETTE['navy'])
    ax2.set_ylim(0, 12.2)
    ax2.set_ylabel('Out-of-Taxonomy (OOT) Rate (%)', fontsize=10, color=PALETTE['slate'], fontweight='bold')
    ax2.set_title('B. 837,573-Job Production OOT Reduction (V9.9 -> V10.0)', fontsize=11.5, fontweight='bold', color=PALETTE['navy'], loc='left', pad=10)
    ax2.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', edgecolor=PALETTE['border'], fontsize=8.6)
    ax2.grid(axis='y', zorder=0)
    ax2.grid(axis='x', visible=False)
    for bar, v in zip(b_v99, v99_oot):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.16, f'{v:.2f}%', ha='center', va='bottom', fontsize=8.0, color=PALETTE['slate'])
    for i, (bar, v) in enumerate(zip(b_v100, v100_oot)):
        lbl = f'{v:.2f}%\n(-33.8%)' if i == 0 else f'{v:.2f}%'
        ax2.text(bar.get_x() + bar.get_width() / 2 + (0.06 if i == 0 else 0.0), bar.get_height() + 0.16, lbl, ha='center', va='bottom', fontsize=7.9, fontweight='bold', color='#1D4ED8')
    ax2.text(
        5.35, 11.80,
        'Net -23,918 OOT (70,850 -> 46,932) | 97.10% Skill Cov\n32,968 jobs in 12 new V5 roles (19,812 from V9.9 OOT)',
        ha='right', va='top', fontsize=8.1, fontweight='bold', color='#065F46', zorder=5,
        bbox=dict(boxstyle='round,pad=0.32', facecolor='#ECFDF5', edgecolor='#6EE7B7'),
    )

    fig.subplots_adjust(top=0.86, bottom=0.12, left=0.19, right=0.98)
    out = FIG_DIR / 'fig8_v100_v5_expansion_and_corpus_audit.png'
    fig.savefig(out, dpi=220, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    return out


def main() -> None:
    _configure_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    f0a = generate_fig0a()
    f0b = generate_fig0b()
    f8 = generate_fig8_v100_v5()
    facl = generate_acl_flowchart()
    eqs = generate_equations()
    print(f'Generated {f0a.name}, {f0b.name}, {f8.name}, {facl.name}, and {len(eqs)} equation PNGs under {EQ_DIR}')


if __name__ == '__main__':
    main()
