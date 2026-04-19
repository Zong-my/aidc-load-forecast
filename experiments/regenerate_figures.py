"""Regenerate 6 SVG figures for IEEE TSG double-column paper with larger fonts."""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from pathlib import Path
from statsmodels.tsa.stattools import acf

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 1200,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
})

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _PROJECT_ROOT / 'data'
RESULTS_10C = _PROJECT_ROOT / 'results' / 'data'
OUT_DIR = _PROJECT_ROOT / 'results' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CASE_FIG_DIR = OUT_DIR  # single output directory


def _save(fig, stem):
    """Save figure as SVG+PNG to both paper dir and case10c figures dir."""
    for d in [OUT_DIR, CASE_FIG_DIR]:
        fig.savefig(d / f'{stem}.svg', format='svg')
        fig.savefig(d / f'{stem}.png', format='png', dpi=300)

COLORS = {'MIT': '#1f77b4', 'Helios': '#ff7f0e', 'Alibaba': '#2ca02c', 'Inference': '#d62728'}
LABELS = {'MIT': 'MIT Supercloud', 'Helios': 'Helios Saturn', 'Alibaba': 'Alibaba GenAI', 'Inference': 'Azure Inference'}


def load_datasets():
    """Load all 4 scenario CSVs and return dict of DataFrames."""
    dfs = {}
    for key, fname, col in [
        ('MIT', 'mit_supercloud_15min.csv', 'cluster_power_kw'),
        ('Helios', 'helios_saturn_15min.csv', 'active_gpu_count'),
        ('Alibaba', 'alibaba_v2026_spot_15min.csv', 'active_gpu_count'),
        ('Inference', 'inference_cluster_15min.csv', 'cluster_power_kw'),
    ]:
        df = pd.read_csv(DATA_DIR / fname)
        df['time'] = pd.to_datetime(df['time'], utc=True)
        df['hour'] = df['time'].dt.hour + df['time'].dt.minute / 60.0
        df['value'] = df[col]
        dfs[key] = df
    return dfs


# ── Fig.1: Diurnal power profiles ────────────────────────────────────────────
def fig1_diurnal(dfs):
    # For the Inference scenario, use raw azure_lmm request_count to show
    # the true diurnal pattern of an inference-serving cluster (peak/trough 1.75x).
    # The synthesized inference_cluster power series has a large constant base load
    # that obscures the diurnal amplitude.
    azure_df = pd.read_csv(DATA_DIR / 'azure_lmm_15min.csv')
    azure_df['time'] = pd.to_datetime(azure_df['time'], utc=True)
    azure_df['value'] = azure_df['request_count']

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for key in ['MIT', 'Helios', 'Alibaba', 'Inference']:
        df = azure_df if key == 'Inference' else dfs[key]
        hourly = df.groupby(df['time'].dt.hour)['value'].mean()
        mean_val = hourly.mean()
        if mean_val < 1e-9:
            norm = hourly * 0 + 1.0
        else:
            norm = hourly / mean_val  # mean normalization: ratio to daily mean
        ax.plot(norm.index, norm.values, label=LABELS[key], color=COLORS[key], linewidth=1.5)
    ax.set_xlabel('Hour of Day', fontsize=9)
    ax.set_ylabel('Normalized IT Load', fontsize=9)
    ax.set_title('Diurnal IT Load Profiles', fontsize=9)
    ax.tick_params(axis='both', labelsize=9)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 4, 8, 12, 16, 20])
    ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.7, alpha=0.6)
    ax.legend(loc='lower right', framealpha=0.0, edgecolor='none',
              fontsize=8, handlelength=1.5, handletextpad=0.4, borderpad=0.4)
    fig.tight_layout()
    _save(fig, 'fig1_diurnal')
    plt.close(fig)
    print('  fig1_diurnal saved')


# ── Fig.1 combined: Diurnal profiles + ACF (side-by-side, shared legend) ──────
def fig1_diurnal_acf(dfs):
    azure_df = pd.read_csv(DATA_DIR / 'azure_lmm_15min.csv')
    azure_df['time'] = pd.to_datetime(azure_df['time'], utc=True)
    azure_df['value'] = azure_df['request_count']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 1.8))

    # Left panel: diurnal profiles
    handles = []
    for key in ['MIT', 'Helios', 'Alibaba', 'Inference']:
        df = azure_df if key == 'Inference' else dfs[key]
        hourly = df.groupby(df['time'].dt.hour)['value'].mean()
        mean_val = hourly.mean()
        norm = hourly / mean_val if mean_val > 1e-9 else hourly * 0 + 1.0
        line, = ax1.plot(norm.index, norm.values, label=LABELS[key], color=COLORS[key], linewidth=1.5)
        handles.append(line)
    ax1.set_xlabel('Hour of Day', fontsize=9)
    ax1.set_ylabel('Normalized IT Load', fontsize=9)
    ax1.tick_params(axis='both', labelsize=9)
    ax1.set_xlim(0, 23)
    ax1.set_xticks(range(0, 24, 2))          # major every 2 h
    ax1.xaxis.set_minor_locator(plt.MultipleLocator(1))   # minor every 1 h
    ax1.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
    ax1.axhline(1.0, color='gray', linestyle='--', linewidth=0.7, alpha=0.6)

    # Right panel: ACF
    max_lag = 200
    for key in ['MIT', 'Helios', 'Alibaba', 'Inference']:
        vals = dfs[key]['value'].dropna().values
        acf_vals = acf(vals, nlags=max_lag, fft=True)
        ax2.plot(np.arange(max_lag + 1), acf_vals, color=COLORS[key], linewidth=1.2)
    ax2.axvline(96, color='gray', linestyle='--', linewidth=0.8)
    ax2.annotate('24 h', xy=(96, 0.95), xytext=(104, 0.88),
                 fontsize=9, color='gray', clip_on=True,
                 arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))
    ax2.set_xlabel('Lag (×15 min)', fontsize=9)
    ax2.set_ylabel('ACF', fontsize=9)
    ax2.tick_params(axis='both', labelsize=9)
    ax2.set_xlim(0, max_lag)
    ax2.set_xticks(range(0, 201, 25))        # major every 25 lags
    ax2.xaxis.set_minor_locator(plt.MultipleLocator(12.5))  # minor every ~12.5
    ax2.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))

    # Consistent denser grid for both panels
    for ax in (ax1, ax2):
        ax.grid(which='major', alpha=0.35, linewidth=0.5)
        ax.grid(which='minor', alpha=0.15, linewidth=0.3)

    # ── Layout pass 1: establish axes positions ──────────────────────────────
    fig.tight_layout(rect=[0, 0.21, 1, 1])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_inv = fig.transFigure.inverted()

    # Get xlabel bottom edge in figure [0,1] coords (use ax1; both are symmetric)
    xlabel_bbox = ax1.xaxis.label.get_window_extent(renderer)
    xlabel_bottom_fig = fig_inv.transform((0, xlabel_bbox.y0))[1]

    # ── Place legend first: top edge touching xlabel bottom ───────────────────
    labels_list = [LABELS[key] for key in ['MIT', 'Helios', 'Alibaba', 'Inference']]
    leg = fig.legend(handles, labels_list, loc='upper center', ncol=4,
                     bbox_to_anchor=(0.5, xlabel_bottom_fig),
                     bbox_transform=fig.transFigure,
                     framealpha=0.0, edgecolor='none',
                     fontsize=8, handlelength=1.5, handletextpad=0.4,
                     borderpad=0.3, columnspacing=0.6)

    # ── Layout pass 2: place titles below legend with a small gap ─────────────
    fig.canvas.draw()
    # Small downward gap (4 pt in display coords)
    gap_disp = 4 * fig.dpi / 72

    for ax, content in [(ax1, '(a) Diurnal Profiles'), (ax2, '(b) Autocorrelation')]:
        ax_bbox = ax.get_window_extent(renderer)
        leg_bottom_disp = leg.get_window_extent(renderer).y0
        y_axes = (leg_bottom_disp - gap_disp - ax_bbox.y0) / ax_bbox.height
        ax.text(0.5, y_axes, content,
                transform=ax.transAxes, ha='center', va='top',
                fontsize=9, fontweight='bold', clip_on=False)
    _save(fig, 'fig1_diurnal_acf')
    plt.close(fig)
    print('  fig1_diurnal_acf saved')


# ── Fig.2: ACF comparison ────────────────────────────────────────────────────
def fig2_acf(dfs):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    max_lag = 200
    for key in ['MIT', 'Helios', 'Alibaba', 'Inference']:
        vals = dfs[key]['value'].dropna().values
        acf_vals = acf(vals, nlags=max_lag, fft=True)
        ax.plot(np.arange(max_lag + 1), acf_vals, label=LABELS[key], color=COLORS[key], linewidth=1.2)

    # Vertical lines for 24h and 168h
    lag_24h = 96   # 96 * 15min = 24h
    lag_168h = 672  # not shown if > max_lag
    ax.axvline(lag_24h, color='gray', linestyle='--', linewidth=0.8)
    # Annotate 24h inside axes
    ax.annotate('24 h', xy=(lag_24h, 0.95), xytext=(lag_24h + 8, 0.90),
                fontsize=9, color='gray', clip_on=True,
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))
    if max_lag >= lag_168h:
        ax.axvline(lag_168h, color='gray', linestyle='--', linewidth=0.8)
        ax.annotate('168 h', xy=(lag_168h, 0.95), xytext=(lag_168h + 8, 0.90),
                    fontsize=9, color='gray', clip_on=True,
                    arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))
    ax.set_xlabel('Lag (×15 min)', fontsize=9)
    ax.set_ylabel('ACF', fontsize=9)
    ax.set_title('Autocorrelation Comparison', fontsize=9)
    ax.tick_params(axis='both', labelsize=9)
    ax.set_xlim(0, max_lag)
    ax.legend(loc='lower left', framealpha=0.0, edgecolor='none',
              fontsize=8, handlelength=1.5, handletextpad=0.4, borderpad=0.4)
    fig.tight_layout()
    _save(fig, 'fig2_acf')
    plt.close(fig)
    print('  fig2_acf saved')


# ── Fig.2: STL variance decomposition ────────────────────────────────────────
def fig2_stl():
    scenarios = ['MIT\nSupercloud', 'Helios\nSaturn', 'Alibaba\nGenAI', 'Azure\nInference']
    trend =    [88.80, 85.00, 60.00, 10.01]
    seasonal = [ 1.85,  4.50, 22.31, 82.89]
    residual = [ 9.35, 10.50, 17.69,  7.10]

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(len(scenarios))
    width = 0.5
    p1 = ax.bar(x, trend, width, label='Trend', color='#4e79a7')
    p2 = ax.bar(x, seasonal, width, bottom=trend, label='Seasonal', color='#f28e2b')
    p3 = ax.bar(x, residual, width, bottom=[t + s for t, s in zip(trend, seasonal)],
                label='Residual', color='#76b7b2')

    # Labels on each segment
    for i in range(len(scenarios)):
        # Trend
        ax.text(i, trend[i] / 2, f'{trend[i]:.1f}%', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        # Seasonal
        mid_s = trend[i] + seasonal[i] / 2
        if seasonal[i] > 5:
            ax.text(i, mid_s, f'{seasonal[i]:.1f}%', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        # Residual
        mid_r = trend[i] + seasonal[i] + residual[i] / 2
        if residual[i] > 5:
            ax.text(i, mid_r, f'{residual[i]:.1f}%', ha='center', va='center', fontsize=8, color='white', fontweight='bold')

    ax.set_ylabel('Variance Fraction (%)', fontsize=9)
    ax.set_title('STL Variance Decomposition', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=9)
    ax.tick_params(axis='y', labelsize=9)
    ax.set_ylim(0, 120)
    ax.legend(loc='upper right', framealpha=0.0, edgecolor='none', ncol=3,
              fontsize=8, handlelength=1.5, handletextpad=0.4, borderpad=0.4)
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    _save(fig, 'fig2_stl')
    plt.close(fig)
    print('  fig2_stl saved')


# ── Fig.3: Theory vs measured ─────────────────────────────────────────────────
def fig3_theory_vs_measured():
    with open(RESULTS_10C / 'queueing_theory_validation.json') as f:
        data = json.load(f)

    fig, ax = plt.subplots(figsize=(3.5, 2.25))
    name_map = {'MIT Supercloud': 'MIT', 'Helios Saturn': 'Helios',
                'Alibaba PAI': 'Alibaba', 'Inference': 'Inference'}
    markers = {'MIT': 'o', 'Helios': 's', 'Alibaba': '^', 'Inference': 'D'}
    color_map = {'MIT': COLORS['MIT'], 'Helios': COLORS['Helios'],
                 'Alibaba': COLORS['Alibaba'], 'Inference': COLORS['Inference']}

    # Per-point annotation offset: (xytext, ha, va)
    ann_style = {
        'MIT':       {'xytext': (8,    0), 'ha': 'left',   'va': 'center'},
        'Helios':    {'xytext': (3,   10), 'ha': 'center', 'va': 'bottom'},
        'Alibaba':   {'xytext': (8,    0), 'ha': 'left',   'va': 'center'},
        'Inference': {'xytext': (0,  -12), 'ha': 'center', 'va': 'top'},
    }

    for s in data['scenarios']:
        short = name_map[s['scenario']]
        x = s['theory_daily_attenuation']
        y = s['measured_daily_var_frac']
        ax.scatter(x, y, s=60, marker=markers[short], color=color_map[short],
                   zorder=5, edgecolors='k', linewidths=0.5, label=short)
        st = ann_style[short]
        ax.annotate(short, (x, y), textcoords='offset points',
                    xytext=st['xytext'], ha=st['ha'], va=st['va'],
                    fontsize=9, color=color_map[short])

    # x-axis capped at 0.4 (theory indicator values all lie within [0, 0.36]);
    # y-axis extends further to accommodate Inference's measured diurnal
    # variance fraction of 0.83. No y=x reference line is drawn because the
    # x-axis is a single-frequency PSD attenuation indicator (not a full
    # variance fraction), so point-to-point equality is not the intended
    # comparison; only the relative ordering across clusters is meaningful.
    x_max, y_max = 0.4, 0.95
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_xlabel('Theoretical Attenuation Indicator (Eq. 3)', fontsize=9)
    ax.set_ylabel('Measured Diurnal Var. Frac. $\\pi$', fontsize=9)
    ax.tick_params(axis='both', labelsize=9)
    ax.legend(loc='upper left', framealpha=0.0, edgecolor='none', fontsize=8,
              ncol=5, handlelength=1.2, handletextpad=0.3, borderpad=0.2,
              columnspacing=0.6)

    fig.tight_layout(pad=0.3)
    _save(fig, 'fig3_theory_vs_measured')
    plt.close(fig)
    print('  fig3_theory_vs_measured saved')


# ── Fig.4: GPU power model ───────────────────────────────────────────────────
def fig4_gpu_power():
    with open(RESULTS_10C / 'zeus_power_params.json') as f:
        data = json.load(f)

    # Height: original 2.8 * 4/5 = 2.24; left panel wider, sharing edge with right
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.24),
                                    gridspec_kw={'width_ratios': [3, 2], 'wspace': 0.05},
                                    constrained_layout=True)

    gpu_order = ['v100', 'a40', 'rtx6000', 'p100']
    gpu_colors = {'v100': '#1f77b4', 'a40': '#ff7f0e', 'rtx6000': '#2ca02c', 'p100': '#9467bd'}
    # Zeus GPUs: P = a * PL^b
    handles = []
    for key in gpu_order:
        color = gpu_colors[key]
        g = data['zeus_gpus'][key]
        a, b, r2 = g['params']['a'], g['params']['b'], g['params']['r2']
        pl = np.linspace(g['pl_range'][0], g['pl_range'][1], 100)
        p = a * pl ** b
        gpu_display = g['gpu_name'].replace(' (Ada)', '')
        label = f"{gpu_display} ($R^2$={r2:.3f})"
        line, = ax1.plot(pl, p, color=color, linewidth=1.3, label=label)
        handles.append(line)

    ax1.set_xlabel('Power Limit (W)', fontsize=9)
    ax1.set_ylabel('Measured Power (W)', fontsize=9)
    ax1.set_title('Zeus GPUs', fontsize=9, fontweight='bold')
    ax1.tick_params(axis='both', labelsize=9)
    # Split legend: first 2 (V100, A40) lower-right, last 2 (RTX 6000, P100) upper-left
    leg1 = ax1.legend(handles=handles[2:], loc='upper left', fontsize=8,
                      framealpha=0.0, edgecolor='none',
                      handlelength=1.5, handletextpad=0.4, borderpad=0.3)
    ax1.add_artist(leg1)
    ax1.legend(handles=handles[:2], loc='lower right', fontsize=8,
               framealpha=0.0, edgecolor='none',
               handlelength=1.5, handletextpad=0.4, borderpad=0)

    # Blackwell: P = a * f^b
    bw = data['blackwell']
    a, b, r2 = bw['params']['a'], bw['params']['b'], bw['params']['r2']
    freq = np.linspace(bw['freq_range'][0], bw['freq_range'][1], 100)
    p = a * freq ** b
    ax2.plot(freq, p, color='#d62728', linewidth=1.5)
    ax2.set_xlabel('Frequency (MHz)', fontsize=9)
    ax2.set_title('Blackwell', fontsize=9, fontweight='bold')
    ax2.tick_params(axis='both', labelsize=9)
    ax2.annotate(f"$P = {a:.1f} f^{{{b:.3f}}}$\n$R^2 = {r2:.4f}$",
                 xy=(0.95, 0.08), xycoords='axes fraction', fontsize=9,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3', fc='wheat', alpha=0.8,
                           edgecolor='none'))

    # Move Blackwell y-axis to right side
    ax2.yaxis.set_label_position('right')
    ax2.yaxis.tick_right()
    ax2.set_ylabel('Power (W)', fontsize=9)

    _save(fig, 'fig4_gpu_power')
    plt.close(fig)
    print('  fig4_gpu_power saved')


# ── Fig.5: SSPM Δ R² Heatmap (backbone-wise improvement over baseline) ──────
def fig5_method_comparison():
    """Heatmap of SSPM's R² gain over same-backbone baseline.

    Rows: 9 modern-method backbones (3 models x 3 feature sets).
    Cols: 4 datasets x 2 horizons = 8 (grouped by dataset).
    Cell value: Δ R² = SSPM(backbone) - baseline(same backbone).
    Green = improvement, white = no change. Shows SSPM is model-agnostic.
    """
    # Load data
    fc = {}
    for ds in ['MIT', 'Helios', 'Alibaba', 'Inference']:
        sf = f'_{ds}' if ds != 'MIT' else ''
        with open(RESULTS_10C / f'feature_comparison_results{sf}.json') as f:
            fc[ds] = json.load(f)
    with open(RESULTS_10C / 'sspm_all_backbones_results.json') as f:
        sspm_all = json.load(f)

    # 9 backbones (row order: grouped by model then feature set)
    backbones = [
        ('DLinear',      'Calendar',  'DLinear-Calendar',      'DLinear-Cal'),
        ('DLinear',      'All',       'DLinear-All',           'DLinear-All'),
        ('DLinear',      'Workload',  'DLinear-Workload',      'DLinear-Wl'),
        ('PatchTST',     'Calendar',  'PatchTST-Calendar',     'PatchTST-Cal'),
        ('PatchTST',     'All',       'PatchTST-All',          'PatchTST-All'),
        ('PatchTST',     'Workload',  'PatchTST-Workload',     'PatchTST-Wl'),
        ('iTransformer', 'Calendar',  'iTransformer-Calendar', 'iTrans-Cal'),
        ('iTransformer', 'All',       'iTransformer-All',      'iTrans-All'),
        ('iTransformer', 'Workload',  'iTransformer-Workload', 'iTrans-Wl'),
    ]
    datasets = ['MIT', 'Helios', 'Alibaba', 'Inference']
    horizons = ['16', '96']

    # Build delta matrix: rows = backbones, cols = (ds, h) pairs
    n_rows = len(backbones)
    n_cols = len(datasets) * len(horizons)
    delta = np.zeros((n_rows, n_cols))
    baseline_r2 = np.zeros((n_rows, n_cols))
    sspm_r2 = np.zeros((n_rows, n_cols))

    for i, (_, _, jkey, _) in enumerate(backbones):
        c = 0
        for ds in datasets:
            for h in horizons:
                bl = fc[ds][h][jkey]['r2']
                sspm = sspm_all[ds][h][jkey]['r2']
                baseline_r2[i, c] = bl
                sspm_r2[i, c] = sspm
                delta[i, c] = sspm - bl
                c += 1

    # Figure setup
    fig, ax = plt.subplots(figsize=(7.0, 3.6))

    # Diverging colormap, symmetric around 0
    vmax = max(abs(delta.min()), abs(delta.max()))
    im = ax.imshow(delta, cmap='RdYlGn', aspect='auto',
                   vmin=-vmax, vmax=vmax, interpolation='nearest')

    # Annotate each cell with delta value
    for i in range(n_rows):
        for j in range(n_cols):
            v = delta[i, j]
            color = 'black' if abs(v) < vmax * 0.5 else 'white'
            ax.text(j, i, f'{v:+.3f}', ha='center', va='center',
                    fontsize=7, color=color, fontweight='bold')

    # X-tick labels: grouped by dataset (font sizes match Fig.2)
    col_labels = []
    for ds in datasets:
        for h in horizons:
            col_labels.append(f'H{h}')
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=9)

    # Y-tick labels: backbone short names
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([bb[3] for bb in backbones], fontsize=9)

    # Add dataset group labels above
    for i, ds in enumerate(datasets):
        center_x = i * 2 + 0.5
        ax.text(center_x, -0.75, LABELS[ds], ha='center', va='bottom',
                fontsize=9, fontweight='bold')
        if i < len(datasets) - 1:
            ax.axvline(x=i * 2 + 1.5, color='white', linewidth=1.5, alpha=0.6)

    # Separator between model families on y axis
    for i in [2.5, 5.5]:
        ax.axhline(y=i, color='white', linewidth=1.5, alpha=0.6)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label(r'$\Delta R^2$ (SSPM $-$ same-backbone baseline)', fontsize=9)
    cbar.ax.tick_params(labelsize=9)

    ax.set_xlabel('Forecast horizon (per dataset)', fontsize=9)
    ax.set_title('SSPM Improvement over Same-Backbone Baseline',
                 fontsize=9, fontweight='bold', pad=18)

    fig.tight_layout()
    _save(fig, 'fig5_method_comparison')
    plt.close(fig)
    print('  fig5_method_comparison saved')


# ── Fig.7: π-calibration coverage ────────────────────────────────────────────
def fig6_pi_calibration():
    with open(RESULTS_10C / 's2_fixed_results.json') as f:
        data = json.load(f)

    # Extract H=96 data
    scenarios = ['MIT', 'Helios', 'Alibaba', 'Inference']
    pi_vals, base_cov, adj_cov = [], [], []
    for s in scenarios:
        k = f'{s}_H96'
        pi_vals.append(data[k]['pi'])
        base_cov.append(data[k]['base_coverage'])
        adj_cov.append(data[k]['adj_coverage'])

    # Single-column width, scatter only (left bars are redundant with Table VII)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    improvement = [a - b for a, b in zip(adj_cov, base_cov)]
    color_list = [COLORS[s] for s in scenarios]
    # Per-point label position
    label_style = {
        'MIT':       {'xytext': (8,  0), 'ha': 'left',   'va': 'center'},
        'Helios':    {'xytext': (6,  4), 'ha': 'left',   'va': 'bottom'},
        'Alibaba':   {'xytext': (6,  4), 'ha': 'left',   'va': 'bottom'},
        'Inference': {'xytext': (-8, 0), 'ha': 'right',  'va': 'center'},
    }
    for i, s in enumerate(scenarios):
        ax.scatter(pi_vals[i], improvement[i], s=80, color=color_list[i],
                   edgecolors='k', linewidths=0.5, zorder=5)
        st = label_style[s]
        ax.annotate(s, (pi_vals[i], improvement[i]), textcoords='offset points',
                    xytext=st['xytext'], ha=st['ha'], va=st['va'],
                    fontsize=9, color=color_list[i])
    ax.set_xlabel(r'$\pi$ (Seasonal Variance Fraction)', fontsize=9)
    ax.set_ylabel('Coverage Improvement', fontsize=9)
    ax.tick_params(axis='both', labelsize=9)
    ax.axhline(0, color='gray', linestyle=':', linewidth=0.6, alpha=0.6)

    fig.tight_layout()
    _save(fig, 'fig6_pi_calibration')
    plt.close(fig)
    print('  fig6_pi_calibration saved')


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('Loading datasets...')
    dfs = load_datasets()
    print('Generating figures...')
    fig1_diurnal_acf(dfs)
    fig2_stl()
    fig3_theory_vs_measured()
    fig4_gpu_power()
    fig5_method_comparison()
    fig6_pi_calibration()
    fig7_prediction_comparison()
    fig8_strategy_map()
    print('Done. All 8 figures saved to', OUT_DIR)


# ── Fig.8: Periodicity-predictability strategy map ──────────────────────────
def fig8_strategy_map():
    """Single-panel: π vs best R², intraday (4h) and day-ahead (24h) merged.

    Circle = 4h (intraday), square = 24h (day-ahead). Hollow markers =
    Persistence. Background π zones retained.
    """
    fc, trad = {}, {}
    for ds in ['MIT', 'Helios', 'Alibaba', 'Inference']:
        sf = f'_{ds}' if ds != 'MIT' else ''
        with open(RESULTS_10C / f'feature_comparison_results{sf}.json') as f:
            fc[ds] = json.load(f)
        with open(RESULTS_10C / f'traditional_baseline_results{sf}.json') as f:
            trad[ds] = json.load(f)

    pi_vals = {'MIT': 1.85, 'Helios': 4.50, 'Alibaba': 22.31, 'Inference': 82.89}

    cluster_meta = {
        'MIT':       {'label': 'MIT (Training)',     'color': '#2196F3'},
        'Helios':    {'label': 'Helios (Training)',  'color': '#4CAF50'},
        'Alibaba':   {'label': 'Alibaba (Mixed)',    'color': '#FF9800'},
        'Inference': {'label': 'Inference (Serving)', 'color': '#F44336'},
    }

    fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)

    def best_r2(ds, h_key):
        modern = {k: v['r2'] for k, v in fc[ds][h_key].items()}
        trad_r = {k: v['r2'] for k, v in trad[ds][h_key].items()}
        all_r = {**modern, **trad_r}
        best_k = max(all_r, key=all_r.get)
        return all_r[best_k], best_k

    # Per-cluster annotation: anchor='4h' means at 4h circle, '24h' at square;
    # dir='left'|'below'|'above' selects label placement relative to anchor.
    anno_cfg = {
        'MIT':       {'anchor': '4h',  'dir': 'left',  'xshift':   0},
        'Helios':    {'anchor': '24h', 'dir': 'below', 'xshift':   0},
        'Alibaba':   {'anchor': '4h',  'dir': 'above', 'xshift':   0},
        'Inference': {'anchor': '24h', 'dir': 'below', 'xshift': -10},
    }
    # Dataset name (line 1, 9pt) + parenthesised Table IX type (line 2, 7pt).
    # Alibaba's type stays single-line per user request.
    ds_display = {'MIT': 'MIT', 'Helios': 'Helios',
                  'Alibaba': 'Alibaba', 'Inference': 'Inference'}
    type_display = {
        'MIT':       '(Academic\ntraining)',
        'Helios':    '(Industrial\ntraining)',
        'Alibaba':   '(Mixed ML platform)',
        'Inference': '(Inference\nserving)',
    }

    def place_label(pi, y, ds, color):
        cfg = anno_cfg[ds]
        direction = cfg['dir']
        xs = cfg.get('xshift', 0)
        if direction == 'left':
            ax.annotate(ds_display[ds], (pi, y), textcoords='offset points',
                        xytext=(-6 + xs, 3), ha='right', va='bottom',
                        fontsize=9, color=color)
            ax.annotate(type_display[ds], (pi, y), textcoords='offset points',
                        xytext=(-6 + xs, -3), ha='right', va='top',
                        fontsize=7, color=color)
        elif direction == 'below':
            ax.annotate(ds_display[ds], (pi, y), textcoords='offset points',
                        xytext=(0 + xs, -8), ha='center', va='top',
                        fontsize=9, color=color)
            ax.annotate(type_display[ds], (pi, y), textcoords='offset points',
                        xytext=(0 + xs, -20), ha='center', va='top',
                        fontsize=7, color=color)
        elif direction == 'above':
            # Type (bottom) just above marker; name above type.
            # Slightly lowered per user request.
            ax.annotate(type_display[ds], (pi, y), textcoords='offset points',
                        xytext=(0 + xs, 4), ha='center', va='bottom',
                        fontsize=7, color=color)
            ax.annotate(ds_display[ds], (pi, y), textcoords='offset points',
                        xytext=(0 + xs, 14), ha='center', va='bottom',
                        fontsize=9, color=color)

    for ds, meta in cluster_meta.items():
        pi = pi_vals[ds]
        r2_4h,  _ = best_r2(ds, '16')
        r2_24h, _ = best_r2(ds, '96')
        pers_4h  = trad[ds]['16'].get('Persistence', {}).get('r2')
        pers_24h = trad[ds]['96'].get('Persistence', {}).get('r2')

        # Best method markers
        ax.scatter(pi, r2_4h,  marker='o', s=60, c=meta['color'],
                   edgecolors='black', linewidth=0.5, zorder=5)
        ax.scatter(pi, r2_24h, marker='s', s=50, c=meta['color'],
                   edgecolors='black', linewidth=0.5, zorder=5)

        # Persistence (hollow, faded)
        if pers_4h is not None:
            ax.scatter(pi, pers_4h,  marker='o', s=28, facecolors='none',
                       edgecolors=meta['color'], linewidth=0.9, alpha=0.55, zorder=3)
        if pers_24h is not None:
            ax.scatter(pi, pers_24h, marker='s', s=22, facecolors='none',
                       edgecolors=meta['color'], linewidth=0.9, alpha=0.55, zorder=3)

        # Annotation anchored at 4h circle or 24h square per config
        anchor_y = r2_4h if anno_cfg[ds]['anchor'] == '4h' else r2_24h
        place_label(pi, anchor_y, ds, meta['color'])

    # π zone shading (preserved)
    ax.axvspan(0,  3,    alpha=0.08, color='#2196F3')
    ax.axvspan(3,  15,   alpha=0.08, color='#4CAF50')
    ax.axvspan(15, 50,   alpha=0.08, color='#FF9800')
    ax.axvspan(50, 100,  alpha=0.08, color='#F44336')

    ax.set_xlabel(r'Daily Seasonal Variance $\pi$ (%)', fontsize=9)
    ax.set_ylabel(r'$R^2$', fontsize=9, labelpad=8)
    ax.set_xscale('log')
    # Right edge coincides with red π-zone right edge (x=100)
    ax.set_xlim(0.5, 100)
    ax.set_ylim(-1.0, 1.12)
    ax.axhline(0, color='gray', linewidth=0.5, linestyle=':', alpha=0.6)
    ax.tick_params(axis='both', labelsize=9)
    ax.grid(True, alpha=0.3, linewidth=0.4)

    # Legend: horizon + persistence (fig2-style)
    ax.scatter([], [], marker='o', s=60, c='gray', edgecolors='black',
               linewidth=0.5, label='Intraday 4h')
    ax.scatter([], [], marker='s', s=50, c='gray', edgecolors='black',
               linewidth=0.5, label='Day-ahead 24h')
    ax.scatter([], [], marker='o', s=28, facecolors='none', edgecolors='gray',
               linewidth=0.9, label='Persistence')
    ax.legend(loc='lower left', framealpha=0.55, edgecolor='none',
              facecolor='white', fontsize=7.5,
              handlelength=1.6, handletextpad=0.4, borderpad=0.35)

    _save(fig, 'fig8_strategy_map')
    plt.close(fig)
    print('  fig8_strategy_map saved')


# ── Fig.7: SSPM prediction comparison (Helios 24h best case) ───────────────
def fig7_prediction_comparison():
    """Best-SSPM prediction showcase: Helios 24h iTrans-Wl + SSPM.

    Single-panel: representative 24h forecast window with 80% PI band,
    overlaying SSPM median, non-SSPM baseline, and ground truth.
    Aggregate test-set metrics embedded as an in-axes text box.
    """
    pred_dir = RESULTS_10C / 'predictions' / 'Helios'
    sspm = np.load(pred_dir / 'H96_SSPM_iTransformer-Workload.npz')
    base = np.load(pred_dir / 'H96_iTransformer-Workload.npz')

    truth = sspm['true']
    s50, s10, s90 = sspm['pred_q50'], sspm['pred_q10'], sspm['pred_q90']
    b50 = base['pred_q50']

    # Aggregate test-set metrics (flattened)
    def agg_metrics(y, p):
        yf, pf = y.flatten(), p.flatten()
        ss = ((yf - pf) ** 2).sum()
        st = ((yf - yf.mean()) ** 2).sum()
        r2 = 1 - ss / st
        rmse = np.sqrt(((yf - pf) ** 2).mean())
        smape = (200 * np.abs(yf - pf) / (np.abs(yf) + np.abs(pf) + 1e-6)).mean()
        return r2, rmse, smape

    sspm_r2, sspm_rmse, sspm_sm = agg_metrics(truth, s50)
    base_r2, base_rmse, base_sm = agg_metrics(truth, b50)
    pi_cov = ((truth >= s10) & (truth <= s90)).mean()

    IDX = 186  # representative window
    H = 96
    t_h = np.arange(H) * 0.25  # 15-min step → hours

    # Single-panel, single-column width
    fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)

    green = '#2E7D32'
    green_light = '#81C784'
    gray_dk = '#555555'

    ax.fill_between(t_h, s10[IDX], s90[IDX], color=green_light, alpha=0.28,
                    label='SSPM 80% PI', zorder=2)
    ax.plot(t_h, truth[IDX], color='black', linewidth=1.6,
            label='Ground truth', zorder=5)
    ax.plot(t_h, s50[IDX], color=green, linewidth=1.5,
            label='SSPM median', zorder=4)
    ax.plot(t_h, b50[IDX], color=gray_dk, linewidth=1.0, linestyle='--',
            alpha=0.85, label='Baseline', zorder=3)

    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 25, 4))
    ax.set_xlabel('Forecast lead time (h)', fontsize=9)
    ax.set_ylabel('Active GPU count', fontsize=9)
    ax.tick_params(axis='both', labelsize=9)
    ax.grid(True, alpha=0.3, linewidth=0.4)

    # Legend inside, upper-left
    ax.legend(loc='upper left', framealpha=0.55, edgecolor='none',
              facecolor='white', fontsize=7.5,
              handlelength=1.6, handletextpad=0.4, borderpad=0.35)

    # Aggregate-metrics text box inside, lower-right
    metric_txt = (f"Test set (2,751 wins.):\n"
                  f"$R^2$: {sspm_r2:.3f} vs {base_r2:.3f}\n"
                  f"RMSE: {sspm_rmse:.0f} vs {base_rmse:.0f}\n"
                  f"sMAPE: {sspm_sm:.1f}% vs {base_sm:.1f}%\n"
                  f"PI cov.: {pi_cov*100:.0f}%")
    ax.text(0.97, 0.03, metric_txt, transform=ax.transAxes,
            fontsize=6.8, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='lightgray', alpha=0.85, linewidth=0.5))

    _save(fig, 'fig7_prediction_comparison')
    plt.close(fig)
    print('  fig7_prediction_comparison saved')
