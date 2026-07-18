import numpy as np
import matplotlib.pyplot as plt
import logging
from scipy.stats import norm
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# ── Palette ───────────────────────────────────────────────────────────────────
MINT    = "#84dcc6"   # histograma principal
LMINT   = "#a5ffd6"   # normal fit curve
SALMON  = "#ffa69e"   # media / líneas secundarias
CORAL   = "#ff686b"   # anotaciones / acentos fuertes
DARK    = "#2d4a45"   # títulos y texto (contraste sobre blanco)
MUTED   = "#6b8a85"
BG      = "#ffffff"
CREAM   = "#f0fdf9"

# ── Reproducible synthetic data ───────────────────────────────────────────────
np.random.seed(42)
raw = np.random.lognormal(mean=7.5, sigma=1.2, size=2000)
log_transformed = np.log(raw)

def stats_label(data):
    mean   = np.mean(data)
    median = np.median(data)
    skew   = (3 * (mean - median)) / np.std(data)
    return mean, median, skew

# ── Shared style ──────────────────────────────────────────────────────────────
TITLE_SIZE = 18
LABEL_SIZE = 13
TICK_SIZE  = 11
ANNOT_SIZE = 12
STAT_SIZE  = 12
FIG_W, FIG_H = 10, 6

def base_fig():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), facecolor=BG)
    ax.set_facecolor(BG)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('#cccccc')
    ax.tick_params(colors=MUTED, labelsize=TICK_SIZE)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_color(MUTED)
    return fig, ax

# ═══════════════════════════════════════════════════════════════════════════════
# PNG 1 — Original distribution
# ═══════════════════════════════════════════════════════════════════════════════
fig1, ax1 = base_fig()

mean_r, median_r, skew_r = stats_label(raw)

n, bins, patches = ax1.hist(raw, bins=60, color=MINT, alpha=0.85, edgecolor=BG, linewidth=0.4)

ax1.axvline(mean_r,   color=CORAL,  linewidth=2.2, linestyle='--', label='Mean')
ax1.axvline(median_r, color=SALMON, linewidth=2.2, linestyle=':',  label='Median')

stat_text = (
    f"Mean:      ${mean_r:,.0f}\n"
    f"Median:  ${median_r:,.0f}\n"
    f"Skewness:  {skew_r:.2f}"
)
ax1.text(
    0.97, 0.95, stat_text,
    transform=ax1.transAxes,
    fontsize=STAT_SIZE,
    verticalalignment='top',
    horizontalalignment='right',
    color=DARK,
    fontfamily='monospace',
    bbox=dict(boxstyle='round,pad=0.5', facecolor=CREAM, edgecolor=MINT, linewidth=1.2)
)

ax1.annotate(
    'Heavy right tail',
    xy=(np.percentile(raw, 96), n.max() * 0.18),
    xytext=(np.percentile(raw, 80), n.max() * 0.55),
    fontsize=ANNOT_SIZE,
    color=CORAL,
    fontweight='bold',
    arrowprops=dict(arrowstyle='->', color=CORAL, lw=1.8),
)

ax1.set_title('Insurance Claim Amounts — Raw Distribution',
              fontsize=TITLE_SIZE, fontweight='bold', color=DARK, pad=18)
ax1.set_xlabel('Claim Amount ($)', fontsize=LABEL_SIZE, labelpad=8)
ax1.set_ylabel('Frequency', fontsize=LABEL_SIZE, labelpad=8)

legend = ax1.legend(fontsize=ANNOT_SIZE, frameon=True, loc='upper center',
                    framealpha=0.95, edgecolor=MINT)
for text in legend.get_texts():
    text.set_color(DARK)

fig1.tight_layout(pad=1.8)
fig1.savefig('png1_raw_distribution.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig1)
print("✓ png1_raw_distribution.png saved")

# ═══════════════════════════════════════════════════════════════════════════════
# PNG 2 — Log-transformed distribution
# ═══════════════════════════════════════════════════════════════════════════════
fig2, ax2 = base_fig()

mean_l, median_l, skew_l = stats_label(log_transformed)

ax2.hist(log_transformed, bins=50, color=MINT, alpha=0.85, edgecolor=BG, linewidth=0.4)

ax2.axvline(mean_l,   color=CORAL,  linewidth=2.2, linestyle='--', label='Mean')
ax2.axvline(median_l, color=SALMON, linewidth=2.2, linestyle=':',  label='Median')

x_range = np.linspace(log_transformed.min(), log_transformed.max(), 300)
pdf_scaled = norm.pdf(x_range, mean_l, np.std(log_transformed))
bin_width = (log_transformed.max() - log_transformed.min()) / 50
pdf_scaled *= len(log_transformed) * bin_width
ax2.plot(x_range, pdf_scaled, color=LMINT, linewidth=2.5, linestyle='-',
         alpha=1.0, label='Normal fit', zorder=5)

stat_text2 = (
    f"Mean:      {mean_l:.2f}\n"
    f"Median:  {median_l:.2f}\n"
    f"Skewness:  {skew_l:.2f}"
)
ax2.text(
    0.03, 0.95, stat_text2,
    transform=ax2.transAxes,
    fontsize=STAT_SIZE,
    verticalalignment='top',
    horizontalalignment='left',
    color=DARK,
    fontfamily='monospace',
    bbox=dict(boxstyle='round,pad=0.5', facecolor=CREAM, edgecolor=MINT, linewidth=1.2)
)

# Get ylim after plotting everything
ymax = ax2.get_ylim()[1]
ax2.annotate(
    'Skewness ≈ 0\nReady to scale',
    xy=(mean_l, ymax * 0.45),
    xytext=(mean_l + 1.2, ymax * 0.72),
    fontsize=ANNOT_SIZE,
    color=CORAL,
    fontweight='bold',
    arrowprops=dict(arrowstyle='->', color=CORAL, lw=1.8),
)

ax2.set_title('After Log Transformation — Distribution Normalized',
              fontsize=TITLE_SIZE, fontweight='bold', color=DARK, pad=18)
ax2.set_xlabel('ln(Claim Amount)', fontsize=LABEL_SIZE, labelpad=8)
ax2.set_ylabel('Frequency', fontsize=LABEL_SIZE, labelpad=8)

legend2 = ax2.legend(fontsize=ANNOT_SIZE, frameon=True, loc='upper right',
                     framealpha=0.95, edgecolor=MINT)
for text in legend2.get_texts():
    text.set_color(DARK)

fig2.tight_layout(pad=1.8)
fig2.savefig('png2_log_transformed.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig2)
print("✓ png2_log_transformed.png saved")
