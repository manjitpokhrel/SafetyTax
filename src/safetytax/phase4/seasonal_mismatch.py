#!/usr/bin/env python3
"""
Seasonal Mismatch Figure:
Nepal's monthly hydropower generation vs peak demand vs AI inference load.
Shows the structural mismatch: AI demand is flat year-round while
hydropower collapses in dry season.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from safetytax.config import get_results_dir


# ── DATA ──────────────────────────────────────────────────────────
# Nepal monthly approximate generation (MW) based on NEA reports
# Monsoon: June-September (high), Dry: December-April (low)
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# Approximate seasonal generation profile (MW)
# Based on NEA pattern: peak ~2900 monsoon, low ~1175 dry season
generation = [1300, 1200, 1175, 1350, 1800, 2400,
              2750, 2901, 2800, 2400, 1900, 1450]

# Peak demand range (MW) — constant year-round
peak_demand_high = 2380
peak_demand_low = 2077

# AI inference load — flat year-round (illustrative)
# Based on our measurement scenario: 500k users, 50 q/day
# 1784 MWh/year = ~0.20 MW continuous load
ai_load_mw = 0.20  # continuous MW — illustrative
# Scale up for visibility — label it clearly as illustrative
ai_load_visible = 50  # scaled for chart visibility, labeled

x = np.arange(len(months))


def main():
    """Generate the seasonal mismatch figure."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Generation curve
    ax.fill_between(x, generation, alpha=0.3, color='steelblue', label='_nolegend_')
    ax.plot(x, generation, color='steelblue', linewidth=2.5,
            marker='o', markersize=5, label='Hydropower generation (approx. MW)')

    # Peak demand band
    ax.fill_between(x, peak_demand_low, peak_demand_high,
                    alpha=0.2, color='crimson', label='_nolegend_')
    ax.axhline(peak_demand_high, color='crimson', linewidth=1.5,
               linestyle='--',
               label=f'Peak demand range ({peak_demand_low}–{peak_demand_high} MW)')
    ax.axhline(peak_demand_low, color='crimson', linewidth=1.5, linestyle='--')

    # Deficit zone annotation
    ax.fill_between(x,
                    [min(g, peak_demand_low) for g in generation],
                    generation,
                    where=[g < peak_demand_low for g in generation],
                    alpha=0.4, color='orange',
                    label='Dry-season deficit zone')

    # AI load line — scaled for visibility
    ax.axhline(ai_load_visible, color='green', linewidth=2.0,
               linestyle='-.',
               label=f'AI inference load (illustrative, ~{ai_load_mw:.2f} MW actual,\n'
                     f'shown at {ai_load_visible} MW for visibility)\n'
                     f'Constant year-round — mismatched to seasonal supply')

    # Annotations
    ax.annotate('Monsoon peak\n~2,901 MW', xy=(7, 2901), xytext=(8.5, 2750),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='steelblue'),
                color='steelblue')

    ax.annotate('Dry season low\n~1,175 MW', xy=(2, 1175), xytext=(0.2, 900),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='steelblue'),
                color='steelblue')

    ax.annotate('Deficit\n~900–1,200 MW', xy=(2, 1300), xytext=(3.5, 1350),
                fontsize=9, color='darkorange')

    # Formatting
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.set_ylabel('Power (MW)')
    ax.set_xlabel('Month')
    ax.set_title(
        "Nepal's Seasonal Grid Mismatch: Hydropower Generation vs Peak Demand vs AI Inference Load\n"
        "AI inference demand is constant year-round — stress peaks when generation is lowest",
        fontsize=11
    )
    ax.legend(fontsize=8, loc='upper right')
    ax.set_ylim(0, 3200)
    ax.grid(True, alpha=0.3)

    # Shade dry season background
    dry_months = [0, 1, 2, 3, 4, 11]  # Jan-May, Dec
    for dm in dry_months:
        ax.axvspan(dm - 0.5, dm + 0.5, alpha=0.05, color='orange')

    plt.tight_layout()

    out_dir = get_results_dir("phase4")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "seasonal_mismatch.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")
    print()
    print("NOTE: Generation values are approximate from NEA seasonal patterns.")
    print("Replace with exact monthly figures from NEA Load Dispatch Report")
    print("before final submission.")


if __name__ == "__main__":
    main()
