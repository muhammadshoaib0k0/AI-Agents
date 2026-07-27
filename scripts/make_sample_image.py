"""One-off script: generates the sample quarterly revenue chart used for image RAG.

Run manually once during setup: python scripts/make_sample_image.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "images" / "revenue_chart.png"

quarters = ["Q1 FY2025", "Q2 FY2025", "Q3 FY2025", "Q4 FY2025"]
revenue_millions = [38.2, 42.7, 49.1, 54.6]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(quarters, revenue_millions, color="#3B6FA0")
ax.bar_label(bars, fmt="$%.1fM")
ax.set_title("Acme Robotics Inc. — Quarterly Revenue, FY2025")
ax.set_ylabel("Revenue ($ millions)")
ax.set_ylim(0, max(revenue_millions) * 1.25)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
print(f"Saved {OUTPUT_PATH}")
