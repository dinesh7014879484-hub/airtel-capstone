"""Part C, Task 5: Matplotlib chart builders (Agg backend, no file saving)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets.loc[tickets["resolution_hours"].notna()].copy()
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(METRO_CITIES, means.values, color="#2563eb")
    ax.set_ylim(0, max(means.values) * 1.15)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(f"Hyderabad averages {means['Hyderabad']:.1f}h resolution time")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    closed = tickets.loc[tickets["resolution_hours"].notna()].copy()
    vals = closed["resolution_hours"].astype(float)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#0f766e", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Median resolution is {vals.median():.1f}h across {len(vals)} tickets")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    num_df = features.select_dtypes(include="number")
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.set_title(f"Correlation matrix across {len(corr.columns)} numeric features")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig
