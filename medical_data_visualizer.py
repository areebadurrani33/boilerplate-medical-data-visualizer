from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1
df = pd.read_csv(Path(__file__).with_name("medical_examination.csv"))

# 2
bmi = df["weight"] / (df["height"] / 100) ** 2
df["overweight"] = (bmi > 25).astype(int)

# 3
for column in ["cholesterol", "gluc"]:
    df[column] = (df[column] > 1).astype(int)


# 4
def draw_cat_plot():
    # 5
    df_cat = pd.melt(
        df,
        id_vars=["cardio"],
        value_vars=["active", "alco", "cholesterol", "gluc", "overweight", "smoke"],
    )

    # 6
    df_cat = df_cat.groupby(["cardio", "variable", "value"]).size().reset_index(name="total")

    # 7
    chart = sns.catplot(
        data=df_cat,
        x="variable",
        y="total",
        hue="value",
        col="cardio",
        kind="bar",
        errorbar=None,
        height=4.5,
        aspect=1.25,
    )

    # 8
    fig = chart.figure

    # 9
    fig.savefig('catplot.png')
    return fig


# 10
def draw_heat_map():
    # 11
    height_limits = df["height"].quantile([0.025, 0.975])
    weight_limits = df["weight"].quantile([0.025, 0.975])
    df_heat = df.loc[
        (df["ap_lo"] <= df["ap_hi"])
        & df["height"].between(height_limits.loc[0.025], height_limits.loc[0.975])
        & df["weight"].between(weight_limits.loc[0.025], weight_limits.loc[0.975])
    ]

    # 12
    corr = df_heat.corr()

    # 13
    mask = np.triu(np.ones(corr.shape, dtype=bool))

    # 14
    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)

    # 15
    sns.heatmap(
        corr,
        mask=mask,
        ax=ax,
        annot=True,
        fmt=".1f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson correlation", "shrink": 0.75},
    )

    # 16
    fig.savefig('heatmap.png')
    return fig
