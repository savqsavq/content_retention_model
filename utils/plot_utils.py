import matplotlib.pyplot as plt
import seaborn as sns

def corr_plot(df):
    plt.figure(figsize=(7,6))
    sns.heatmap(df.corr(), cmap="coolwarm", center=0)
    plt.title("correlation matrix")
    plt.tight_layout()
    plt.savefig("correlations.png", dpi=120)
    plt.close()

def plot_relationships(df):
    plt.figure(figsize=(6,4))
    sns.scatterplot(x=df.duration_sec, y=df.retention, alpha=0.5)
    plt.title("duration vs retention")
    plt.tight_layout()
    plt.savefig("duration_retention.png", dpi=120)
    plt.close()

    plt.figure(figsize=(6,4))
    sns.scatterplot(x=df.energy_level, y=df.ctr, alpha=0.5, color="orange")
    plt.title("energy level vs ctr")
    plt.tight_layout()
    plt.savefig("energy_ctr.png", dpi=120)
    plt.close()