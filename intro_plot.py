import matplotlib.pyplot as plt
import numpy as np
from adjustText import adjust_text  # 自动避免文字重叠

# Function to plot with customizable marker shape and edge style from data
def plot_custom_bubble(data):
    plt.rcParams['font.family'] = 'Times New Roman'

    # Create the figure and axis
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot the data points with black edgecolor, dashed/solid edge lines
    for quality, score, size, label, color, marker_shape, edge_style in data:
        ax.scatter(
            quality, score,
            s=size * 10,
            facecolor=color,
            alpha=0.6,
            edgecolor="black",  # 统一黑色边线
            marker=marker_shape,
            linewidth=2,
            linestyle=edge_style,  # dashed=虚线, solid=实线
            label=label
        )

    # Customize the plot
    ax.set_xlabel('Number of Parameters (K)', fontsize=15)
    ax.set_ylabel('PSNR (dB)', fontsize=15)

    # Increase tick label font size
    ax.tick_params(axis='both', which='major', labelsize=15)

    # ===== 新增：先收集所有文本对象，随后用 adjust_text 自动避让 =====
    texts = []

    # Add data labels with custom positioning
    for quality, score, size, label, color, marker_shape, edge_style in data:
        if label == "SYELLE":
            t = ax.text(quality + 0.8, score + 0.2, label, fontsize=12, ha='right', va='bottom')
        elif label == "SYEISP":
            t = ax.text(quality + 0.8, score - 0.2, label, fontsize=17, ha='right', va='top')
        elif label == "LiteEnhanceNet":
            t = ax.text(quality + 0.8, score - 0.6, label, fontsize=17, ha='right', va='bottom')
        elif label == "SGZ":
            t = ax.text(quality + 0.7, score + 0.1, label, fontsize=17, ha='right', va='bottom')
        elif label == "SCI":
            t = ax.text(quality + 0.7, score - 0.2, label, fontsize=17, ha='right', va='bottom')
        elif label == "Zero-DCE++":
            t = ax.text(quality - 0.2, score - 0.3, label, fontsize=17, ha='right', va='bottom')
        else:
            t = ax.text(quality, score, label, fontsize=12, ha='right')
        texts.append(t)

    adjust_text(
        texts, ax=ax,
        arrowprops=dict(arrowstyle='->', color='gray', lw=0.6, alpha=0.8),
        only_move={'points': 'y', 'texts': 'xy'},
        expand_points=(1.1, 1.2), expand_text=(1.05, 1.2),
        force_points=0.2, force_text=0.2,
    )

    ax.grid(True)

    # Legend for bubble sizes
    size_legend = [plt.scatter([], [], s=s * 7, c='gray', alpha=0.6, edgecolor='black') for s in [10, 30, 60, 100]]
    legend_labels = ['<100', '[100, 500]', '[500, 900]', '>900']

    from matplotlib.font_manager import FontProperties
    font_properties = FontProperties(weight='bold')

    legend1 = ax.legend(
        size_legend,
        legend_labels,
        loc='upper right',
        fontsize=10,
        title='# GFLOPS',
        title_fontsize='14',
        scatterpoints=1,
        borderpad=1.2,
        frameon=True,
        markerscale=1.0,
        handletextpad=1.5,
        bbox_to_anchor=(1, 1),
    )
    ax.add_artist(legend1)

    output_path = "bubble_plot.png"   # 可以改成你需要的路径和格式，比如 .pdf
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


# Data for plotting (quality, score, size, label, color, marker_shape, edge_style)
data = [
    (4.05, 23.01, 10, 'MobileIE', 'green', 'o', 'dashed'),
    (4.05, 23.74, 10, 'MobileIE*', 'green', 'o', 'solid'),
    (44.92, 25.82, 10, 'LYT-Net', 'blue', 'o', 'dashed'),
    (44.92, 26.05, 10, 'LYT-Net*', 'blue', 'o', 'solid'),
    (102.47, 21.24, 30, 'SYENet', 'pink', 'o', 'dashed'),
    (102.47, 22.13, 30, 'SYENet*', 'pink', 'o', 'solid'),
    (79.42, 17.57, 20, 'Zero-DCE', 'purple', 'o', 'dashed'),
    (79.42, 17.8, 20, 'Zero-DCE*', 'purple', 'o', 'solid'),
    (4.05, 23.63, 10, 'MobileIE', 'green', 's', 'dashed'),
    (4.05, 23.86, 10, 'MobileIE*', 'green', 's', 'solid'),
    (1144.83, 23.29, 30, 'GuidedHybSensUIR', 'blue', 's', 'dashed'),
    (1144.83, 23.57, 30, 'GuidedHybSensUIR*', 'blue', 's', 'solid'),
    (534.96, 23.89, 60, 'UIEC2Net', 'pink', 's', 'dashed'),
    (534.96, 24.56, 60, 'UIEC2Net*', 'pink', 's', 'solid'),
    (39.97, 19.38, 10, 'UWCNN', 'purple', 's', 'dashed'),
    (39.97, 19.62, 10, 'UWCNN*', 'purple', 's', 'solid'),
    (552.77, 37.57, 40, 'IDN', 'green', '^', 'dashed'),
    (552.77, 37.73, 40, 'IDN*', 'green', '^', 'solid'),
    (288.35, 37.43, 40, 'LAPSRN', 'blue', '^', 'dashed'),
    (288.35, 37.57, 40, 'LAPSRN*', 'blue', '^', 'solid'),
    (21.28, 36.45, 10, 'ESPCN', 'pink', '^', 'dashed'),
    (21.28, 36.62, 10, 'ESPCN*', 'pink', '^', 'solid'),
    (24.51, 36.67, 10, 'SRCNN', 'purple', '^', 'dashed'),
    (24.51, 36.7, 10, 'SRCNN*', 'purple', '^', 'solid')
]

# Call the function with customized data
plot_custom_bubble(data)
