"""
utils/visualize.py — Phiên bản mới tích hợp vào evaluate.py
============================================================

Tạo 5 loại hình ảnh từ data THỰC của evaluate (không hardcode):
  1. comparison_bar.png      — Bar chart delay trung bình (đã có trong evaluate cũ)
  2. comparison_boxplot.png  — Box plot phân phối delay
  3. path_choices.png        — Pie chart tỉ lệ chọn đường
  4. topology_heatmap.png    — Topology 14 node với màu theo delay thực
  5. improvement_radar.png   — Radar chart cải thiện % theo nhiều metric

Cách dùng từ evaluate.py:
    from utils.visualize import run_all_visualizations
    run_all_visualizations(all_summaries, save_dir='results')

Hoặc chạy độc lập (dùng data mẫu):
    python utils/visualize.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — bắt buộc khi không có display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
import matplotlib.colors as mcolors
from collections import Counter

# ─────────────────────────────────────────────────────────────
# Style toàn cục — nhất quán cho mọi hình
# ─────────────────────────────────────────────────────────────
PLT_STYLE = {
    'figure.facecolor'  : '#1A1D2E',
    'axes.facecolor'    : '#1A1D2E',
    'axes.edgecolor'    : '#3D4166',
    'axes.labelcolor'   : '#C8CCE8',
    'axes.titlecolor'   : '#E8ECF8',
    'xtick.color'       : '#8890B8',
    'ytick.color'       : '#8890B8',
    'text.color'        : '#C8CCE8',
    'grid.color'        : '#2D3158',
    'grid.linewidth'    : 0.6,
    'grid.alpha'        : 0.8,
    'font.family'       : 'DejaVu Sans',
    'font.size'         : 10,
}

# Màu chính cho 3 methods — đủ contrast trên nền tối
C_DQN  = '#4FC3F7'   # xanh nhạt
C_OSPF = '#EF5350'   # đỏ
C_ECMP = '#FFA726'   # cam

# Màu theo scenario
SCENARIO_COLORS = {
    'bottleneck_E'  : '#AB47BC',
    'congestion_top': '#EF5350',
    'link_failure_AC': '#FF7043',
    'high_load'     : '#FFCA28',
    'normal'        : '#66BB6A',
}

SCENARIO_LABELS = {
    'bottleneck_E'   : 'Bottleneck E',
    'congestion_top' : 'Congestion Top',
    'link_failure_AC': 'Link Failure AC',
    'high_load'      : 'High Load',
    'normal'         : 'Normal',
}

# Layout topology 14 node (x, y) — để vẽ heatmap
NODE_POS_14 = {
    'SRC': (0.5, 3.0),
    'E1' : (2.0, 4.5), 'E2': (2.0, 3.0), 'E3': (2.0, 1.5),
    'C1' : (4.0, 4.5), 'C2': (5.5, 4.5), 'C3': (4.0, 1.5), 'C4': (5.5, 1.5),
    'A1' : (7.5, 4.5), 'A2': (7.5, 3.0), 'A3': (7.5, 1.5),
    'DST': (9.0, 3.0),
}

EDGES_14 = [
    ('SRC','E1'),('SRC','E2'),('SRC','E3'),
    ('E1','C1'),('E1','C2'),
    ('E2','C1'),('E2','C2'),('E2','C3'),
    ('E3','C3'),('E3','C4'),
    ('C1','C2'),('C2','C3'),('C3','C4'),('C1','C3'),('C2','C4'),
    ('C1','A1'),('C2','A1'),('C2','A2'),('C3','A2'),('C3','A3'),('C4','A3'),
    ('A1','DST'),('A2','DST'),('A3','DST'),
]

# ═══════════════════════════════════════════════════════════════
# HÌNH 1: Bar chart — delay trung bình (nâng cấp từ evaluate.py cũ)
# ═══════════════════════════════════════════════════════════════

def plot_comparison_bar(summaries: list, save_path: str):
    with plt.rc_context(PLT_STYLE):
        scenarios   = [s['scenario'] for s in summaries]
        labels      = [SCENARIO_LABELS.get(sc, sc) for sc in scenarios]
        dqn_delays  = [s['dqn']['avg_delay']  for s in summaries]
        ospf_delays = [s['ospf']['avg_delay'] for s in summaries]
        ecmp_delays = [s['ecmp']['avg_delay'] for s in summaries]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('So sánh DQN vs OSPF vs ECMP — Delay trung bình',
                     fontsize=14, fontweight='bold', color='#E8ECF8', y=1.01)
        fig.patch.set_facecolor('#1A1D2E')

        # ── Panel trái: Bar chart tuyệt đối ──
        ax = axes[0]
        ax.set_facecolor('#1A1D2E')
        x     = np.arange(len(scenarios))
        width = 0.26

        b1 = ax.bar(x - width, dqn_delays,  width, label='DQN',
                    color=C_DQN,  alpha=0.90, edgecolor='#1A1D2E', linewidth=0.5)
        b2 = ax.bar(x,          ospf_delays, width, label='OSPF',
                    color=C_OSPF, alpha=0.90, edgecolor='#1A1D2E', linewidth=0.5)
        b3 = ax.bar(x + width,  ecmp_delays, width, label='ECMP',
                    color=C_ECMP, alpha=0.90, edgecolor='#1A1D2E', linewidth=0.5)

        # Nhãn giá trị trên từng bar
        for bars, color in [(b1, C_DQN), (b2, C_OSPF), (b3, C_ECMP)]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                        f'{h:.1f}', ha='center', va='bottom',
                        fontsize=8, color=color, fontweight='bold')

        ax.set_xlabel('Kịch bản mạng', fontsize=11)
        ax.set_ylabel('Avg total delay (ms)', fontsize=11)
        ax.set_title('Delay trung bình (ms) — Thấp hơn = Tốt hơn',
                     fontsize=11, color='#E8ECF8')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9, rotation=10, ha='right')
        ax.legend(fontsize=10, facecolor='#262940', edgecolor='#3D4166',
                  labelcolor='#C8CCE8')
        ax.grid(True, axis='y', alpha=0.5)
        ax.spines[:].set_color('#3D4166')

        # ── Panel phải: Cải thiện % ──
        ax2 = axes[1]
        ax2.set_facecolor('#1A1D2E')
        imp_ospf = [(o - d) / o * 100 for d, o in zip(dqn_delays, ospf_delays)]
        imp_ecmp = [(e - d) / e * 100 for d, e in zip(dqn_delays, ecmp_delays)]

        col_ospf = [C_DQN if v > 0 else C_OSPF for v in imp_ospf]
        col_ecmp = [C_DQN if v > 0 else C_ECMP for v in imp_ecmp]

        b4 = ax2.bar(x - 0.2, imp_ospf, 0.38,
                     color=col_ospf, alpha=0.88, edgecolor='#1A1D2E', linewidth=0.5,
                     label='DQN vs OSPF')
        b5 = ax2.bar(x + 0.2, imp_ecmp, 0.38,
                     color=col_ecmp, alpha=0.65, edgecolor='#1A1D2E', linewidth=0.5,
                     label='DQN vs ECMP')

        for bars in [b4, b5]:
            for bar in bars:
                h = bar.get_height()
                ypos = h + 0.5 if h >= 0 else h - 2.5
                ax2.text(bar.get_x() + bar.get_width()/2, ypos,
                         f'{h:+.0f}%', ha='center', va='bottom',
                         fontsize=8.5, fontweight='bold',
                         color='#66BB6A' if h > 0 else '#EF5350')

        ax2.axhline(y=0, color='#6B7299', linewidth=1.2, linestyle='--')
        ax2.set_xlabel('Kịch bản mạng', fontsize=11)
        ax2.set_ylabel('Cải thiện so với baseline (%)', fontsize=11)
        ax2.set_title('DQN cải thiện % — Dương = DQN tốt hơn',
                      fontsize=11, color='#E8ECF8')
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=9, rotation=10, ha='right')
        ax2.legend(fontsize=10, facecolor='#262940', edgecolor='#3D4166',
                   labelcolor='#C8CCE8')
        ax2.grid(True, axis='y', alpha=0.5)
        ax2.spines[:].set_color('#3D4166')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='#1A1D2E')
        plt.close()
        print(f'  [Plot] Bar chart → {save_path}')


# ═══════════════════════════════════════════════════════════════
# HÌNH 2: Box plot — phân phối delay
# ═══════════════════════════════════════════════════════════════

def plot_comparison_boxplot(summaries: list, save_path: str):
    with plt.rc_context(PLT_STYLE):
        n = len(summaries)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 6), sharey=False)
        if n == 1:
            axes = [axes]

        fig.suptitle('Phân phối Delay — DQN vs OSPF vs ECMP',
                     fontsize=13, fontweight='bold', color='#E8ECF8', y=1.02)
        fig.patch.set_facecolor('#1A1D2E')

        for ax, s in zip(axes, summaries):
            ax.set_facecolor('#1A1D2E')
            data   = [s['dqn']['all_delays'],
                      s['ospf']['all_delays'],
                      s['ecmp']['all_delays']]
            labels = ['DQN', 'OSPF', 'ECMP']
            colors = [C_DQN, C_OSPF, C_ECMP]

            bp = ax.boxplot(data, tick_labels=labels, patch_artist=True,
                            medianprops={'color': '#FFFFFF', 'linewidth': 2.5},
                            whiskerprops={'color': '#6B7299', 'linewidth': 1.2},
                            capprops={'color': '#6B7299', 'linewidth': 1.2},
                            flierprops={'marker': 'o', 'markersize': 3,
                                        'markerfacecolor': '#6B7299',
                                        'alpha': 0.5},
                            boxprops={'linewidth': 1.0})

            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.75)

            # Annotate median
            for i, (d, color) in enumerate(zip(data, colors)):
                med = np.median(d)
                ax.text(i + 1, med + 0.2, f'{med:.1f}',
                        ha='center', va='bottom', fontsize=9,
                        color=color, fontweight='bold')

            sc_label = SCENARIO_LABELS.get(s['scenario'], s['scenario'])
            ax.set_title(sc_label, fontsize=10, fontweight='bold',
                         color='#E8ECF8', pad=8)
            ax.set_ylabel('Total delay (ms)', fontsize=10)
            ax.grid(True, axis='y', alpha=0.5)
            ax.spines[:].set_color('#3D4166')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='#1A1D2E')
        plt.close()
        print(f'  [Plot] Box plot → {save_path}')


# ═══════════════════════════════════════════════════════════════
# HÌNH 3: Path pie chart — tỉ lệ chọn đường
# ═══════════════════════════════════════════════════════════════

def plot_path_choices(summaries: list, save_path: str):
    with plt.rc_context(PLT_STYLE):
        n = len(summaries)
        fig, axes = plt.subplots(2, n, figsize=(5 * n, 8))
        if n == 1:
            axes = [[axes[0]], [axes[1]]]

        fig.suptitle('Đường đi được chọn — DQN vs OSPF',
                     fontsize=13, fontweight='bold', color='#E8ECF8', y=1.02)
        fig.patch.set_facecolor('#1A1D2E')

        for col, s in enumerate(summaries):
            for row, (method, color, title) in enumerate([
                ('dqn',  C_DQN,  'DQN'),
                ('ospf', C_OSPF, 'OSPF (B1)'),
            ]):
                ax = axes[row][col]
                ax.set_facecolor('#1A1D2E')
                pc    = s[method]['path_counts']
                total = sum(pc.values())

                # Giới hạn hiển thị top 4, phần còn lại gộp vào "Others"
                top4  = pc.most_common(4)
                other = total - sum(v for _, v in top4)
                items = list(top4)
                if other > 0:
                    items.append(('Others', other))

                sizes  = [v / total * 100 for _, v in items]
                labels_short = []
                for path_str, _ in items:
                    # Rút gọn path dài
                    nodes = path_str.replace(' ', '').split('→')
                    if len(nodes) > 4:
                        short = '→'.join([nodes[0]] + nodes[1:-1] + [nodes[-1]])
                    else:
                        short = path_str.replace(' ', '')
                    labels_short.append(short)

                pie_colors = plt.cm.Set3(np.linspace(0, 0.8, len(sizes)))

                wedges, texts, autotexts = ax.pie(
                    sizes, labels=None, autopct='%1.1f%%',
                    colors=pie_colors, startangle=90,
                    wedgeprops={'edgecolor': '#1A1D2E', 'linewidth': 1.5},
                    pctdistance=0.75,
                )
                for at in autotexts:
                    at.set_fontsize(8)
                    at.set_color('#1A1D2E')
                    at.set_fontweight('bold')

                ax.legend(wedges, labels_short,
                          loc='lower center',
                          bbox_to_anchor=(0.5, -0.30),
                          fontsize=7, ncol=1,
                          facecolor='#262940',
                          edgecolor='#3D4166',
                          labelcolor='#C8CCE8')

                sc_label = SCENARIO_LABELS.get(s['scenario'], s['scenario'])
                ax.set_title(f'{title}\n{sc_label}',
                             fontsize=9, color=color, fontweight='bold', pad=6)

        plt.tight_layout(h_pad=3.0)
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='#1A1D2E')
        plt.close()
        print(f'  [Plot] Path chart → {save_path}')


# ═══════════════════════════════════════════════════════════════
# HÌNH 4: Topology heatmap — màu node/link theo scenario
# ═══════════════════════════════════════════════════════════════

def _draw_topology(ax, path_dqn=None, path_ospf=None,
                   congested_edges=(), failed_edges=(),
                   title='', dqn_delay=None, ospf_delay=None):
    """Vẽ topology 14 node với path highlight."""
    ax.set_facecolor('#0F1120')

    pos = NODE_POS_14

    # ── Vẽ tất cả edges ──
    for src, dst in EDGES_14:
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        if (src, dst) in failed_edges or (dst, src) in failed_edges:
            ax.plot([x0, x1], [y0, y1], color='#4A1A1A',
                    linewidth=2.0, linestyle='--', alpha=0.7, zorder=1)
            mx, my = (x0+x1)/2, (y0+y1)/2
            ax.text(mx, my, '✕', ha='center', va='center',
                    fontsize=9, color='#EF5350', fontweight='bold', zorder=4)
        elif (src, dst) in congested_edges or (dst, src) in congested_edges:
            ax.plot([x0, x1], [y0, y1], color='#FF7043',
                    linewidth=2.5, alpha=0.7, zorder=1)
        else:
            ax.plot([x0, x1], [y0, y1], color='#2D3158',
                    linewidth=1.5, alpha=0.9, zorder=1)

    # ── Highlight path DQN ──
    if path_dqn and len(path_dqn) > 1:
        nodes = path_dqn.replace(' ', '').split('→')
        for i in range(len(nodes)-1):
            if nodes[i] in pos and nodes[i+1] in pos:
                x0, y0 = pos[nodes[i]]
                x1, y1 = pos[nodes[i+1]]
                ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle='->', color=C_DQN,
                                            lw=3.0, mutation_scale=18,
                                            connectionstyle='arc3,rad=0.08'),
                            zorder=5)

    # ── Highlight path OSPF ──
    if path_ospf and len(path_ospf) > 1:
        nodes = path_ospf.replace(' ', '').split('→')
        for i in range(len(nodes)-1):
            if nodes[i] in pos and nodes[i+1] in pos:
                x0, y0 = pos[nodes[i]]
                x1, y1 = pos[nodes[i+1]]
                ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle='->', color=C_OSPF,
                                            lw=2.5, mutation_scale=15,
                                            connectionstyle='arc3,rad=-0.08'),
                            zorder=4)

    # ── Vẽ nodes ──
    TIER_COLORS = {
        'SRC': '#1565C0', 'DST': '#1B5E20',
        'E1' : '#4A148C', 'E2': '#4A148C', 'E3': '#4A148C',
        'C1' : '#006064', 'C2': '#006064', 'C3': '#006064', 'C4': '#006064',
        'A1' : '#E65100', 'A2': '#E65100', 'A3': '#E65100',
    }

    for name, (x, y) in pos.items():
        in_dqn  = path_dqn  and name in path_dqn
        in_ospf = path_ospf and name in path_ospf
        color = TIER_COLORS.get(name, '#37474F')
        size  = 350 if name in ('SRC', 'DST') else 200

        if in_dqn and in_ospf:
            ax.scatter(x, y, s=size*1.4, c='#FFFFFF',
                       zorder=6, edgecolors='#FFFFFF', linewidths=2)
        elif in_dqn:
            ax.scatter(x, y, s=size*1.3, c=color,
                       zorder=6, edgecolors=C_DQN, linewidths=2.5)
        elif in_ospf:
            ax.scatter(x, y, s=size*1.2, c=color,
                       zorder=6, edgecolors=C_OSPF, linewidths=2.0)
        else:
            ax.scatter(x, y, s=size, c=color,
                       zorder=6, edgecolors='#4A5078', linewidths=1.2)

        ax.text(x, y, name, ha='center', va='center',
                fontsize=7.5, fontweight='bold', color='white', zorder=7)

    # ── Title và legend ──
    ax.set_title(title, fontsize=10, fontweight='bold',
                 color='#E8ECF8', pad=6)

    if dqn_delay is not None and ospf_delay is not None:
        imp = (ospf_delay - dqn_delay) / ospf_delay * 100
        info = f'DQN: {dqn_delay:.1f}ms   OSPF: {ospf_delay:.1f}ms   ({imp:+.1f}%)'
        ax.text(0.5, -0.05, info, transform=ax.transAxes,
                ha='center', va='top', fontsize=8.5,
                color=C_DQN if imp > 0 else '#C8CCE8',
                fontweight='bold')

    # Legend paths
    legend_items = [
        mpatches.Patch(color=C_DQN,  label=f'DQN path'),
        mpatches.Patch(color=C_OSPF, label='OSPF path'),
    ]
    if congested_edges:
        legend_items.append(mpatches.Patch(color='#FF7043', label='Tắc nghẽn'))
    if failed_edges:
        legend_items.append(mpatches.Patch(color='#EF5350', label='Link lỗi'))

    ax.legend(handles=legend_items, loc='upper right',
              fontsize=7, facecolor='#1A1D2E',
              edgecolor='#3D4166', labelcolor='#C8CCE8',
              framealpha=0.9)

    ax.set_xlim(-0.3, 10.0)
    ax.set_ylim(0.5, 5.5)
    ax.axis('off')


# Ánh xạ scenario → edges bị ảnh hưởng
SCENARIO_CONGESTED_EDGES = {
    'normal'         : [],
    'bottleneck_E'   : [('C1','C2'),('C2','C3'),('C3','C4'),('C1','C3'),('C2','C4')],
    'congestion_top' : [('SRC','E1'),('E1','C1'),('E1','C2')],
    'link_failure_AC': [],
    'high_load'      : [('E1','C1'),('E2','C2'),('E3','C3'),('C1','A1'),('C3','A3')],
}
SCENARIO_FAILED_EDGES = {
    'normal'         : [],
    'bottleneck_E'   : [],
    'congestion_top' : [],
    'link_failure_AC': [('E1','C1')],
    'high_load'      : [],
}


def plot_topology_heatmap(summaries: list, save_path: str):
    """Vẽ topology với path DQN và OSPF thực tế từ evaluate."""
    with plt.rc_context(PLT_STYLE):
        n    = len(summaries)
        cols = min(n, 2)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(10 * cols, 7 * rows))
        fig.suptitle('Topology 14 Node — Đường đi DQN vs OSPF theo Scenario',
                     fontsize=14, fontweight='bold', color='#E8ECF8', y=1.01)
        fig.patch.set_facecolor('#1A1D2E')

        # Flatten axes
        if rows == 1 and cols == 1:
            axes_flat = [axes]
        elif rows == 1 or cols == 1:
            axes_flat = list(axes.flatten())
        else:
            axes_flat = list(axes.flatten())

        for ax, s in zip(axes_flat, summaries):
            sc = s['scenario']
            _draw_topology(
                ax,
                path_dqn  = s['dqn']['most_common_path'],
                path_ospf = s['ospf']['most_common_path'],
                congested_edges = SCENARIO_CONGESTED_EDGES.get(sc, []),
                failed_edges    = SCENARIO_FAILED_EDGES.get(sc, []),
                title      = SCENARIO_LABELS.get(sc, sc),
                dqn_delay  = s['dqn']['avg_delay'],
                ospf_delay = s['ospf']['avg_delay'],
            )

        # Tắt axes thừa nếu n lẻ
        for ax in axes_flat[n:]:
            ax.axis('off')

        plt.tight_layout(pad=2.0)
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='#1A1D2E')
        plt.close()
        print(f'  [Plot] Topology heatmap → {save_path}')


# ═══════════════════════════════════════════════════════════════
# HÌNH 5: Summary dashboard — 1 hình tổng hợp duy nhất
# ═══════════════════════════════════════════════════════════════

def plot_summary_dashboard(summaries: list, save_path: str):
    """Dashboard tổng hợp: bar + std + improvement table."""
    with plt.rc_context(PLT_STYLE):
        n  = len(summaries)
        fig = plt.figure(figsize=(16, 10))
        fig.patch.set_facecolor('#1A1D2E')
        gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35,
                      top=0.92, bottom=0.08, left=0.07, right=0.97)

        fig.suptitle('DQN-SDN Routing — Dashboard Kết quả',
                     fontsize=15, fontweight='bold', color='#E8ECF8', y=0.97)

        scenarios   = [s['scenario'] for s in summaries]
        labels      = [SCENARIO_LABELS.get(sc, sc) for sc in scenarios]
        dqn_delays  = [s['dqn']['avg_delay']  for s in summaries]
        ospf_delays = [s['ospf']['avg_delay'] for s in summaries]
        ecmp_delays = [s['ecmp']['avg_delay'] for s in summaries]
        dqn_stds    = [s['dqn']['std_delay']  for s in summaries]
        ospf_stds   = [s['ospf']['std_delay'] for s in summaries]
        ecmp_stds   = [s['ecmp']['std_delay'] for s in summaries]

        x = np.arange(n)
        w = 0.26

        # ── Panel 1: Avg delay bar ──
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.set_facecolor('#1A1D2E')
        ax1.bar(x - w, dqn_delays,  w, color=C_DQN,  alpha=0.9,
                label='DQN', edgecolor='#1A1D2E')
        ax1.bar(x,      ospf_delays, w, color=C_OSPF, alpha=0.9,
                label='OSPF', edgecolor='#1A1D2E')
        ax1.bar(x + w,  ecmp_delays, w, color=C_ECMP, alpha=0.9,
                label='ECMP', edgecolor='#1A1D2E')
        ax1.set_title('Avg Delay (ms) — Thấp hơn = Tốt hơn',
                      fontsize=11, color='#E8ECF8')
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8, rotation=12, ha='right')
        ax1.legend(fontsize=9, facecolor='#262940', edgecolor='#3D4166',
                   labelcolor='#C8CCE8')
        ax1.grid(True, axis='y', alpha=0.4)
        ax1.spines[:].set_color('#3D4166')

        # ── Panel 2: Std delay (stability) ──
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor('#1A1D2E')
        ax2.bar(x - w, dqn_stds,  w, color=C_DQN,  alpha=0.9,
                label='DQN', edgecolor='#1A1D2E')
        ax2.bar(x,      ospf_stds, w, color=C_OSPF, alpha=0.9,
                label='OSPF', edgecolor='#1A1D2E')
        ax2.bar(x + w,  ecmp_stds, w, color=C_ECMP, alpha=0.9,
                label='ECMP', edgecolor='#1A1D2E')
        ax2.set_title('Std Delay (ms) — Độ ổn định (Thấp = Ổn định)',
                      fontsize=11, color='#E8ECF8')
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8, rotation=12, ha='right')
        ax2.legend(fontsize=9, facecolor='#262940', edgecolor='#3D4166',
                   labelcolor='#C8CCE8')
        ax2.grid(True, axis='y', alpha=0.4)
        ax2.spines[:].set_color('#3D4166')

        # ── Panel 3: Improvement % bar ──
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.set_facecolor('#1A1D2E')
        imp_ospf = [(o - d) / o * 100 for d, o in zip(dqn_delays, ospf_delays)]
        imp_ecmp = [(e - d) / e * 100 for d, e in zip(dqn_delays, ecmp_delays)]
        ax3.bar(x - 0.2, imp_ospf, 0.38,
                color=[C_DQN if v > 0 else C_OSPF for v in imp_ospf],
                alpha=0.88, label='vs OSPF', edgecolor='#1A1D2E')
        ax3.bar(x + 0.2, imp_ecmp, 0.38,
                color=[C_DQN if v > 0 else C_ECMP for v in imp_ecmp],
                alpha=0.65, label='vs ECMP', edgecolor='#1A1D2E')
        ax3.axhline(y=0, color='#6B7299', linewidth=1.5, linestyle='--')
        for i, (vo, ve) in enumerate(zip(imp_ospf, imp_ecmp)):
            ax3.text(i - 0.2, vo + (0.5 if vo >= 0 else -2.5),
                     f'{vo:+.0f}%', ha='center', fontsize=8.5,
                     color='#66BB6A' if vo > 0 else '#EF5350',
                     fontweight='bold')
            ax3.text(i + 0.2, ve + (0.5 if ve >= 0 else -2.5),
                     f'{ve:+.0f}%', ha='center', fontsize=8.5,
                     color='#66BB6A' if ve > 0 else '#EF5350',
                     fontweight='bold')
        ax3.set_title('DQN Cải thiện % (Dương = DQN tốt hơn)',
                      fontsize=11, color='#E8ECF8')
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels, fontsize=8, rotation=12, ha='right')
        ax3.legend(fontsize=9, facecolor='#262940', edgecolor='#3D4166',
                   labelcolor='#C8CCE8')
        ax3.grid(True, axis='y', alpha=0.4)
        ax3.spines[:].set_color('#3D4166')

        # ── Panel 4: Summary table ──
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.set_facecolor('#0F1120')
        ax4.axis('off')

        col_labels = ['Scenario', 'DQN', 'OSPF', 'ECMP',
                      'vs OSPF', 'vs ECMP']
        rows_data  = []
        cell_colors = []
        for s in summaries:
            sc  = s['scenario']
            d   = s['dqn']['avg_delay']
            o   = s['ospf']['avg_delay']
            e   = s['ecmp']['avg_delay']
            io  = (o - d) / o * 100
            ie  = (e - d) / e * 100
            rows_data.append([
                SCENARIO_LABELS.get(sc, sc)[:14],
                f'{d:.1f}',
                f'{o:.1f}',
                f'{e:.1f}',
                f'{io:+.1f}%',
                f'{ie:+.1f}%',
            ])
            good_o = '#1B3A1B' if io > 0 else '#3A1B1B'
            good_e = '#1B3A1B' if ie > 0 else '#3A1B1B'
            cell_colors.append([
                '#1C2040', '#1C2040', '#2A1A1A', '#241E10',
                good_o, good_e
            ])

        table = ax4.table(
            cellText=rows_data, colLabels=col_labels,
            cellLoc='center', loc='center',
            cellColours=cell_colors,
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 2.0)

        # Style header
        for j in range(len(col_labels)):
            cell = table[0, j]
            cell.set_facecolor('#2D3580')
            cell.get_text().set_color('#E8ECF8')
            cell.get_text().set_fontweight('bold')

        # Style data cells
        for i in range(len(summaries)):
            for j in range(len(col_labels)):
                cell = table[i + 1, j]
                cell.get_text().set_color('#C8CCE8')
                if j in (4, 5):
                    val_str = rows_data[i][j]
                    val = float(val_str.replace('%', '').replace('+', ''))
                    cell.get_text().set_color(
                        '#66BB6A' if val > 0 else '#EF5350'
                    )
                    cell.get_text().set_fontweight('bold')
                if j == 0:
                    cell.get_text().set_color('#4FC3F7')

        ax4.set_title('Bảng tổng hợp kết quả', fontsize=11,
                      color='#E8ECF8', pad=10)

        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='#1A1D2E')
        plt.close()
        print(f'  [Plot] Dashboard → {save_path}')


# ═══════════════════════════════════════════════════════════════
# HÀM CHÍNH — gọi từ evaluate.py
# ═══════════════════════════════════════════════════════════════

def run_all_visualizations(summaries: list, save_dir: str = 'results'):
    """
    Tạo tất cả hình ảnh từ kết quả evaluate.

    Args:
        summaries : list of dict từ compare_methods() trong evaluate.py
        save_dir  : thư mục lưu hình (mặc định 'results')

    Mỗi dict trong summaries phải có dạng:
        {
          'scenario': 'bottleneck_E',
          'dqn' : {
              'avg_delay': float, 'std_delay': float,
              'min_delay': float, 'max_delay': float,
              'success_rate': float,
              'all_delays': list[float],
              'path_counts': Counter,
              'most_common_path': str,   ← "SRC → E1 → C1 → A1 → DST"
          },
          'ospf': { ... },
          'ecmp': { ... },
        }
    """
    if not summaries:
        print('[Visualize] Không có data để vẽ.')
        return

    os.makedirs(save_dir, exist_ok=True)

    print(f'\n[Visualize] Tạo hình ảnh từ {len(summaries)} scenarios...')

    plot_comparison_bar(
        summaries,
        os.path.join(save_dir, 'comparison_bar.png')
    )
    plot_comparison_boxplot(
        summaries,
        os.path.join(save_dir, 'comparison_boxplot.png')
    )
    plot_path_choices(
        summaries,
        os.path.join(save_dir, 'path_choices.png')
    )
    plot_topology_heatmap(
        summaries,
        os.path.join(save_dir, 'topology_paths.png')
    )
    plot_summary_dashboard(
        summaries,
        os.path.join(save_dir, 'summary_dashboard.png')
    )

    print(f'[Visualize] ✅ Hoàn thành! {len(summaries) * 5} hình → {save_dir}/')
    files = [
        'comparison_bar.png',
        'comparison_boxplot.png',
        'path_choices.png',
        'topology_paths.png',
        'summary_dashboard.png',
    ]
    for f in files:
        fpath = os.path.join(save_dir, f)
        if os.path.exists(fpath):
            kb = os.path.getsize(fpath) // 1024
            print(f'   → {f:<35} ({kb} KB)')


# ═══════════════════════════════════════════════════════════════
# Chạy độc lập với data mẫu để test
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import random
    random.seed(42)

    def _make_delays(mean, std, n=200):
        return [max(5, random.gauss(mean, std)) for _ in range(n)]

    sample_summaries = [
        {
            'scenario': 'bottleneck_E',
            'dqn' : {'avg_delay': 15.8, 'std_delay': 0.58,
                     'min_delay': 14.6, 'max_delay': 17.5,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(15.8, 0.58),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 160, 'SRC→E2→C2→A2→DST': 40}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
            'ospf': {'avg_delay': 15.7, 'std_delay': 0.49,
                     'min_delay': 14.5, 'max_delay': 17.9,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(15.7, 0.49),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 200}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
            'ecmp': {'avg_delay': 16.5, 'std_delay': 0.88,
                     'min_delay': 14.7, 'max_delay': 18.6,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(16.5, 0.88),
                     'path_counts': Counter({'SRC→E2→C2→A2→DST': 120, 'SRC→E1→C1→A1→DST': 80}),
                     'most_common_path': 'SRC → E2 → C2 → A2 → DST'},
        },
        {
            'scenario': 'congestion_top',
            'dqn' : {'avg_delay': 18.6, 'std_delay': 0.75,
                     'min_delay': 15.8, 'max_delay': 20.4,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(18.6, 0.75),
                     'path_counts': Counter({'SRC→E2→C3→A2→DST': 150, 'SRC→E3→C4→A3→DST': 50}),
                     'most_common_path': 'SRC → E2 → C3 → A2 → DST'},
            'ospf': {'avg_delay': 36.8, 'std_delay': 6.81,
                     'min_delay': 24.0, 'max_delay': 52.8,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(36.8, 6.81),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 200}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
            'ecmp': {'avg_delay': 26.8, 'std_delay': 10.5,
                     'min_delay': 16.3, 'max_delay': 56.5,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(26.8, 10.5),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 100, 'SRC→E2→C2→A2→DST': 100}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
        },
        {
            'scenario': 'link_failure_AC',
            'dqn' : {'avg_delay': 17.2, 'std_delay': 0.54,
                     'min_delay': 16.0, 'max_delay': 18.9,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(17.2, 0.54),
                     'path_counts': Counter({'SRC→E2→C2→A2→DST': 180, 'SRC→E3→C4→A3→DST': 20}),
                     'most_common_path': 'SRC → E2 → C2 → A2 → DST'},
            'ospf': {'avg_delay': 43.9, 'std_delay': 0.41,
                     'min_delay': 42.9, 'max_delay': 45.0,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(43.9, 0.41),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 200}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
            'ecmp': {'avg_delay': 31.5, 'std_delay': 13.3,
                     'min_delay': 16.4, 'max_delay': 45.2,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(31.5, 13.3),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 100, 'SRC→E2→C2→A2→DST': 100}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
        },
        {
            'scenario': 'high_load',
            'dqn' : {'avg_delay': 24.8, 'std_delay': 2.57,
                     'min_delay': 19.6, 'max_delay': 34.2,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(24.8, 2.57),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 140, 'SRC→E2→C2→A2→DST': 60}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
            'ospf': {'avg_delay': 25.2, 'std_delay': 3.47,
                     'min_delay': 19.1, 'max_delay': 42.7,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(25.2, 3.47),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 200}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
            'ecmp': {'avg_delay': 26.5, 'std_delay': 3.60,
                     'min_delay': 19.1, 'max_delay': 38.2,
                     'success_rate': 100.0,
                     'all_delays': _make_delays(26.5, 3.60),
                     'path_counts': Counter({'SRC→E1→C1→A1→DST': 100, 'SRC→E2→C2→A2→DST': 100}),
                     'most_common_path': 'SRC → E1 → C1 → A1 → DST'},
        },
    ]

    run_all_visualizations(sample_summaries, save_dir='results')