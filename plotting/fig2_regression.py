"""Fig.2 回归图。直接运行本文件，读取下方路径中的原数据并保存图片。
两张输入DataFrame均需split(train/test)、observed_value、prediction_value列。
保留完整范围和局部放大两个版本；指标均使用全部记录。
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D
from matplotlib.text import Text
from scipy.stats import gaussian_kde

# 服务器原始数据位置；迁移机器时修改 DATA_ROOT。
DATA_ROOT = Path('/public/home/yangxing/code/Aptamer_Affinity/review')
OURS_CSV = DATA_ROOT / 'regression_train_test_plot_20261015/plot_data.csv'
APTATRANS_CSV = DATA_ROOT / 'regression_models_a4_20261015/aptatrans_pretrained_predictions.csv'
OUTPUT_DIR = Path(__file__).resolve().parent / 'generated' / 'fig2'

FONT = 9
COLORS = {'train':'#27868C', 'test':'#C75C62', 'prediction':'#4169B2'}
NAMES = {'ours':'EG-ATrans', 'aptatrans_pretrained':'AptaTrans', 'pair':'PAIR'}
EDGES = np.arange(3.5, 18.55001, .35)
METHODS = ('ours', 'aptatrans_pretrained')
MAXIMA = {'test': .75, 'train': .60}
WIDTH, HEIGHT = 170, 96
def densities(frames):
    cache, maxima = {}, {'train':0., 'test':0.}
    grid = np.linspace(EDGES[0], EDGES[-1], 1000)
    for method, frame in frames.items():
        for split in ('train', 'test'):
            for column in ('observed_value', 'prediction_value'):
                values = frame.loc[frame.split == split, column].to_numpy()
                count, _ = np.histogram(values, bins=EDGES)
                assert count.sum() == len(values)
                histogram = count / (len(values) * np.diff(EDGES))
                kde = gaussian_kde(values, bw_method='scott')
                curve = kde(grid)
                cache[method,split,column] = (histogram,curve,float(np.sqrt(kde.covariance[0,0])))
                maxima[split] = max(maxima[split], histogram.max(), curve.max())
    maxima = {split: float(np.ceil(value*1.1*5)/5) for split,value in maxima.items()}
    return grid,cache,maxima
def add_distribution(ax, method, split, limits, horizontal, grid, cache, maxima):
    for column in ('observed_value','prediction_value'):
        hist,curve,_ = cache[method,split,column]
        truth = column == 'observed_value'
        color = COLORS[split] if truth else COLORS['prediction']
        style = '-' if truth else (0,(3,2))
        if horizontal:
            if truth:
                ax.barh(EDGES[:-1],hist,height=np.diff(EDGES),align='edge',color=color,alpha=.20,lw=0)
            else:
                ax.stairs(hist,EDGES,orientation='horizontal',color=color,ls=style,lw=.5,alpha=.45)
            ax.plot(curve,grid,color=color,ls=style,lw=1.0)
        else:
            if truth:
                ax.bar(EDGES[:-1],hist,width=np.diff(EDGES),align='edge',color=color,alpha=.20,lw=0)
            else:
                ax.stairs(hist,EDGES,color=color,ls=style,lw=.5,alpha=.45)
            ax.plot(grid,curve,color=color,ls=style,lw=1.0)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#B3BEC3')
    ax.tick_params(length=2,width=.5,pad=1)
    if horizontal:
        ax.set_ylim(limits)
        ax.set_xlim(0,maxima[split])
        ax.set_xticks([0,maxima[split]])
        ax.set_xticklabels(['0',f'{maxima[split]:g}'])
        ax.tick_params(axis='y',left=False,labelleft=False)
        ax.set_xlabel('Density',labelpad=1)
    else:
        ax.set_xlim(limits)
        ax.set_ylim(0,maxima[split])
        ax.set_yticks([0,maxima[split]])
        ax.set_yticklabels(['0',f'{maxima[split]:g}'])
        ax.tick_params(axis='x',bottom=False,labelbottom=False)
        ax.set_ylabel('Density',labelpad=1)
def make_axes(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])
def render(frames, audits, density_data, output_dir, full=False):
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    limits = (3.8, 19.0) if full else (3.8, 13.2)
    grid, cache, _ = density_data
    for split in ('train', 'test'):
        for method in METHODS:
            for column in ('observed_value', 'prediction_value'):
                hist, curve, _ = cache[method, split, column]
                assert max(hist.max(), curve.max()) < MAXIMA[split]
    shown = {}
    for index, (method, left) in enumerate(zip(METHODS, (14, 96))):
        bottom, side, gap, marginal = 20, 56, 1, 11
        ax = make_axes(fig, left, bottom, side, side)
        top = make_axes(fig, left, bottom + side + gap, side, marginal)
        right = make_axes(fig, left + side + gap, bottom, marginal, side)
        fig.text((left + side / 2) / WIDTH, 92 / HEIGHT, NAMES[method],
                 ha='center', va='center', weight='bold')
        add_distribution(top, method, 'test', limits, False, grid, cache, MAXIMA)
        add_distribution(right, method, 'train', limits, True, grid, cache, MAXIMA)
        top.text(.97, .95, 'Test', transform=top.transAxes, color=COLORS['test'],
                 ha='right', va='top')
        if index:
            top.set_ylabel('')
            top.tick_params(axis='y', left=False, labelleft=False)
        else:
            top.set_ylabel('Density', labelpad=2)
        right.set_xlabel('')
        ax.plot(limits, limits, color='#929A9E', ls=(0, (4, 3)), lw=.8, zorder=1)
        shown[method] = {}
        for split in ('train', 'test'):
            rows = frames[method][frames[method].split == split]
            metrics = audits[method]['metrics'][split]
            ax.scatter(rows.observed_value, rows.prediction_value,
                       s=10 if split == 'train' else 16,
                       marker='o' if split == 'train' else '^', c=COLORS[split],
                       alpha=.58 if split == 'train' else .85,
                       edgecolors='white', lw=.2, zorder=2 if split == 'train' else 3)
            x = np.linspace(rows.observed_value.min(), rows.observed_value.max(), 300)
            ax.plot(x, metrics['fit_slope'] * x + metrics['fit_intercept'],
                    color=COLORS[split], lw=1, zorder=4)
            column_x = .40 if split == 'train' else .61
            for y, text in ((.967, split.title()), (.900, f'{metrics["Pearson"]:.3f}'),
                            (.833, f'{metrics["RMSE"]:.3f}')):
                ax.text(column_x, y, text, transform=ax.transAxes, color=COLORS[split],
                        va='top', ha='center')
            shown[method][split] = int((rows.observed_value.between(*limits)
                                       & rows.prediction_value.between(*limits)).sum())
            if full:
                assert shown[method][split] == len(rows)
        for y, text in ((.900, 'Pearson r'), (.833, 'RMSE')):
            ax.text(.025, y, text, transform=ax.transAxes, color='#303B40', va='top')
        ax.set(xlim=limits, ylim=limits, aspect='equal')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#5D686D')
        ax.tick_params(length=2.5, width=.6, pad=1.5)
        ticks = [4, 6, 8, 10, 12] if not full else [4, 8, 12, 16]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        if index:
            ax.tick_params(axis='y', labelleft=False)
        ax.grid(color='#E0E5E8', lw=.4, zorder=0)
        ax.set_axisbelow(True)

    fig.text(3 / WIDTH, 48 / HEIGHT, 'Prediction', rotation=90, ha='center', va='center')
    fig.text(81 / WIDTH, 12 / HEIGHT, 'Ground truth', ha='center', va='center')
    fig.text(166 / WIDTH, 48 / HEIGHT, 'Train', rotation=270, color=COLORS['train'],
             ha='center', va='center')
    handles = [Line2D([], [], marker='o', color=COLORS['train'], lw=1, ms=3.5, label='Train'),
               Line2D([], [], marker='^', color=COLORS['test'], lw=1, ms=3.5, label='Test'),
               Line2D([], [], color='#929A9E', lw=.8, ls=(0, (4, 3)), label='1:1'),
               Line2D([], [], color=COLORS['prediction'], lw=1, ls=(0, (3, 2)), label='Predicted')]
    legend = fig.legend(handles=handles, loc='center', bbox_to_anchor=(.5, 4 / HEIGHT),
                        ncol=4, frameon=False, handlelength=1.3,
                        columnspacing=1.3, handletextpad=.4, borderpad=0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    assert {round(t.get_fontsize(), 6) for t in texts} == {FONT}
    for text in texts:
        bounds = text.get_window_extent(renderer)
        assert bounds.x0 >= -.5 and bounds.y0 >= -.5, text.get_text()
        assert bounds.x1 <= fig.bbox.x1 + .5 and bounds.y1 <= fig.bbox.y1 + .5, text.get_text()
    for ax in fig.axes:
        annotations = ax.texts
        for index, first in enumerate(annotations):
            for second in annotations[index + 1:]:
                assert not first.get_window_extent(renderer).overlaps(second.get_window_extent(renderer))
    name = 'Fig2_regression_full' if full else 'Fig2_regression_zoom'
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(output_dir / f'{name}.{extension}', dpi=600, facecolor='white')
    result = {'axis_limits': limits, 'shown': shown, 'font_pt': FONT,
              'figure_mm': [WIDTH, HEIGHT], 'density_maxima': MAXIMA,
              'legend_mm': [v * 25.4 / fig.dpi for v in legend.get_window_extent(renderer).size],
              'no_density_peak_clipping': True, 'all_statistics_use_all_rows': True}
    plt.close(fig)
    return result

def plot_regression(ours, aptatrans, output_dir):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    frames={'ours':ours,'aptatrans_pretrained':aptatrans}
    audits={}
    for name,frame in frames.items():
        audits[name]={'metrics':{}}
        for split in ('train','test'):
            rows=frame[frame.split==split]
            x=rows.observed_value.to_numpy();y=rows.prediction_value.to_numpy()
            slope,intercept=np.polyfit(x,y,1)
            audits[name]['metrics'][split]={'Pearson':np.corrcoef(x,y)[0,1],
                'RMSE':np.sqrt(np.mean((x-y)**2)), 'fit_slope':slope,'fit_intercept':intercept}
    density_data=densities(frames)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':FONT,'axes.labelsize':FONT,
                         'xtick.labelsize':FONT,'ytick.labelsize':FONT,'legend.fontsize':FONT,
                         'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none'}):
        for full in (False,True):render(frames,audits,density_data,output_dir,full=full)


if __name__ == '__main__':
    ours = pd.read_csv(OURS_CSV)
    aptatrans = pd.read_csv(APTATRANS_CSV)
    plot_regression(ours, aptatrans, OUTPUT_DIR)
    print(f'Fig.2 已保存到：{OUTPUT_DIR}')
