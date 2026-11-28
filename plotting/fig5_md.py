"""Fig.5 MD图。直接运行本文件，读取下方路径中的原数据并保存图片。
rmsd/energy为原图数值DataFrame；structures以apt1/apt5为键，各项包含：
overview_image(图片路径)、overview_view(crop/sites/view)、atoms(原子索引到xyz)、
contacts(DataFrame)、detail_images(按G21/G8/G33索引)、detail_views(相机参数)。
使用现有分子渲染素材；不运行模拟或分子渲染，不改动数值。
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import math
import re
import json
import xml.etree.ElementTree as ET
from PIL import Image
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.colors import to_rgb

# 原始 MD 数值、分子渲染图片和坐标；迁移机器时修改 DATA_ROOT。
DATA_ROOT = Path('/public/home/yangxing/code/Aptamer_Affinity/review')
MD_DIR = DATA_ROOT / 'fig4_text_refined_20261120'
OVERVIEW_DIR = DATA_ROOT / 'fig4_interface_focus_20261124'
RMSD_CSV = MD_DIR / 'analysis/rmsd_1ns_mean_SD.csv'
ENERGY_CSV = MD_DIR / 'analysis/energy_summary.csv'
OUTPUT_DIR = Path(__file__).resolve().parent / 'generated' / 'fig5'
REFERENCE_ENERGY = -13.66  # 历史 1HUT 对照，单位 kcal/mol。

COLORS=['#0072B2','#009E73','#8963A5','#B98124','#C65B39']
STYLES=['-',(0,(5,2)),(0,(3,1,1,1)),(0,(1,1.3)),(0,(7,2,1,2))]
class Canvas:
    def __init__(self,width=178,height=172,offset=(0,0),fig=None):
        self.pw,self.ph=width,height;self.ox,self.oy=offset
        self.fig=fig if fig is not None else plt.figure(figsize=(width/25.4,height/25.4))
        self.letters={}
    def axes(self,x,y,w,h,**kw):
        return self.fig.add_axes([(x+self.ox)/self.pw,1-(y+h+self.oy)/self.ph,w/self.pw,h/self.ph],**kw)
    def text(self,x,y,text,**kw):
        kw.setdefault('va','top')
        return self.fig.text((x+self.ox)/self.pw,1-(y+self.oy)/self.ph,text,fontsize=9,**kw)
    def title(self,x,y,letter,title):
        self.text(x,y,self.letters.get(letter,letter),weight='bold');self.text(x+5,y,title,weight='bold')
    def shifted(self,dy):return Canvas(self.pw,self.ph,(self.ox,self.oy+dy),self.fig)
def project(view, xyz, w=1500, h=1200):
    v = np.asarray(view)
    scale = h / (-2*v[11]*math.tan(math.radians(v[17]/2)))
    c = v[:9].reshape(3, 3).T @ (np.asarray(xyz)-v[12:15]) + v[9:12]
    return np.array([w/2, h/2]) + c[:2]*[scale, -scale]
def axes_style(ax):
    ax.spines[['top','right']].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color('#737B82')
        spine.set_linewidth(.55)
    ax.tick_params(length=2,width=.55,pad=2,color='#737B82')
    ax.set_axisbelow(True)
def overview(ax,name,tags,structures):
    info = structures[name]["overview_view"]
    x0,y0,x1,y1 = info["crop"]
    ax.imshow(Image.open(structures[name]["overview_image"]),extent=(x0,x1,y1,y0))
    for idx,(tag,pos) in enumerate(zip(tags, info["sites"])):
        xy = project(info["view"],pos,1600,1200)
        ax.annotate(tag,xy,xytext=(26,9 if idx==0 else -12),textcoords="offset points",
                    fontsize=9,weight="bold",ha="left",va="center",
                    bbox=dict(fc="white",ec="none",pad=.5),
                    arrowprops=dict(arrowstyle="-",lw=.8,color="#242424"))
        ax.plot(*xy,marker="o",ms=6,mfc="none",mec="#252525",mew=.8)
    ax.set_axis_off()
def detail(c,x,y,name,tag,structures):
    item=structures[name]
    atoms,table=item["atoms"],item["contacts"]
    raster = np.asarray(Image.open(item["detail_images"][tag]).convert("RGB"))
    h,w = raster.shape[:2]
    camera = item["detail_views"][tag]
    contacts = []
    for row in table[table.nucleotide==tag].itertuples():
        a = atoms[int(row.protein_atom_serial)]["xyz"]
        b = atoms[int(row.nucleotide_atom_serial)]["xyz"]
        assert np.isclose(np.linalg.norm(np.subtract(a,b)),row.distance_A)
        p,q = [project(camera,pt,w,h) for pt in (a,b)]
        contacts.append((row,p,q))
    contacts.sort(key=lambda item: (item[1][1]+item[2][1])/2)
    ax = c.axes(x,y+4,53,28)
    ax.imshow(raster,extent=(0,w,h,0))
    pts = np.array([pt for _,p,q in contacts for pt in [p,q]])
    center = (pts.min(axis=0)+pts.max(axis=0))/2
    height = max(np.ptp(pts[:,1])*1.6,np.ptp(pts[:,0])*1.6*28/53,h*.42)
    width = height*53/28
    ax.set(xlim=(center[0]-width/2,center[0]+width/2),ylim=(center[1]+height/2,center[1]-height/2))
    ax.set_axis_off()
    for i,(row,p,q) in enumerate(contacts,1):
        xs,ys = zip(p,q)
        hue = "#ac4c13"
        ax.plot(xs,ys,ls=(0,(2,1.3)),lw=1.35,color=hue,zorder=3)
        ax.scatter(xs,ys,s=12,facecolors="white",edgecolors=hue,linewidths=.85,zorder=4)
        anchor = (p+q)/2
        ax.annotate(str(i),anchor,xytext=(5,-7 if i==2 else 6),textcoords="offset points",
                    weight="bold",fontsize=9,color=hue,va="center",
                    bbox=dict(fc="white",ec="none",pad=.25))
        text_y = y+32+(i-1)*4.1
        c.text(x,text_y,str(i),weight="bold",color=hue)
        c.text(x+4,text_y,f"{row.protein_residue} {row.protein_atom} ··· {tag} {row.nucleotide_atom}")
        c.text(x+53,text_y,f"{row.distance_A:.2f} Å",ha="right")
def draw_structures(c,structures):
    labels = [("Thrombin","#a3a4ab"),("Interface (≤4 Å)","#4a91b8"),
              ("RNA backbone","#009e73"),("Selected nucleotides","#8064a2")]
    c.fig.legend(handles=[Patch(facecolor=color,label=t) for t,color in labels],ncol=4,
                 loc="upper center",bbox_to_anchor=(.5,.997),frameon=False,borderaxespad=0)
    for i,(name,tags) in enumerate([("apt1",["G21","G8"]),("apt5",["G8","G33"])]):
        y = 8+45*i
        c.title(2,y,"AB"[i],f"Apt {name[-1]}–thrombin interface")
        overview(c.axes(2,y+4,61,39),name,tags,structures)
        for x,tag in zip([65,122],tags):
            c.text(x,y,f"{tag} contacts",weight="bold")
            detail(c,x,y,name,tag,structures)
def draw_energy(c,energy,reference_energy):
    summary = energy.sort_values("aptamer")
    ref=reference_energy
    assert summary.aptamer.tolist() == list(range(1, 6)) and summary["count"].eq(3).all()
    c.title(2, 2, "C", "MM/PBSA binding energy")
    c.text(2, 10, "Mean ± SD (n = 3)")
    ax = c.axes(17, 20, 73, 43)
    for row, color in zip(summary.itertuples(index=False), COLORS):
        pale = tuple(.48*v + .52 for v in to_rgb(color))
        ax.bar(row.aptamer, row.mean, width=.55, color=pale, edgecolor=color, lw=.65)
        ax.add_patch(Rectangle((row.aptamer-.37, row.mean-row.std), .74, 2*row.std,
                               facecolor=color, alpha=.13, edgecolor="none"))
        ax.errorbar(row.aptamer, row.mean, yerr=row.std, fmt="none", ecolor="#23292e",
                    elinewidth=.9, capsize=2.6, zorder=5)
    ax.axhline(0, lw=.55, color="#8c9398")
    line = ax.axhline(ref, color="#292e34", dashes=(4, 2), lw=1.25, zorder=4)
    ax.legend([line], [f"1HUT baseline (−{abs(ref):.2f})"], loc="lower right",
              bbox_to_anchor=(1.02,1.05), borderaxespad=0, frameon=False, handlelength=1.6)
    ax.set(xlim=(.45,5.55), ylim=(-105,20), xticks=range(1,6),
           xticklabels=[f"Apt {i}" for i in range(1,6)], yticks=[-100,-75,-50,-25,0],
           ylabel="Energy (kcal/mol)")
    axes_style(ax)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
def draw_rmsd(c,data):
    c.title(95, 2, "D", "RNA RMSD (protein-aligned)")
    ax = c.axes(107, 22, 68, 38)
    handles = []
    for apt, (color, style) in enumerate(zip(COLORS, STYLES), 1):
        rows = data[(data.aptamer == apt) & (data.metric == "rna_rmsd_protein_fit")].sort_values("time_ns")
        assert len(rows) == 100 and rows.n.eq(3).all()
        ax.fill_between(rows.time_ns.to_numpy(), rows.lower.to_numpy(), rows.upper.to_numpy(),
                        color=color, alpha=.10, linewidth=0, zorder=1)
        line, = ax.plot(rows.time_ns, rows["mean"], color=color, ls=style, lw=1, zorder=3)
        handles.append(line)
    ax.legend(handles, [f"Apt {i}" for i in range(1,6)], ncol=3, frameon=False,
              loc="lower left", bbox_to_anchor=(-.15, 1.02), handlelength=1.4,
              columnspacing=.8, handletextpad=.4, borderaxespad=0)
    ax.set(xlim=(0,100), ylim=(0,22), xticks=[0,25,50,75,100], yticks=[0,10,20],
           xlabel="Time (ns)", ylabel="RMSD (Å)")
    axes_style(ax)
def font_attributes(path):
    # Explicit SVG attributes are supported by editors that ignore CSS font shorthand.
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(path)
    count = 0
    for node in tree.iter():
        style = node.get("style", "")
        match = re.search(r"(?:^|;)\s*font:\s*(?:(\d+)\s+)?([\d.]+)px\s+([^;]+)", style)
        if not match:
            # Matplotlib3.10 emits separate CSS properties instead of font shorthand.
            properties = dict(part.strip().split(":", 1) for part in style.split(";") if ":" in part)
            if "font-size" in properties and "font-family" in properties:
                for key in ("font-size", "font-family", "font-weight", "font-style"):
                    if key in properties:
                        node.set(key, properties.pop(key).strip().strip("'"))
                node.set("style", "; ".join(key+":"+value for key,value in properties.items()))
                count += 1
            continue
        weight, size, family = match.groups()
        node.set("font-family", family.strip().strip("'"))
        node.set("font-size", size)
        node.set("font-weight", weight or "400")
        remaining = style[:match.start()] + style[match.end():]
        node.set("style", remaining.strip("; "))
        count += 1
    assert count > 0
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return count
def compact_labels(c):
    for text in list(c.fig.texts):
        label = text.get_text()
        if " ··· " in label:
            text.set_text(label.split(" ··· ")[0])
    c.fig.legends[0].remove()
    entries = [
        (6, "Thrombin", "#a3a4ab"),
        (42, "Interface (≤4 Å)", "#4a91b8"),
        (92, "RNA backbone", "#009e73"),
        (139, "RNA sites", "#8064a2"),
    ]
    for x, label, color in entries:
        c.fig.add_artist(Rectangle((x/c.pw,1-5/c.ph),4/c.pw,2.2/c.ph,
                                  transform=c.fig.transFigure,facecolor=color,edgecolor="none"))
        c.text(x+6,2.4,label)
def legends(c,reference_energy):
    rna_ax, energy_ax = c.fig.axes[-2:]
    rna_ax.get_legend().remove()
    energy_ax.get_legend().remove()
    for apt, color, style, x, y in zip(
            range(1,6), COLORS, STYLES,
            [8,34,60,8,34], [111,111,111,117,117]):
        c.fig.add_artist(Line2D([x/c.pw,(x+5)/c.pw],[1-y/c.ph]*2,
                               transform=c.fig.transFigure,color=color,ls=style,lw=1.05))
        c.text(x+7,y,f"Apt {apt}",va="center")
    c.fig.add_artist(Line2D([107/c.pw,114/c.pw],[1-115/c.ph]*2,
                           transform=c.fig.transFigure,color="#292e34",ls=(0,(4,2)),lw=1.25))
    c.text(117,115,f"1HUT baseline ({reference_energy:.2f})",va="center")
def export(c,stem,output_dir):
    c.fig.canvas.draw()
    renderer = c.fig.canvas.get_renderer()
    outside = []
    for text in c.fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > c.fig.bbox.width+1 or box.y1 > c.fig.bbox.height+1:
            outside.append(text.get_text())
    assert not outside, outside
    for ext in ["pdf","svg","png"]:
        c.fig.savefig(output_dir/f"{stem}.{ext}",dpi=200 if ext=="png" else 360)
    count = font_attributes(output_dir/f"{stem}.svg")
    plt.close(c.fig)
    return {"outside":outside,"explicit_svg_font_attributes":count,"size_mm":[c.pw,c.ph]}

def plot_md(structures, rmsd, energy, output_dir, reference_energy=-13.66):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none',
                         'pdf.fonttype':42,'axes.linewidth':.6}):
        c=Canvas(178,168)
        draw_structures(c,structures);compact_labels(c)
        left=Canvas(c.pw,c.ph,(-93,98),c.fig);left.letters={'D':'C'}
        draw_rmsd(left,rmsd)
        right=Canvas(c.pw,c.ph,(85,98),c.fig);right.letters={'C':'D'}
        draw_energy(right,energy,reference_energy);legends(c,reference_energy)
        export(c,'Fig5_MD',output_dir)


if __name__ == '__main__':
    structures = {}
    for name, tags in [('apt1', ['G21', 'G8']), ('apt5', ['G8', 'G33'])]:
        source_dir = MD_DIR / 'structures' / name
        overview_dir = OVERVIEW_DIR / name
        atoms = json.loads(
            (source_dir / 'source_data/structure/atoms.json').read_text(encoding='utf-8')
        )
        structures[name] = {
            'overview_image': overview_dir / 'overview.png',
            'overview_view': json.loads(
                (overview_dir / 'view.json').read_text(encoding='utf-8')
            ),
            'atoms': {atom['index']: atom for atom in atoms},
            'contacts': pd.read_csv(source_dir / 'source_data/structure/selected_contacts.csv'),
            'detail_images': {tag: source_dir / 'rendered' / f'{tag}.png' for tag in tags},
            'detail_views': {
                tag: json.loads(
                    (source_dir / 'rendered' / f'{tag}_view.json').read_text(encoding='utf-8')
                )
                for tag in tags
            },
        }
    rmsd = pd.read_csv(RMSD_CSV)
    energy = pd.read_csv(ENERGY_CSV)
    plot_md(structures, rmsd, energy, OUTPUT_DIR, reference_energy=REFERENCE_ENERGY)
    print(f'Fig.5 已保存到：{OUTPUT_DIR}')
