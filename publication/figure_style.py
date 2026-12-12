"""Shared visual language for main and supplementary figures."""
import matplotlib as mpl
from matplotlib import font_manager
from pathlib import Path
from matplotlib.text import Text
INK='#202A33'
FREE='#0072B2'
SEARCH='#D55E00'
CORTEX='#7860A7'
STAGES={'a1':'#2868B2','a2':'#26A5A2','a3':'#E2A51A','a4':'#D94A3D'}
FONT='PT Serif'
FONT_FAMILY=[FONT,'STIXGeneral']  # Serif math-symbol fallback for Greek absent in PT Serif.
def configure():
    for path in (Path(__file__).resolve().parent/'fonts').glob('PT_Serif*.ttf'):
        font_manager.fontManager.addfont(str(path))
    mpl.rcParams.update({'font.family':FONT_FAMILY,'font.size':9,'mathtext.fontset':'custom','mathtext.default':'regular',
        'mathtext.rm':FONT,'mathtext.it':FONT,'mathtext.bf':FONT+':weight=bold','mathtext.cal':'Cambria','mathtext.fallback':'stix',
        'axes.labelsize':10,'axes.titlesize':10,'axes.titleweight':'medium','xtick.labelsize':9,'ytick.labelsize':9,
        'legend.fontsize':8.7,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':'#AAB4BD',
        'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white',
        'figure.constrained_layout.use':False,'figure.autolayout':False})
def finish(fig,large=True):
    # Retain the original canvases, font sizes, and layout engine. Only replace
    # opaque anchor notation in the visible artwork.
    for ax in fig.axes:
        ticks=ax.get_xticklabels()
        labels=[t.get_text() for t in ticks]
        if labels==list(STAGES):
            ax.set_xticks(ax.get_xticks(),[f'Stage {i}' for i in range(1,5)])
    for t in fig.findobj(Text):
        t.set_fontfamily(FONT_FAMILY)
        v=t.get_text().replace(r'\mathcal{\rho}',r'\rho').replace('\u2002',' ')
        v=v.replace('Gaze–brain alignment','Depth correspondence').replace('Gaze-brain alignment','Depth correspondence')
        v=v.replace('Cortical prediction (r)','Cortical prediction (raw r)')
        if v in ['A','B','C','D','E','F']:
            v=v.lower();t.set_fontweight('bold')
        elif len(v)>2 and v[0] in 'ABCDEF' and v[1:3]=='  ':v=v[0].lower()+v[1:]
        if v in STAGES:v='Stage '+v[-1]
        t.set_text(v)
        if v in ['Free','Free viewing']:t.set_color(FREE)
        if v in ['Search','Target search']:t.set_color(SEARCH)
        if v.startswith('Stage ') and v[-1:] in '1234':t.set_color(INK)
