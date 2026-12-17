"""journal figure style: Times / STIX, navy for the grey-box model, greys for the comparators, 600 dpi PNG + TIF"""
import matplotlib as mpl
NAVY = '#1F3A68'; GREY = '#7F7F7F'
GREYS = ['#4D4D4D', '#7F7F7F', '#A6A6A6', '#BFBFBF', '#5E5E5E']


def style():
    mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'Times'], 'mathtext.fontset': 'stix',
                         'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'xtick.direction': 'in', 'ytick.direction': 'in', 'savefig.dpi': 600})


def save(fig, stem):
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
