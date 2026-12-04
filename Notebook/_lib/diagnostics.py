from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import Normalize, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
AREA_THRESHOLDS = (.10, .50, 1.00, 1.50)
def draw_figure(r, path, inset=False):
    c,a=r['context'],r['arrays'];j=int(np.flatnonzero(np.isclose(r['thresholds'],r['threshold']))[0])
    area=a['areas'][j];mean=area.mean(axis=0);low,high=np.quantile(area,[.05,.95],axis=0,method='linear')
    dates=r['dates'].tz_localize(None);prob=(a['maxima']>r['threshold']).mean(axis=0)
    polygons,boundary=r['polygons'],r['boundary']
    cmap=LinearSegmentedColormap.from_list('inundation_probability',['#F0EEE9','#DCE6E8','#ACC5CC','#6B939F','#2F596C'])
    with plt.rc_context({'font.family':'Arial','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,
                         'axes.edgecolor':'#777A7A','axes.linewidth':.6,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'}):
        fig,(ax,mp)=plt.subplots(1,2,figsize=(7.0866,3.8),gridspec_kw={'width_ratios':[1.2,1]},layout=None)
        fig.subplots_adjust(left=.085,right=.99,bottom=.20,top=.86,wspace=.30)
        colors=['#355F71','#517F77','#B77960','#84738E']
        for cut,color in zip(AREA_THRESHOLDS,colors):
            index=int(np.flatnonzero(np.isclose(r['thresholds'],cut))[0])
            curves=a['areas'][index]
            bottom,top=np.quantile(curves,[.05,.95],axis=0,method='linear')
            ax.fill_between(dates,bottom,top,color=color,alpha=.16,lw=0)
            ax.plot(dates,curves.mean(axis=0),color=color,lw=1.35,label=f'> {cut:.2f} m')
        observed_peak=pd.Timestamp(r['summary']['observed_stage_peak_local']).tz_localize(None)
        area_peak=pd.Timestamp(r['summary']['peak_of_mean_area_local']).tz_localize(None)
        ax.axvline(observed_peak,color='#B77960',lw=.9,ls=(0,(3,2)),label='Observed stage peak')
        ax.axvline(area_peak,color='#737B7D',lw=.9,ls=(0,(1,2)),label=f'> {r["threshold"]:.2f} m area peak')
        ax.set(ylabel='Area (km²)')
        ax.set_title('a',loc='left')
        ax.set_xlim(dates[0],dates[-1]);ax.set_ylim(0,a['areas'][np.flatnonzero(np.isclose(r['thresholds'],min(AREA_THRESHOLDS)))[0]].max()*1.08)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%d Oct'))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#DFE1E0',lw=.45)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.14),borderaxespad=0,frameon=False,
                  fontsize=7,ncol=2,handlelength=1.5,columnspacing=.9,labelspacing=.35)
        if inset:
            ins=ax.inset_axes([.53,.09,.43,.34]);stage=a['levels'].mean(axis=0)
            ins.plot(stage,mean,color='#557C8C',lw=.8)
            for t in [35,85,130]:
                ins.annotate('',xy=(stage[t+2],mean[t+2]),xytext=(stage[t],mean[t]),arrowprops={'arrowstyle':'->','lw':.7,'color':'#B77960'})
            ins.set(xlabel='Stage (m)',ylabel='Area (km²)');ins.tick_params(labelsize=5)
            ins.xaxis.label.set_size(5.5);ins.yaxis.label.set_size(5.5);ins.spines[['top','right']].set_visible(False)
        mp.add_collection(PolyCollection(polygons,facecolor='#F2F1EC',edgecolors='none',rasterized=True))
        active=c['land'] & (prob>0)
        mp.add_collection(PolyCollection([p for p,k in zip(polygons,active) if k],array=100*prob[active],cmap=cmap,norm=Normalize(0,100),edgecolors='none',rasterized=True))
        # Channel core is a geographic reference, excluded from inundation area/probability.
        river=~c['land']
        mp.add_collection(PolyCollection([p for p,k in zip(polygons,river) if k],facecolor='#B9C5C9',edgecolors='none',rasterized=True))
        fig.legend(handles=[Patch(facecolor='#B9C5C9',edgecolor='none',label='River-channel cells excluded')],
                   loc='lower right',bbox_to_anchor=(.99,.01),borderaxespad=0,
                   fontsize=7,handlelength=1.2,frameon=False)
        mp.add_collection(LineCollection(boundary,colors='#646B6D',lw=.45,zorder=3))
        mp.plot(float(c['station'].marker_easting_m)/1000,float(c['station'].marker_northing_m)/1000,marker='*',ms=5,markerfacecolor='#C49A63',markeredgecolor='#4F5555',mew=.35,zorder=5)
        mp.text(float(c['station'].marker_easting_m)/1000+1.,float(c['station'].marker_northing_m)/1000-1.5,'Cho Trang',fontsize=6.5,bbox={'facecolor':'white','edgecolor':'none','alpha':.8,'pad':.6},zorder=6)
        mp.autoscale();mp.set_aspect('equal');mp.set_title('b',loc='left')
        mp.set_xlabel('Easting (km)');mp.set_ylabel('Northing (km)')
        from matplotlib.ticker import FuncFormatter,MaxNLocator
        mp.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.0f}'));mp.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.0f}'))
        mp.xaxis.set_major_locator(MaxNLocator(4));mp.yaxis.set_major_locator(MaxNLocator(4));mp.tick_params(length=2.5)
        sm=matplotlib.cm.ScalarMappable(norm=Normalize(0,100),cmap=cmap)
        cb=fig.colorbar(sm,ax=mp,orientation='horizontal',fraction=.055,pad=.18,aspect=28,ticks=[0,25,50,75,100]);cb.set_label('Members with maximum depth > '+f'{r["threshold"]:.2f} m (%)',fontsize=6.8);cb.ax.tick_params(labelsize=6.5,length=2)
        fig.savefig(path,dpi=400,bbox_inches='tight',pad_inches=.04,format='jpg');plt.close(fig)
