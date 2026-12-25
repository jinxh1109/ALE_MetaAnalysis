"""Run python scripts/cross_slices.py from ALE_MetaAnalysis. No permutation rerun."""
from pathlib import Path
import csv, xml.etree.ElementTree as ET
import nibabel as nib
import numpy as np
from nilearn.datasets import load_mni152_template
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap

base=Path(__file__).resolve().parents[1]
root=base/'results'/'Cross_10000'
out=root/'slices'
out.mkdir(exist_ok=True)
atlas=nib.load(base/'AAL3/AAL3v1.nii')
lookup={int(i.findtext('index')):i.findtext('name') for i in ET.parse(base/'AAL3/AAL3v1.xml').iter('label')}
bg=nib.as_closest_canonical(load_mni152_template(resolution=1))
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','text.color':'white','figure.facecolor':'black'})
audit=[]
def section(im,y):
    a=im.affine
    assert np.allclose(a[:3,:3],np.diag(im.header.get_zooms()[:3]))
    dx,dy,dz=im.header.get_zooms()[:3]
    x0,y0,z0=a[:3,3]
    j=round((y-y0)/dy)
    assert np.isclose(y0+j*dy,y)
    arr=im.get_fdata()[:,j,:].T
    return arr,[x0-dx/2,x0+(im.shape[0]-.5)*dx,z0-dz/2,z0+(im.shape[2]-.5)*dz]

def draw(ax,t,g,y,labels,color):
    im=nib.as_closest_canonical(nib.load(root/'cluster_overlap'/f'{t}_{g}.nii.gz'))
    mask,ext=section(im,y)
    assert np.isin(mask,[0,1]).all() and mask.any()
    gray,area=section(bg,y)
    ax.imshow(gray,extent=area,origin='lower',cmap='gray',vmin=0,vmax=1.12,interpolation='bilinear')
    ax.imshow(np.ma.masked_equal(mask,0),extent=ext,origin='lower',cmap=ListedColormap([color]),interpolation='nearest')
    ax.set(xlim=(-94,94),ylim=(-88,88));ax.axis('off')
    z,x=np.where(mask)
    points=np.column_stack((ext[0]+(x+.5)*2,x*0+y,ext[2]+(z+.5)*2))
    assert np.allclose(im.header.get_zooms()[:3],2)
    pos=np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine),points)).astype(int)
    areas=np.array([lookup.get(int(i),'') for i in atlas.get_fdata()[tuple(pos.T)]])
    for short,name,tx,tz in labels:
        candidates=points[areas==name]
        assert len(candidates), (t,g,y,name)
        X,Y,Z=candidates[np.linalg.norm(candidates-candidates.mean(0),axis=1).argmin()]
        audit.append([t,g,short,name,int(X),y,int(Z),len(candidates),int(mask.sum())])
        ann=ax.annotate(short,(X,Z),(tx,tz),ha='center',va='center',fontsize=10,weight='bold',
            arrowprops=dict(arrowstyle='-|>',color='white',lw=1.1,shrinkB=3,shrinkA=2,mutation_scale=10))
        ann.arrow_patch.set_path_effects([pe.Stroke(linewidth=2.1,foreground='#242424'),pe.Normal()])
    for xx,s in [(-87,'L'),(87,'R')]:ax.text(xx,-19,s,ha='center',fontsize=9,color='#ced2db')
    ax.text(0,-83,f'y = {y}'.replace('-','−'),ha='center',weight='bold',fontsize=11)
L=('MTG','Temporal_Mid_L',-76,61)
R=('MTG','Temporal_Mid_R',76,61)
M=('MOG','Occipital_Mid_L',-77,53)
F=[('FG','Fusiform_L',-79,-47),('FG','Fusiform_R',79,-47),('STG','Temporal_Sup_R',75,60)]
I=('IFGtri','Frontal_Inf_Tri_R',73,70)
for main in (True,False):
    cols=3 if main else 4
    fig=plt.figure(figsize=(cols*3.42,7.5))
    for row,g in enumerate(['SI_BP','SI_BP_FP']):
        color=['#c184ff','#ffac36'][row]
        top=.955-row*.455
        title=['SI ∩ BP','SI ∩ BP ∩ FP'][row]
        fig.text(.022,top,'AB'[row],color=color,fontsize=16,weight='bold')
        fig.text(.058,top,title,weight='bold',fontsize=15)
        if main:fig.text(.975,top,'All stimuli',ha='right',size=12)
        else:
            for x,s in [(.265,'Dynamic stimuli'),(.738,'Static stimuli')]:
                fig.text(x,top-.039,s,ha='center',size=12,weight='bold')
            fig.add_artist(Line2D([.5,.5],[top-.396,top-.022],color='#454545',lw=.7))
        cells=[('all',-70,[L,R]),('all',-44,F),('all',20,[I])] if main else [
            ('dynamic',-68,[L,R] if not row else [L]),('dynamic',-58,[R]),
            ('static',-76,[M,('MOG','Occipital_Mid_R',77,53)] if not row else [('MOG','Occipital_Mid_R',77,53)]),
            ('static',-72,[L,R] if not row else [R])]
        for j,args in enumerate(cells):
            ax=fig.add_axes([.012+j*.976/cols,top-.399,.976/cols,.395 if main else .351])
            draw(ax,args[0],g,*args[1:],color)
    for y in [.532,.08]:fig.add_artist(Line2D([.02,.98],[y,y],lw=.75,color='#66676b'))
    fig.text(.5,.044,'Spatial overlap of cluster-FWE maps    •    MNI152 coronal sections (mm)    •    Neurological orientation',ha='center',size=10)
    fig.text(.5,.014,'MTG, middle temporal gyrus    ·    STG, superior temporal gyrus    ·    FG, fusiform gyrus    ·    IFGtri, inferior frontal gyrus (pars triangularis)' if main else 'MTG, middle temporal gyrus    ·    MOG, middle occipital gyrus    ·    Arrows indicate selected AAL3 locations',ha='center',size=9,color='#c9cbd2')
    for ext in ['pdf','png']:fig.savefig(out/(('Cross_slices_all' if main else 'Cross_slices_supplement')+'.'+ext),dpi=400)
    plt.close(fig)
with (out/'Cross_slice_labels.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow('condition domains label AAL3 x y z labeled_voxels_in_slice overlap_voxels_in_slice'.split());w.writerows(audit)
