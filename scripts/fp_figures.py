"""Run from the repository root: python scripts/fp_figures.py"""
from pathlib import Path
import csv, json
import numpy as np
import nibabel as nib
from nilearn import datasets
from scipy.ndimage import map_coordinates,label
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

import argparse
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--run',type=Path,help='Exact path to a completed run')
args=parser.parse_args()
base=root/'results/FP_10000'
paths=[args.run] if args.run else [base,base/'formal',base/'formal/standard',*base.glob('formal/*/')]
groups=['FP_all','FP_dynamic','FP_static','FP_motion']
needed=['audit.json','overlap.nii.gz']+[g+'/'+n for g in groups for n in ('ale_z.nii.gz','cluster_labels.nii.gz','clusters.csv')]+['contrast/'+g+'/clusters.csv' for g in ['dynamic_gt_static','static_gt_dynamic']]
def ready(p):
    return all((p/n).is_file() for n in needed) and json.loads((p/'audit.json').read_text(encoding='utf-8-sig'))['config']['n_iters']==10000
matches=list(dict.fromkeys(p for p in paths if ready(p)))
if base in matches and not args.run: matches=[base]
if len(matches)!=1:
    raise SystemExit(f"Expected one complete 10000-permutation run. Found {matches}. Use --run PATH. Missing in {paths[0]}: {[n for n in needed if not (paths[0]/n).exists()]}")
src=matches[0]
print('Using',src)
audit=json.loads((src/'audit.json').read_text(encoding='utf-8-sig'))
cfg=audit['config']
out=src/'FP_figures'
out.mkdir(exist_ok=True)
groups=groups[:3]
fs=datasets.fetch_surf_fsaverage('fsaverage5')
ref=nib.load(src/'overlap.nii.gz')
def read(p):
    a=nib.load(p)
    if a.shape!=ref.shape or not np.allclose(a.affine,ref.affine):raise ValueError(p)
    return a.get_fdata()
labs=[read(src/g/'cluster_labels.nii.gz').astype('int16') for g in groups]
zs=[np.where(l>0,read(src/g/'ale_z.nii.gz'),0) for g,l in zip(groups,labs)]
both=ref.get_fdata()>0
assert np.array_equal(both,(labs[1]>0)&(labs[2]>0))
labs.append(label(both,np.ones((3,3,3)))[0])
cm=mpl.colors.LinearSegmentedColormap.from_list('z',['#b30a34','#f03c15','#ff9700','#ffe751'])
ceiling=max(10,int(np.ceil(max(z.max() for z in zs))))
norm=mpl.colors.Normalize(3,ceiling)
colors=['#00bcde','#fa8735','#ad63f3']
palette=np.array([mpl.colors.to_rgb(c) for c in colors])
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','text.color':'#172632'})
# Orthographic surface renderer. Pixel depth determines the visible triangle.
# Linear interpolation for lighting only. Map values use nearest vertex.
def raster(v,f,sg):
    W,H=1120,780
    px=v[:,1]*sg*5+W/2
    py=H/2-v[:,2]*5
    depth=v[:,0]*sg
    zbuf=np.full((H,W),-np.inf);verts=np.full((H,W),-1,int)
    rgb=np.zeros((H,W))
    tri=v[f];nn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    if np.sum(nn*tri.mean(1))<0:nn=-nn
    nv=np.zeros_like(v)
    for k in range(3):np.add.at(nv,f[:,k],nn)
    nv/=np.linalg.norm(nv,axis=1)[:,None]
    illumination=np.clip(nv@np.array([sg*.82,-sg*.25,.51]),0,1)
    light=.52+.36*illumination-.113*np.tanh(sulc)
    for start in range(0,len(f),256):
        faces=f[start:start+256]
        x,y=px[faces],py[faces]
        xmin=np.ceil(x.min(1)).astype(int); ymin=np.ceil(y.min(1)).astype(int)
        dx=(x.max(1).astype(int)-xmin+1);dy=(y.max(1).astype(int)-ymin+1)
        cnt=dx*dy;ii=np.repeat(np.arange(len(cnt)),cnt)
        seq=np.arange(len(ii))-np.repeat(np.cumsum(cnt)-cnt,cnt)
        X=xmin[ii]+seq%dx[ii];Y=ymin[ii]+seq//dx[ii]
        a,b,c=x.T;d,e,g=y.T
        den=(e-g)*(a-c)+(c-b)*(d-g)
        den[den==0]=np.nan
        u=((e-g)[ii]*(X-c[ii])+(c-b)[ii]*(Y-g[ii]))/den[ii]
        w=((g-d)[ii]*(X-c[ii])+(a-c)[ii]*(Y-g[ii]))/den[ii]
        inside=(u>=0)&(w>=0)&(u+w<=1)
        X,Y=X[inside],Y[inside]
        ids=faces[ii[inside]]
        bary=np.column_stack([u[inside],w[inside],1-u[inside]-w[inside]])
        z=(depth[ids]*bary).sum(1)
        np.maximum.at(zbuf,(Y,X),z)
        ok=z==zbuf[Y,X];Y,X=Y[ok],X[ok]
        verts[Y,X]=ids[ok,bary[ok].argmax(1)]
        rgb[Y,X]=(light[ids[ok]]*bary[ok]).sum(1)
    return verts,rgb

fig,axes=plt.subplots(4,4,figsize=(7.12,7.08))
fig.subplots_adjust(.018,.107,.982,.938,wspace=.01,hspace=.28)
for b,t in zip(axes[0],['Left lateral','Right lateral','Left medial','Right medial']):
    fig.text(b.get_position().x0+b.get_position().width/2,.974,t,size=8,ha='center')
for i,title in enumerate(['Face perception (pooled dynamic and static)','Dynamic face perception','Static face perception','Dynamic and static map overlap (descriptive)']):
    fig.text(.032,axes[i,0].get_position().y1+.004,'ABCD'[i]+'    '+title,size=9,weight='bold')
sampled=[set() for _ in labs];shown=[set() for _ in labs]
ventral,va=plt.subplots(1,4,figsize=(7.12,2.85))
ventral.subplots_adjust(.02,.22,.98,.86,wspace=.035)
for ax,title in zip(va,['A   All','B   Dynamic','C   Static','D   Overlap']):
    ax.set_title(title,size=9,weight='bold')
    ax.axis('off')
    ax.set_xlim(-87,87)
    ax.set_ylim(-115,95)
    ax.set_aspect('equal')
mixed=0
for j,h in enumerate(['left','right']):
    def surf(key):return nib.load(fs[key+'_'+h]).agg_data()
    v,f=surf('infl');v=v.astype(float)
    sulc=surf('sulc')
    white,pial=surf('white')[0],surf('pial')[0]
    points=np.array([white*(1-q)+pial*q for q in np.linspace(0,1,11)])
    ijk=nib.affines.apply_affine(np.linalg.inv(ref.affine),points).transpose(2,0,1)
    def sample(x):return map_coordinates(x,ijk,order=0,mode='constant')
    ids=[sample(l) for l in labs]
    for a,s in zip(ids,sampled):s.update(np.unique(a))
    values=[sample(z) for z in zs]
    marks=[z.max(0) for z in values]
    sources=[a[z.argmax(0),np.arange(len(v))] for a,z in zip(ids,values)]
    d,s=[a.any(0) for a in ids[1:3]]
    common=ids[3].any(0)
    cat=d.astype(int)+2*s.astype(int)
    # For distinct-depth hits, show the active sample closest to mid-cortex.
    # Exact distance ties favor the pial side.
    conflict=(d&s)&~common
    order=[5,6,4,7,3,8,2,9,1,10,0]
    codes=(ids[1]>0).astype(int)+2*(ids[2]>0)
    near=codes[order][:,conflict]
    cat[conflict]=near[(near>0).argmax(axis=0),np.arange(near.shape[1])]
    assert np.array_equal(cat==3,common)
    assert np.array_equal(cat>0,d|s)
    print(h, 'conflicts, dynamic, static:',conflict.sum(),(cat[conflict]==1).sum(),(cat[conflict]==2).sum())
    mixed+=int(conflict.sum())
    marks.append(cat)
    sources.append(ids[3].max(0))
    # Inferior view, anterior up. Use native pial coordinates for the two hemispheres.
    vent=pial.astype(float)[:,[2,0,1]]
    vent[:,0]*=-1
    vent[:,2]+=10
    # Rotate the raster to accommodate the longer anterior-posterior extent.
    pix,gray=raster(np.column_stack([vent[:,0],-vent[:,2],vent[:,1]]),f,1)
    valid=pix>=0
    for i,m in enumerate(marks):
        img=np.zeros((*pix.shape,4));img[valid,:3]=gray[valid,None];img[valid,3]=1
        hit=valid&(m[pix]>0); k=pix[hit]
        img[hit,:3]=cm(norm(m[k]))[:,:3] if i<3 else palette[m[k]-1]
        va[i].imshow(np.rot90(img,-1),extent=(-78,78,-122,102),interpolation='antialiased')
    for view,sg in enumerate([2*j-1,1-2*j]):
        pix,gray=raster(v,f,sg)
        valid=pix>=0
        for i,m in enumerate(marks):
            ax=axes[i,j+view*2];ax.axis('off')
            img=np.ones((*pix.shape,3));img[valid]=gray[valid,None]
            hit=valid&(m[pix]>0)
            k=pix[hit];shown[i].update(np.unique(sources[i][k]))
            img[hit]=cm(norm(m[k]))[:,:3] if i<3 else palette[m[k]-1]
            ax.imshow(np.uint8(np.clip(img,0,1)*255),interpolation='antialiased')
cb=fig.colorbar(mpl.cm.ScalarMappable(norm,cm),cax=fig.add_axes([.118,.059,.263,.016]),orientation='horizontal',ticks=np.unique(np.rint(np.linspace(3,ceiling,6))))
cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7,length=2)
fig.text(.025,.060,'A–C   Z',weight='bold',size=8)
keys=['Dynamic only','Static only','Overlap']
fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,keys)],loc='lower center',bbox_to_anchor=(.692,.043),ncol=3,frameon=False,fontsize=7,columnspacing=1,handlelength=1)

va[0].text(-82,70,'L',size=7);va[0].text(74,70,'R',size=7)
ventral.colorbar(mpl.cm.ScalarMappable(norm,cm),cax=ventral.add_axes([.118,.113,.263,.036]),orientation='horizontal',ticks=np.unique(np.rint(np.linspace(3,ceiling,6)))).ax.tick_params(labelsize=7)
ventral.text(.025,.118,'A–C   Z',weight='bold',size=8)
ventral.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,keys)],loc='lower center',bbox_to_anchor=(.692,.073),ncol=3,frameon=False,fontsize=7,columnspacing=1,handlelength=1)
for ext in ['pdf','png']:ventral.savefig(out/('FP_Ventral_10000_3color.'+ext),dpi=600)
for ext in ['pdf','png']:fig.savefig(out/('FP_Surface_10000_3color.'+ext),dpi=600)
pic=Image.open(out/'FP_Surface_10000_3color.png').convert('RGB')
pic.save(out/'FP_Surface_10000_3color.tif',compression='tiff_lzw',dpi=(600,600))
pic.thumbnail((820,820));pic.save(out/'preview.png')
with open(out/'projection_QC.csv','w',newline='') as stream:
    w=csv.writer(stream);w.writerow(['group','cluster','volume_mm3','sampled','visible_in_render'])
    for name,lab,s,vis in zip(groups+['overlap'],labs,sampled,shown):
        for k in sorted(set(np.unique(lab))-{0}):
            w.writerow([name,k,int((lab==k).sum()*8),k in s,k in vis])
            if k not in vis:print(name,'not visible',k)
print('Separate-depth vertices:',mixed,'Output:',out)



# Coronal slices through all reported peaks, including non-cortical clusters.
import xml.etree.ElementTree as ET
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Ellipse
from textwrap import fill
atlas=nib.load(root/'AAL3/AAL3v1.nii')
lut={int(i.findtext('index')):i.findtext('name') for i in ET.parse(root/'AAL3/AAL3v1.xml').iter('label')}
lut[0]='Unassigned'
bg=datasets.load_mni152_template(resolution=1)
bgdata=bg.get_fdata()
def sample_slice(im,data,y,step):
    X,Z=np.meshgrid(np.arange(-96,97,step),np.arange(-66,91,step))
    ijk=nib.affines.apply_affine(np.linalg.inv(im.affine),np.stack([X,np.full_like(X,y),Z],-1))
    return map_coordinates(data,ijk.transpose(2,0,1),order=0)
titles=['Face perception | Pooled','Dynamic faces','Static faces','Dynamic > static faces | Within-study contrasts','Dynamic > static | ALE subtraction','Static > dynamic | ALE subtraction']
keys=groups+['FP_motion','contrast/dynamic_gt_static','contrast/static_gt_dynamic']
summary=[]
with PdfPages(out/'FP_peak_slices.pdf') as pdf:
 for i,g in enumerate(keys):
    p=src/g
    with open(p/'clusters.csv',encoding='utf-8-sig') as stream: rows=list(csv.DictReader(stream))
    print(g,len(rows),'clusters')
    if not rows:continue
    L=read(p/'cluster_labels.nii.gz')
    Z=read(p/'ale_z.nii.gz') if i<4 else np.abs(read(src/'contrast/z_desc-group1MinusGroup2.nii.gz'))
    assert set(np.unique(L))-{0}=={int(r['cluster']) for r in rows}
    vmax=max(ceiling,int(np.ceil(Z[L>0].max())))
    scale=mpl.colors.Normalize(0 if i>=4 else 3,vmax)
    n=len(audit['samples'][g]) if i<4 else ' vs '.join(str(len(audit['samples']['contrast_'+k])) for k in ['dynamic','static'])
    for start in range(0,len(rows),9):
        page=rows[start:start+9]
        nr=(len(page)+2)//3
        height=2.96*nr+1.62
        fig=plt.figure(figsize=(10,height),facecolor='black')
        fig.text(.035,1-.37/height,titles[i],color='white',weight='bold',size=14)
        fig.text(.96,1-.37/height,f'{n} samples',color='white',ha='right',size=11)
        for j,r in enumerate(page):
            k=int(r['cluster'])
            xyz=[float(r[t]) for t in 'xyz']
            def voxel(im):return tuple(np.rint(nib.affines.apply_affine(np.linalg.inv(im.affine),xyz)).astype(int))
            assert L[voxel(ref)]==k and int((L==k).sum())==int(r['voxels'])
            name=lut.get(int(atlas.dataobj[voxel(atlas)]),'Unassigned')
            tag='ABCMEF'[i]+f'{k:02}'
            summary.append(dict(group=g,ID=tag,AAL3=name,**r))
            x,y,z=xyz
            ax=fig.add_axes([.012+.326*(j%3),1-(.74+2.96*(j//3)+2.44)/height,.32,2.44/height])
            ax.axis('off')
            a=sample_slice(ref,L,y,2)
            v=sample_slice(ref,Z,y,2)
            ax.imshow(sample_slice(bg,bgdata,y,1),origin='lower',extent=(-96.5,96.5,-66.5,90.5),cmap='gray',vmin=0,vmax=1.16)
            ax.imshow(np.ma.masked_where(a==0,v),origin='lower',extent=(-97,97,-67,91),cmap=cm,norm=scale,interpolation='nearest')
            ax.add_patch(Ellipse((x,z),15,15,fill=False,color='white',lw=1.25))
            u=78 if x>=0 else -78
            w=73 if z<44 else -42
            ax.annotate(tag,(x,z),(u,w),ha='center',va='center',color='white',weight='bold',size=10,arrowprops=dict(arrowstyle='-|>',color='white',shrinkB=10,lw=1))
            ax.set(xlim=(98,-98),ylim=(-69,95))
            ax.set_title(name.replace('_',' '),color='white',weight='bold',size=10,pad=2)
            for X,T in [(89,'R'),(-89,'L')]:ax.text(X,8,T,color='white',ha='center',size=8)
            ax.text(.5,-.031,f'MNI ({x:g}, {y:g}, {z:g})',ha='center',transform=ax.transAxes,color='white',size=9)
        bar=fig.colorbar(mpl.cm.ScalarMappable(norm=scale,cmap=cm),cax=fig.add_axes([.35,.49/height,.30,.10/height]),orientation='horizontal')
        bar.ax.tick_params(colors='white',labelsize=8,length=2)
        fig.text(.33,.48/height,'Z' if i<4 else '|Z|',color='white',ha='right',size=9)
        fig.text(.5,.075/height,f"Coronal slices  •  AAL3 peak labels  •  Cluster FWE p < {cfg['alpha']}  •  {cfg['n_iters']:,} permutations",ha='center',color='white',size=8)
        pdf.savefig(fig,facecolor='black')
        fig.savefig(out/f"{g.split('/')[-1]}_peaks_{start//9+1}.png",facecolor='black',dpi=400)
        plt.close(fig)
with open(out/'FP_AAL3_peaks.csv','w',newline='',encoding='utf-8-sig') as stream:
    if summary:
        writer=csv.DictWriter(stream,fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
print('Saved',out)
