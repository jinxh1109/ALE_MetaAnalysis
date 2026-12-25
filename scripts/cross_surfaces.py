"""python scripts/cross_surfaces.py | use original cluster labels, no subtraction."""
from pathlib import Path
import csv,json
import numpy as np,nibabel as nib
from nilearn import datasets
from scipy.ndimage import map_coordinates
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
root=Path(__file__).resolve().parents[1]/'results'
out=root/'Cross_10000'/'surfaces'
out.mkdir(exist_ok=True,parents=True)
keys=['all','dynamic','static']
names=['','SI only','BP only','SI ∩ BP only','FP only','SI ∩ FP only','BP ∩ FP only','SI ∩ BP ∩ FP']
colors=['white','#e33150','#2075ce','#9245cc','#f7d330','#f58220','#009875','#121328']
pal=np.round(np.array([mpl.colors.to_rgb(c) for c in colors])*255).astype('uint8')
ref=None
maps=[];rows=[]
for t in keys:
 masks=[]
 for g in ['SI','BP','FP']:
  folder=root/(g+'_10000')
  cfg=json.loads((folder/'audit.json').read_text(encoding='utf-8-sig'))['config']
  assert cfg['n_iters']==10000 and cfg['alpha']==.05 and cfg['voxel_threshold']==.001
  im=nib.load(folder/(g+'_'+t)/'cluster_labels.nii.gz')
  if ref is None:ref=im
  assert im.shape==ref.shape and np.allclose(im.affine,ref.affine) and np.allclose(im.header.get_zooms(),2)
  masks.append(im.get_fdata()>0)
 code=sum((1<<j)*m.astype('uint8') for j,m in enumerate(masks))
 maps.append(code)
 for num,arr in [(7,code),(4,np.where(np.isin(code,[1,2,4,7]),code,0))]:
  nib.save(nib.Nifti1Image(arr.astype('uint8'),ref.affine),out/f'{t}_{num}color.nii.gz')
 for k in [1,2,4,3,5,6,7]:
  n=int((code==k).sum())
  rows.append([t,k,names[k],n,n*8,k in (1,2,4,7)])
with open(out/'Cross_volumes.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['condition','code','category','voxels','mm3','in_4color']);w.writerows(rows)
fs=datasets.fetch_surf_fsaverage('fsaverage5')
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','text.color':'#182638'})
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

figs={}
for num,order in [(4,[1,2,4,7]),(7,[1,2,4,3,5,6,7])]:
 fig,axes=plt.subplots(3,5,figsize=(12.8,8.15),gridspec_kw={'width_ratios':[1,1,1,1,.65]})
 figs[num]=(fig,axes,order)
 fig.subplots_adjust(.014,.108,.986,.93,wspace=.012,hspace=.27)
 for ax in axes.flat:ax.axis('off')
 for ax,ttl in zip(axes[0],['Left lateral','Right lateral','Left medial','Right medial','Ventral']):
  fig.text((ax.get_position().x0+ax.get_position().x1)/2,.967,ttl,ha='center',fontsize=12)
 for i,title in enumerate(['All stimuli','Dynamic stimuli','Static stimuli']):
  fig.text(.024,axes[i,0].get_position().y1+.006,'ABC'[i]+'    '+title,fontsize=13,weight='bold')
  ax=axes[i,4];ax.set(xlim=(-87,87),ylim=(-115,95));ax.set_aspect('equal')
  ax.text(-84,79,'L',size=9);ax.text(75,79,'R',size=9)
 fig.legend(handles=[Patch(fc=colors[k],label=names[k]) for k in order],ncol=num,loc='lower center',bbox_to_anchor=(.5,.037),frameon=False,handlelength=1.2,handletextpad=.45,columnspacing=1.45,fontsize=11)
 fig.text(.5,.018,'Descriptive overlap of cluster-FWE maps   •   '+('Regions shared by exactly two domains are hidden' if num==4 else 'Pairwise categories exclude the three-domain intersection'),ha='center',size=9,color='#42596a')
qc=[]
for j,h in enumerate(['left','right']):
 def surf(key):return nib.load(fs[key+'_'+h]).agg_data()
 v,f=surf('infl');v=v.astype(float);sulc=surf('sulc')
 white,pial=surf('white')[0],surf('pial')[0]
 points=np.array([white*(1-q)+pial*q for q in np.linspace(0,1,11)])
 ijk=nib.affines.apply_affine(np.linalg.inv(ref.affine),points).transpose(2,0,1)
 marks=[]
 for t,code in zip(keys,maps):
  # Choose a real voxel, most domains first, then closest to middle depth.
  sampled=map_coordinates(code,ijk,order=0)[[5,6,4,7,3,8,2,9,1,10,0]]
  score=np.array([0,1,1,2,1,2,2,3])[sampled]
  m=sampled[score.argmax(0),np.arange(len(v))]
  assert np.array_equal(m==7,(sampled==7).any(0))
  marks.append(m)
 for col,sg in [(j,2*j-1),(j+2,1-2*j),(4,1)]:
  mesh=np.column_stack([-pial[:,2],-pial[:,1]-10,pial[:,0]]).astype(float) if col==4 else v
  pix,gray=raster(mesh,f,sg)
  valid=pix>=0
  raw=np.full((*pix.shape,4),255,dtype=np.uint8)
  raw[valid,:3]=(np.clip(gray[valid,None],0,1)*255).astype(np.uint8)
  if col==4: raw[~valid,3]=0
  for i,m in enumerate(marks):
   k=np.where(valid,m[pix],0)
   qc.append([keys[i],h,['lateral','lateral','medial','medial','ventral'][col],int((m==7).sum()),len(np.unique(pix[k==7]))])
   for num,(fig,axes,order) in figs.items():
    img=raw.copy();hit=np.isin(k,order);img[hit,:3]=pal[k[hit]]
    if col==4:axes[i,col].imshow(np.rot90(img,-1),extent=(-78,78,-122,102),interpolation='antialiased')
    else:axes[i,col].imshow(img,interpolation='antialiased')
with open(out/'projection_QC.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['condition','hemisphere','view','triple_vertices','visible_triple_vertices']);w.writerows(qc)
for num,(fig,axes,order) in figs.items():
 stem=out/f'Cross_{num}color'
 for ext in ['png','pdf']:fig.savefig(stem.with_suffix('.'+ext),dpi=400)
 pic=Image.open(stem.with_suffix('.png')).convert('RGB')
 pic.thumbnail((1080,800));pic.save(out/f'preview_{num}.png')
 print(stem)
