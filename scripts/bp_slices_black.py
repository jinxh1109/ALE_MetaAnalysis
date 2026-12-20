"""BP slice montage. Run python scripts/bp_slices_black.py from the project."""
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import nilearn
def load_mni152_template():
 t=nib.load(next((Path(nilearn.__file__).parent/"datasets/data").glob("mni_icbm152_t1*.nii.gz")))
 a=t.get_fdata()
 return nib.Nifti1Image(a/a.max(),t.affine)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
main=Path(__file__).resolve().parents[1]/'results/BP_10000/formal'
base=next(p for p in [main/'6f14777dee9b',main] if (p/'BP_all/ale_z.nii.gz').exists())
out=base/'BP_slices_black';out.mkdir(exist_ok=True)
bg=load_mni152_template()
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(12,10.6))
from matplotlib.patches import Rectangle,Ellipse
ink='white'
fig.set_facecolor('black')
mpl.rcParams.update({'text.color':'white','xtick.color':'white','ytick.color':'white','axes.edgecolor':'white'})
cm=mpl.colors.LinearSegmentedColormap.from_list('Z',['#fff6a9','#ffbe54','#ff702e','#da1b22','#940025'])
norm=mpl.colors.Normalize(3,10)
plans=[
[('y',-68,[(7,'MOG',-72,64),(1,'MTG',72,64)]),('y',-50,[(5,'FG',-77,-48),(2,'FG',77,-48)]),('y',8,[(6,'IFGop',-75,76),(3,'PreCG',76,76)]),('y',-44,[(4,'PoCG',75,80)])],
[('y',-68,[(4,'MOG',-72,64),(1,'MTG',72,64)]),('y',-48,[(2,'FG',77,-48)]),('x',-40,[(3,'FG',-88,-48)]),('x',-60,[(5,'SMG',-92,70)])],
[('y',-74,[(4,'MOG',-72,64)]),('y',-66,[(1,'MTG',72,64)]),('y',-48,[(2,'FG',77,-48)]),('y',-44,[(3,'PoCG',75,80)])]]
rows=[]
for i,(g,title) in enumerate(zip(['all','dynamic','static'],['All stimuli, including mixed formats','Dynamic stimuli','Static stimuli'])):
 p=base/('BP_'+g)
 lab=nib.load(p/'cluster_labels.nii.gz');z=nib.load(p/'ale_z.nii.gz')
 assert lab.shape==z.shape and np.allclose(lab.affine,z.affine)
 L=lab.get_fdata();Z=z.get_fdata()
 df=pd.read_csv(p/'clusters.csv').set_index('cluster')
 assert set(df.index)=={k for _,_,ls in plans[i] for k,*_ in ls}
 top=.975-i*.293
 fig.add_artist(Rectangle((.012,top-.284),.976,.290,transform=fig.transFigure,fill=False,ec='white',lw=1))
 fig.text(.035,top,'ABC'[i]+'    '+title,fontsize=15,weight='bold',color=ink,va='top')
 fig.text(.96,top-.003,f'{[43,22,19][i]} samples',ha='right',va='top',color='white',fontsize=11)
 for j,(axis,val,labels) in enumerate(plans[i]):
  ax=fig.add_axes([.015+j*.244,top-.263,.238,.231])
  ycut=axis=='y'
  lo,hi=(-100,100) if ycut else (-120,80)
  def sample(im,arr,step):
   h,v=np.meshgrid(np.arange(lo,hi+1,step),np.arange(-60,91,step))
   c=np.full_like(h,val)
   pts=np.stack([h,c,v] if ycut else [c,h,v],-1)
   vox=nib.affines.apply_affine(np.linalg.inv(im.affine),pts)
   return map_coordinates(arr,vox.transpose(2,0,1),order=0),h,v
  b,_,_=sample(bg,bg.get_fdata(),1)
  a,h,v=sample(lab,L,2);s,_,_=sample(z,Z,2)
  ax.imshow(np.ma.masked_less(b,.07),cmap='gray',origin='lower',extent=[lo-.5,hi+.5,-60.5,90.5],vmin=0,vmax=1.25,interpolation='bilinear')
  ax.imshow(np.ma.masked_where(a==0,s),origin='lower',extent=[lo-1,hi+1,-61,91],norm=norm,cmap=cm,interpolation='nearest')
  for k,name,u,w in labels:
   assert (a==k).any()
   q=np.unravel_index(np.argmax(np.where(a==k,s,-np.inf)),s.shape)
   x,y=h[q],v[q]
   xyz=[x,val,y] if ycut else [val,x,y]
   rows.append(['ABC'[i]+f'{k:02}',name,*xyz,s[q],*df.loc[k,['x','y','z']]])
   from scipy.ndimage import label
   cc,_=label(a==k)
   sel=cc==cc[q]
   pts=np.column_stack([h[sel],v[sel]])
   mid=(pts.min(0)+pts.max(0))/2
   radii=np.ptp(pts,axis=0)/2+4
   radii*=max(1,np.linalg.norm((pts-mid)/radii,axis=1).max()+.13)
   ax.add_patch(Ellipse(mid,*2*radii,fill=False,edgecolor='white',lw=1.25))
   d=np.array([u,w])-mid
   end=mid+d/np.linalg.norm(d/radii)
   ax.annotate(name,end,(u,w),ha='center',va='center',fontsize=11,weight='bold',color=ink,arrowprops=dict(arrowstyle='-|>',lw=1.25,color=ink,shrinkB=1))
  if ycut:
   for X,T in [(-88,'L'),(88,'R')]:ax.text(X,5,T,ha='center',fontsize=9,color='white')
  ax.set(xlim=(hi,lo) if ycut else (lo,hi),ylim=(-62,92));ax.axis('off')
  ax.text(.5,-.01,f'{axis} = {val}'.replace('-','−'),transform=ax.transAxes,ha='center',va='top',fontsize=11,color=ink)
cb=fig.colorbar(mpl.cm.ScalarMappable(norm,cm),cax=fig.add_axes([.305,.052,.39,.015]),orientation='horizontal')
cb.outline.set_visible(False);cb.ax.tick_params(length=2,labelsize=9)
fig.text(.285,.055,'Z',weight='bold',ha='right',color=ink,fontsize=12)
fig.text(.5,.009,'Radiological convention     •     MNI coordinates (mm)     •     Cluster-level FWE p < 0.05     •     10,000 permutations',ha='center',color='white',fontsize=10)
pd.DataFrame(rows,columns='ID Label slice_x slice_y slice_z Z peak_x peak_y peak_z'.split()).to_csv(out/'BP_slice_labels.csv',index=False)
for ext in ['png','pdf']:fig.savefig(out/('BP_slices_black.'+ext),dpi=400)
