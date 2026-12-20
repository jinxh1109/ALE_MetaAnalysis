from pathlib import Path
import numpy as np, nibabel as nib, pandas as pd, xml.etree.ElementTree as ET
from scipy.ndimage import label
from openpyxl.styles import Font, PatternFill,Alignment
from openpyxl.utils import get_column_letter
from nilearn import datasets,image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import json
root=Path(__file__).resolve().parent
if root.name=='scripts': root=root.parent
src=root/'results/BP_10000/formal'
if not (src/'overlap.csv').exists():
 runs=[p.parent for p in src.glob('*/overlap.csv') if (p.parent/'contrast/DONE').exists()]
 if len(runs)!=1: raise ValueError('Select one completed formal directory in src')
 src=runs[0]
out=src/'BP_AAL3';out.mkdir(exist_ok=True)
a=nib.load(root/'AAL3/AAL3v1.nii')
lut={int(i.findtext('index')):i.findtext('name') for i in ET.parse(root/'AAL3/AAL3v1.xml').iter('label')}
lut[0]='Unassigned'
atlas=a.get_fdata().astype(int)
def load(p):
 obj=nib.load(p)
 assert obj.shape==a.shape and np.allclose(obj.affine,a.affine)
 return obj.get_fdata()
groups=['BP_all','BP_dynamic','BP_static']
peaks=[];cover=[];masks=[];maps=[]
def describe(tag,region,xyz):
 pt=tuple(np.rint(nib.affines.apply_affine(np.linalg.inv(a.affine),xyz)).astype(int))
 counts=np.bincount(atlas[region])
 ids=sorted(np.flatnonzero(counts),key=lambda k:-counts[k])
 for k in ids:cover.append([tag,lut[k],counts[k],8*counts[k],counts[k]/region.sum()])
 return [lut[atlas[pt]],lut[ids[0]],counts[ids[0]]/region.sum()]
for prefix,g in zip('ABC',groups):
 labs=load(src/g/'cluster_labels.nii.gz')
 z=load(src/g/'ale_z.nii.gz')
 masks.append(labs>0);maps.append(z)
 df=pd.read_csv(src/g/'clusters.csv')
 assert set(df.cluster)==set(np.unique(labs))-{0}
 for r in df.itertuples():
  xyz=np.array([r.x,r.y,r.z])
  tag=prefix+str(r.cluster).zfill(2)
  region=labs==r.cluster
  pt=tuple(np.rint(nib.affines.apply_affine(np.linalg.inv(a.affine),xyz)).astype(int))
  assert region[pt] and region.sum()==r.voxels and r.volume_mm3==8*r.voxels
  assert np.isclose(z[pt],r.peak_z) and np.isclose(z[region].mean(),r.mean_z)
  peaks.append([tag,g,r.volume_mm3,r.mean_z,*xyz,r.peak_stat,r.peak_z,r.p_cluster_FWE,*describe(tag,region,xyz)])
both=load(src/'overlap.nii.gz')>0
assert np.array_equal(both,masks[1]&masks[2])
labs,n=label(both,np.ones((3,3,3)));over=[]
for r in pd.read_csv(src/'overlap.csv').itertuples():
 reg=labs==r.id;xyz=nib.affines.apply_affine(a.affine,np.argwhere(reg).mean(0))
 assert reg.sum()==r.voxels and np.allclose(xyz,[r.centroid_x,r.centroid_y,r.centroid_z])
 tag='D%02d'%r.id
 over.append([tag,r.voxels,r.mm3,*xyz,*describe(tag,reg,xyz)])
assert len(over)==n
comparisons=[]
assert (src/'contrast/DONE').exists()
for name in ['dynamic_gt_static','static_gt_dynamic']:
 comparisons.append([name,len(pd.read_csv(src/'contrast'/name/'clusters.csv'))])
tables={'单组主峰':(peaks,'编号 组别 体积mm³ Mean_z x y z Peak_ALE Peak_z P_FWE 峰值AAL3 最大覆盖区 最大区比例'),
'描述性交集':(over,'编号 体素数 体积mm³ 质心x 质心y 质心z 质心最近体素AAL3 最大覆盖区 最大区比例'),
'簇内覆盖':(cover,'编号 AAL3 体素数 体积mm³ 占比'),
'差异检验':(comparisons,'比较 显著簇数'),
'说明':([['运行目录',src.name],['图谱','AAL3v1, 2 mm MNI. Unassigned 指未标注体素，比例分母为完整簇。'],['编号','A 总体，B 动态，C 静态，D 描述性交集。数字沿用各自的原始编号。'],['单组','每簇一个 ALE 主峰。Mean_z 是簇内未校正 Z 均值。P_FWE 按簇大小校正。'],['交集','两张显著掩膜相交，26 邻接。质心不是峰值。最大覆盖区包含未标注类别。'],['方法','NiMARE 0.22.1，10,000 次，成簇 p < .001，簇大小 FWE p < .05。']], '字段 内容')}
with pd.ExcelWriter(out/'BP_AAL3_10000.xlsx',engine='openpyxl') as writer:
 for title,(rows,cols) in tables.items():
  df=pd.DataFrame(rows,columns=cols.split())
  df.to_excel(writer,index=False,sheet_name=title)
  sh=writer.sheets[title];sh.freeze_panes='B2';sh.sheet_view.showGridLines=False
  if title!='说明':sh.auto_filter.ref=sh.dimensions
  for j,key in enumerate(df,1):
   sh.column_dimensions[get_column_letter(j)].width=95 if key=='内容' else (31 if 'AAL' in key or key in ['最大覆盖区','比较'] else 16)
   for i in range(1,len(df)+2):
    c=sh.cell(i,j);sh.row_dimensions[i].height=22
    c.font=Font(name='Calibri',size=11,bold=i==1,color='FFFFFF' if i==1 else '123553')
    c.fill=PatternFill('solid',fgColor='124865' if i==1 else ('E8F5F3' if i%2==0 else 'FFFFFF'))
    c.alignment=Alignment(horizontal='left' if isinstance(c.value,str) else 'right',vertical='center')
    if key in ['占比','最大区比例']:c.number_format='0.00%'
    elif key in ['Mean_z','Peak_z','质心x','质心y','质心z']:c.number_format='0.00'
    elif key=='Peak_ALE':c.number_format='0.000000'
    elif key=='P_FWE':c.number_format='0.0000'
print([(r[0],r[-3],r[-2]) for r in peaks+over])
bg=image.resample_to_img(datasets.load_mni152_template(),a).get_fdata()
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8})
fig,axes=plt.subplots(4,6,figsize=(7.2,7.6))
fig.subplots_adjust(.025,.108,.975,.945,wspace=.03,hspace=.4)
cm=mpl.colors.LinearSegmentedColormap.from_list('warm',['#bb1239','#f8490c','#ffdf42'])
colors=['#00bcde','#fa8735','#bd70ff']
cuts=[-22,-2,2,4,28,64]
# Replace the second plane if necessary to cover the frontal peak
for i in range(3):
 lab=load(src/groups[i]/'cluster_labels.nii.gz')
 print(groups[i],'not shown',set(np.unique(lab))-set(np.unique(lab[:,:,[int((k+72)/2) for k in cuts]])))
for i,name in enumerate(['All body perception studies (including mixed)','Dynamic body perception','Static body perception','Dynamic and static map overlap']):
 y=axes[i,0].get_position().y1+.011
 fig.text(.026,y,'ABCD'[i]+'   '+name,weight='bold',size=9)
 for j,k in enumerate(cuts):
  b=axes[i,j];b.axis('off')
  def plane(x):return x[::-1,:,(k+72)//2].T
  b.imshow(plane(bg),origin='lower',cmap='gray',vmin=0,vmax=1.18,interpolation='bicubic')
  if i==3:
   v=plane(masks[1].astype(int)+2*masks[2])
   b.imshow(np.ma.masked_equal(v,0),origin='lower',cmap=mpl.colors.ListedColormap(colors),vmin=1,vmax=3,interpolation='nearest')
  else:
   b.imshow(np.ma.masked_where(~plane(masks[i]),plane(maps[i])),origin='lower',cmap=cm,vmin=3,vmax=10,interpolation='nearest')
  b.set(xlim=(4,86),ylim=(7,103))
  if not j:
   for x,t in [(8,'L'),(82,'R')]:b.text(x,95,t,color='white',ha='center',size=7)
  if not i:fig.text(b.get_position().x0+b.get_position().width/2,.98,f'z = {k} mm',ha='center',size=7)
fig.text(.035,.054,'A–C   Z',weight='bold')
fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(3,10),cm),cax=fig.add_axes([.14,.055,.23,.016]),orientation='horizontal')
fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['Dynamic only','Static only','Overlap'])],loc='lower right',bbox_to_anchor=(.987,.038),ncol=3,frameon=False,fontsize=7,handlelength=1,columnspacing=1)
fig.savefig(out/'BP_maps.pdf',dpi=450)
fig.savefig(out/'BP_maps.png',dpi=450)
