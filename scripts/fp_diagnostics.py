"""Run python scripts/fp_diagnostics.py in the repository. NiMARE 0.22.1 only."""
from pathlib import Path
import os,json
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,nibabel as nib
import nimare
from nimare.dataset import Dataset
from nimare.utils import get_template,mm2vox
from nimare.diagnostics import _count_foci_per_cluster
from nimare.meta.cbma.ale import ALE
if nimare.__version__!='0.22.1':raise RuntimeError('Use NiMARE 0.22.1')
base=Path(__file__).resolve().parents[1]/'results/FP_10000'
audit=json.loads((base/'audit.json').read_text(encoding='utf-8-sig'))
assert audit['config']['n_iters']==10000

out=base/'FP_diagnostics';out.mkdir(exist_ok=True)
mask=get_template('ale_2mm',mask='brain')
def fit(ds):
 return ALE(null_method='approximate',n_cores=1).fit(ds).get_map('stat')
def group(g,prefix):
 root=base/g
 source=json.loads((root/'dataset.json').read_text(encoding='utf-8-sig'))
 assert set(source)==set(audit['samples'][g])
 ds=Dataset(source,target='ale_2mm',mask=mask)
 df=pd.read_csv(root/'clusters.csv')
 ids=df.cluster.tolist()
 im=nib.load(root/'cluster_labels.nii.gz')
 labs=im.get_fdata().astype(int)
 original=nib.load(root/'ale_stat.nii.gz')
 full=fit(ds)
 for a in [original,mask,full]:
  if a.shape!=im.shape or not np.allclose(a.affine,im.affine):raise ValueError('Grid mismatch')
 x=full.get_fdata()
 delta=np.abs(x-original.get_fdata()).max()
 print(g,'max deviation',delta,flush=True)
 if delta>1e-6:raise ValueError('Full statistic mismatch')
 assert set(ids)==set(np.unique(labs))-{0} and (x[labs>0]>0).all()
 assert all((labs==r.cluster).sum()==r.voxels for r in df.itertuples())
 assert len(ds.ids)==len(source)
 coords=ds.coordinates
 rows=[]
 for i,e in enumerate(ds.ids):
  sid=e.rsplit('-',1)[0]
  assert sid in source
  xyz=coords.loc[coords.id==e,['x','y','z']]
  hits=_count_foci_per_cluster(labs,ids,mm2vox(xyz,im.affine))
  reduced=fit(ds.slice([u for u in ds.ids if u!=e])).get_fdata()
  for cid,hit in zip(ids,hits):
   roi=labs==cid
   drop=np.mean(1-reduced[roi]/x[roi])
   rows.append([g,prefix+str(cid).zfill(2),sid,len(xyz),int(hit),drop])
  print(i+1,len(ds.ids),sid,flush=True)
 table=pd.DataFrame(rows,columns=['group','cluster','sample','total_foci','hits','reduction'])
 assert len(table)==len(ids)*len(ds.ids) and table.reduction.between(-1e-6,1.000001).all()
 table.to_csv(out/(g+'.csv'),index=False)
if __name__=='__main__':
 import sys
 for g,p in zip(['FP_dynamic','FP_motion','FP_static','FP_all'],'BMCA'):
  if len(sys.argv)==1 or g in sys.argv[1:]:group(g,p)
 if len(sys.argv)>1 and sys.argv[1]!='report':sys.exit(0)

if __name__=="__main__":
 from pathlib import Path
 import pandas as pd,numpy as np,openpyxl as xl
 from openpyxl.styles import Font,PatternFill,Alignment
 from openpyxl.formatting.rule import ColorScaleRule
 from openpyxl.utils import get_column_letter as letter
 import matplotlib as mpl
 mpl.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.backends.backend_pdf import PdfPages
 mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
 import xml.etree.ElementTree as ET
 folder=base.parents[1]/'AAL3'
 img=nib.load(folder/'AAL3v1.nii')
 lut={int(i.findtext('index')):i.findtext('name') for i in ET.parse(folder/'AAL3v1.xml').iter('label')}
 lut[0]='Unassigned'
 items=[]
 for g,prefix in zip(['FP_all','FP_dynamic','FP_static','FP_motion'],'ABCM'):
  for r in pd.read_csv(base/g/'clusters.csv').itertuples():
   xyz=[r.x,r.y,r.z]
   ix=tuple(np.rint(nib.affines.apply_affine(np.linalg.inv(img.affine),xyz)).astype(int))
   items.append([prefix+str(r.cluster).zfill(2),g,lut.get(int(img.dataobj[ix]),'Unassigned'),*xyz])
 atlas=pd.DataFrame(items,columns=['ID','group','AAL3','x','y','z']).set_index('ID')
 groups=['FP_all','FP_dynamic','FP_static','FP_motion']
 dfs=[pd.read_csv(out/(g+'.csv')) for g in groups]
 hmax=max(df.hits.max() for df in dfs)
 jmax=np.ceil(max(df.reduction.max() for df in dfs)*20)*5
 wb=xl.Workbook();summary=wb.active;summary.title='33簇汇总'
 summary.append(['编号','组别','峰值 AAL3','x','y','z','样本总数','有峰样本','有峰比例','簇内峰数','最大降幅','最大影响样本','次大降幅','次大影响样本'])
 raw=wb.create_sheet('样本与簇');raw.append(['组别','编号','样本 ID','该样本总峰数','簇内峰数','ALE 平均降幅'])
 with PdfPages(out/'FP_Diagnostics.pdf') as pdf:
  for j,(g,df) in enumerate(zip(groups,dfs)):
   assert set(df['sample'])==set(audit['samples'][g]) and set(df.cluster)==set(atlas.index[atlas.group==g])
   keys=df.cluster.unique()
   for r in df.itertuples(index=False):raw.append(list(r))
   for k in keys:
    t=df[df.cluster==k].sort_values('reduction',ascending=False)
    a=atlas.loc[k];nh=int((t.hits>0).sum())
    summary.append([k,g,a['AAL3'],*[int(a[i]) for i in 'xyz'],len(t),nh,nh/len(t),int(t.hits.sum()),t.iloc[0].reduction,t.iloc[0]['sample'],t.iloc[1].reduction,t.iloc[1]['sample']])
    print(k,nh,len(t),t.hits.sum(),round(t.iloc[0].reduction*100,1),t.iloc[0]['sample'])
   cols=len(keys);n=t.shape[0];height=3.45+.214*n
   fig=plt.figure(figsize=(13.5,height))
   fig.text(.035,1-.42/height,['A   Face perception | Pooled','B   Dynamic faces','C   Static faces','M   Dynamic > static faces | Within-study contrasts'][j],weight='bold',fontsize=14,color='#102d45')
   fig.text(.035,1-.72/height,f'{n} samples   /   {cols} clusters     •     Column IDs match the ALE peak table',fontsize=9,color='#526775')
   for side,(metric,title,col,maximum) in enumerate([('hits','FocusCounter   /   peaks in cluster','#17796e',hmax),('reduction','Jackknife   /   mean ALE reduction (%)','#873d77',jmax)]):
    mat=df.pivot(index='sample',columns='cluster',values=metric)[keys]
    sheet=wb.create_sheet(g[3:]+'_'+metric);sheet.append(['Sample_ID',*keys])
    for sample,r in mat.iterrows():sheet.append([sample,*r.tolist()])
    sheet.conditional_formatting.add('B2:'+letter(cols+1)+str(n+1),ColorScaleRule(start_type='num',start_value=0,start_color='FFFFFF',end_type='num',end_value=maximum if not side else maximum/100,end_color='83C9C2' if not side else 'D29AC9'))
    values=mat.values*(100 if side else 1)
    x=.245+side*.38
    fig.text(x,1-1.13/height,title,fontsize=9.5,weight='bold',color=col)
    ax=fig.add_axes([x,(height-1.62-n*.214)/height,.344,n*.214/height])
    cmap=mpl.colors.LinearSegmentedColormap.from_list('m',['#f3f6f8',col])
    ax.imshow(values,aspect='auto',cmap=cmap,vmin=0,vmax=maximum,interpolation='nearest')
    ax.set_xticks(range(cols),keys,fontsize=8);ax.xaxis.tick_top()
    ax.set_yticks(range(n),mat.index if not side else ['']*n,fontsize=8)
    ax.tick_params(length=0,pad=4)
    for spine in ax.spines.values():spine.set_visible(False)
    for i,r in enumerate(values):
     for m,v in enumerate(r):
      if (v>=.05 if side else v>0):
       ax.text(m,i,f'{v:.1f}' if side else str(int(v)),ha='center',va='center',fontsize=7.2,color='white' if v>maximum*.57 else '#183444')
    ax.set_xticks(np.arange(cols+1)-.5,minor=True);ax.set_yticks(np.arange(n+1)-.5,minor=True)
    ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',length=0)
    fig.text(x,1.51/height,'Samples with peaks' if not side else 'Largest reduction (%)',fontsize=8,color=col)
    for m,v in enumerate(values.T):
     fig.text(x+.344*(m+.5)/cols,1.27/height,f'{max(v):.1f}' if side else str(sum(v>0)),ha='center',weight='bold',fontsize=8)
   fig.text(.035,.77/height,'Blank cells indicate zero peaks (left) or a reduction below 0.05% (right). Darker cells represent larger values.',fontsize=8)
   fig.text(.035,.52/height,'Jackknife values are averaged over the original cluster after omitting one sample. They do not measure retention of statistical significance.',fontsize=8)
   pdf.savefig(fig);fig.savefig(out/(g+'_heatmap.png'),dpi=300);plt.close(fig)
 note=wb.create_sheet('读表说明')
 for r in [('指标','含义'),('分组','A 总体、B 动态、C 静态、M 研究内动态大于静态。总体与两个子组重复使用相同样本，不构成独立验证。'),('有峰样本','至少一个峰值按 NiMARE 0.22.1 规则落在原显著簇内的样本数。每个样本每簇只计一次。'),('簇内峰数','落在簇内的所有峰值数。峰值在簇外时，高斯核仍可影响簇内 ALE。'),('最大降幅','逐样本重拟合，在原簇内逐体素计算 1 − ALE删后 / ALE完整，再取平均，最后取所有样本中的最大值。'),('解释','降幅不是显著性保留率，也不是 BOLD 强度。各样本降幅不要求相加为 100%。无预设稳定性分界值。'),('分析范围','固定原分析的簇大小 FWE 校正掩膜。未重跑置换。无显著差异簇，描述性交集不单独分析。'),('实现','采用 NiMARE FocusCounter 内部计数函数及与 Jackknife 等价的逐样本 ALE 重拟合，直接使用原始簇编号。')]:note.append(r)
 for sh in wb:
  sh.sheet_view.showGridLines=False;sh.freeze_panes='B2'
  if sh in (summary,raw):sh.auto_filter.ref=sh.dimensions
  for j in range(1,sh.max_column+1):
   w=([10,16,28,7,7,7,13,13,13,12,14,32,14,32] if sh==summary else [17,10,34,18,14,19] if sh==raw else [20,112] if sh==note else [34]+[12]*12)[j-1]
   sh.column_dimensions[letter(j)].width=w
  for i,row in enumerate(sh.rows,1):
   sh.row_dimensions[i].height=24 if sh==note or i==1 else 18
   for c in row:
    c.font=Font(name='Calibri',size=10,bold=i==1 or c.column==1,color='FFFFFF' if i==1 else '17364D')
    c.fill=PatternFill('solid',fgColor='153D55' if i==1 else ('F0F6F8' if i%2==0 else 'FFFFFF'))
    if (sh==summary and c.column in [9,11,13]) or (sh==raw and c.column==6) or (sh.title.endswith('reduction') and c.column>1):c.number_format='0.00%'
 wb.save(out/'FP_Diagnostics.xlsx')
 fig,ax=plt.subplots(figsize=(11,13))
 fig.subplots_adjust(.035,.025,.97,.975)
 ax.axis('off');ax.set_xlim(0,100);ax.set_ylim(0,44)
 def txt(x,y,s,sz=9,c='#13354a',bold=False):
  ax.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',va='center')
 txt(0,43.2,'Face perception   /   Single-sample influence',17,bold=True)
 txt(0,42.25,'Each row represents one significant cluster. IDs match Table 3.',10)
 for x,t in [(0,'ID'),(5,'Peak (AAL3)'),(29,'Samples with peaks'),(53,'Max. ALE decrease'),(77,'Omitted sample')]:txt(x,41.15,t,10,bold=True)
 y=40
 for g,title in zip(groups,['A   Pooled faces','B   Dynamic faces','C   Static faces','M   Dynamic > static faces  /  direct contrasts']):
  ax.axhspan(y-.49,y+.49,color='#e9f1f5');txt(.4,y,title,10,bold=True);y-=1
  for r in list(summary.values)[1:]:
   if r[1]!=g:continue
   txt(0,y,r[0],9,bold=True);txt(5,y,r[2],9)
   for x,v,col,lab in [(29,r[8],'#14776f',f'{r[7]}/{r[6]}'),(53,r[10],'#893971',f'{r[10]:.1%}')]:
    ax.barh(y,15,left=x,height=.4,color='#eff2f4');ax.barh(y,15*v,left=x,height=.4,color=col)
    txt(x+16,y,lab,9,col,True)
   txt(77,y,r[11],8);y-=1
  y-=.18
 txt(0,.95,'Both bars use a 0–100% scale. The maximum is the largest mean voxelwise ALE reduction after leaving out one sample.',9)
 txt(0,.27,'Cluster masks were held fixed. Significance was not retested after each omission.',9)
 for ext in ['pdf','png']:fig.savefig(out/('FP_Influence.'+ext),dpi=230)
