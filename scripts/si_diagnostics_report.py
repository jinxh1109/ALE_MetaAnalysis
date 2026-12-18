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
base=Path(__file__).resolve().parent/'results/SI_10000/formal'
out=base/'SI_diagnostics'
atlas=pd.read_excel(base/'SI_AAL3/SI_AAL3_10000.xlsx',index_col=0)
groups=['SI_all','SI_dynamic','SI_static']
dfs=[pd.read_csv(out/(g+'.csv')) for g in groups]
hmax=max(df.hits.max() for df in dfs)
jmax=np.ceil(max(df.reduction.max() for df in dfs)*20)*5
wb=xl.Workbook();summary=wb.active;summary.title='22簇汇总'
summary.append(['编号','组别','峰值 AAL3','x','y','z','样本总数','有峰样本','有峰比例','簇内峰数','最大降幅','最大影响样本','次大降幅','次大影响样本'])
raw=wb.create_sheet('样本与簇');raw.append(['组别','编号','样本 ID','该样本总峰数','簇内峰数','ALE 平均降幅'])
with PdfPages(out/'SI_Diagnostics.pdf') as pdf:
 for j,(g,df) in enumerate(zip(groups,dfs)):
  keys=df.cluster.unique()
  for r in df.itertuples(index=False):raw.append(list(r))
  for k in keys:
   t=df[df.cluster==k].sort_values('reduction',ascending=False)
   a=atlas.loc[k];nh=int((t.hits>0).sum())
   summary.append([k,g,a['峰值AAL3'],*[int(a[i]) for i in 'xyz'],len(t),nh,nh/len(t),int(t.hits.sum()),t.iloc[0].reduction,t.iloc[0]['sample'],t.iloc[1].reduction,t.iloc[1]['sample']])
   print(k,nh,len(t),t.hits.sum(),round(t.iloc[0].reduction*100,1),t.iloc[0]['sample'])
  cols=len(keys);n=t.shape[0];height=3.45+.214*n
  fig=plt.figure(figsize=(10.5,height))
  fig.text(.035,1-.42/height,['A   All social interactions','B   Dynamic social interactions','C   Static social interactions'][j],weight='bold',fontsize=14,color='#102d45')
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
for r in [('指标','含义'),('分组','A 总体、B 动态、C 静态。总体与两个子组重复使用相同样本，不构成独立验证。'),('有峰样本','至少一个峰值按 NiMARE 0.22.1 规则落在原显著簇内的样本数。每个样本每簇只计一次。'),('簇内峰数','落在簇内的所有峰值数。峰值在簇外时，高斯核仍可影响簇内 ALE。'),('最大降幅','逐样本重拟合，在原簇内逐体素计算 1 − ALE删后 / ALE完整，再取平均，最后取所有样本中的最大值。'),('解释','降幅不是显著性保留率，也不是 BOLD 强度。各样本降幅不要求相加为 100%。无预设稳定性分界值。'),('分析范围','固定原分析的簇大小 FWE 校正掩膜。未重跑置换。无显著差异簇，描述性交集不单独分析。'),('实现','采用 NiMARE FocusCounter 内部计数函数及与 Jackknife 等价的逐样本 ALE 重拟合，直接使用原始簇编号。')]:note.append(r)
for sh in wb:
 sh.sheet_view.showGridLines=False;sh.freeze_panes='B2'
 if sh in (summary,raw):sh.auto_filter.ref=sh.dimensions
 for j in range(1,sh.max_column+1):
  w=([10,16,28,7,7,7,13,13,13,12,14,32,14,32] if sh==summary else [17,10,34,18,14,19] if sh==raw else [20,112] if sh==note else [34]+[12]*10)[j-1]
  sh.column_dimensions[letter(j)].width=w
 for i,row in enumerate(sh.rows,1):
  sh.row_dimensions[i].height=24 if sh==note or i==1 else 18
  for c in row:
   c.font=Font(name='Calibri',size=10,bold=i==1 or c.column==1,color='FFFFFF' if i==1 else '17364D')
   c.fill=PatternFill('solid',fgColor='153D55' if i==1 else ('F0F6F8' if i%2==0 else 'FFFFFF'))
   if (sh==summary and c.column in [9,11,13]) or (sh==raw and c.column==6) or (sh.title.endswith('reduction') and c.column>1):c.number_format='0.00%'
wb.save(out/'SI_Diagnostics.xlsx')
