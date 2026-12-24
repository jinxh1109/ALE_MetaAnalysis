"""Run python scripts/fp_table.py in the project root. Requires nibabel, pandas and python-docx."""
import sys
from pathlib import Path
from openpyxl import load_workbook
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt,Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA,WD_TABLE_ALIGNMENT as TA
import csv,math
import numpy as np,pandas as pd,nibabel as nib,xml.etree.ElementTree as ET,json
root=Path(__file__).resolve().parents[1]
src=root/'results/FP_10000'
out=src/'FP_figures'
audit=json.loads((src/'audit.json').read_text())
assert audit['config']['n_iters']==10000
peaks=pd.read_csv(out/'FP_AAL3_peaks.csv')
over=pd.read_csv(src/'overlap.csv')
atlas=nib.load(root/'AAL3/AAL3v1.nii')
lut={int(i.findtext('index')):i.findtext('name') for i in ET.parse(root/'AAL3/AAL3v1.xml').iter('label')}
def lookup(x):
 return lut.get(int(atlas.dataobj[tuple(np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine),x)).astype(int))]),'Unassigned')
over['AAL3']=[lookup(v) for v in over.iloc[:,3:6].values]
over.to_csv(out/'FP_overlap_centroids.csv',index=False)
names=dict(Temporal_Mid='Middle temporal gyrus',Occipital_Mid='Middle occipital gyrus',Fusiform='Fusiform gyrus',Precentral='Precentral gyrus',Postcentral='Postcentral gyrus',Frontal_Inf_Oper='Inferior frontal gyrus, pars opercularis',SupraMarginal='Supramarginal gyrus')
names.update(Temporal_Sup='Superior temporal gyrus',Hippocampus='Hippocampus',Occipital_Inf='Inferior occipital gyrus',Frontal_Inf_Tri='Inferior frontal gyrus, pars triangularis',Amygdala='Amygdala',Supp_Motor_Area='Supplementary motor area',OFCpost='Posterior orbitofrontal cortex')
def region(k):
 if k=='Unassigned':return k
 name,side=k.rsplit('_',1)
 return side+' '+names.get(name,name.replace('_',' '))
doc=Document();sec=doc.sections[0];sec.page_width=Mm(210);sec.page_height=Mm(297)
sec.left_margin=sec.right_margin=Mm(14);sec.top_margin=sec.bottom_margin=Mm(14)
def run(p,text,size=10.5,bold=False,ital=False):
 r=p.add_run(text);r.font.name='Times New Roman';r.font.size=Pt(size);r.bold=bold;r.italic=ital
def fmt(p,center=False,line=14):
 p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0);p.paragraph_format.line_spacing=Pt(line)
 p.alignment=Align.CENTER if center else Align.LEFT
for page in range(2):
 if page:doc.add_page_break()
 p=doc.add_paragraph();fmt(p,True,19);run(p,'Table 3. ',13,True);run(p,'ALE results for face perception'+(' (continued)' if page else ''),12.5)
 p.paragraph_format.space_after=Pt(5)
 t=doc.add_table(rows=0,cols=7);t.autofit=False;t.alignment=TA.CENTER
 for col,width in zip(t.columns,[14,24,18,16,16,16,78]):col.width=Mm(width)
 def edge(cell,side,w):
  b=OxmlElement('w:tcBorders');e=OxmlElement('w:'+side)
  for attr,val in [('val','single'),('sz',str(w)),('color','111111')]:e.set(qn('w:'+attr),val)
  b.append(e);cell._tc.get_or_add_tcPr().append(b)
 def put(c,s,center=False,b=False,size=10.5,line=17):
  p=c.paragraphs[0];fmt(p,center,line);run(p,s,size,b);c.vertical_alignment=VA.CENTER
 a=t.add_row().cells;b=t.add_row().cells
 for j,title in [(0,'No.'),(1,'Size (mm³)'),(2,'Mean z'),(6,'Anatomical label (AAL3)')]:
  c=a[j].merge(b[j]);put(c,title,True,True,10.5);edge(c,'top',12);edge(b[j],'bottom',7)
 c=a[3].merge(a[5]);put(c,'MNI coordinates (mm)',True,True,10);edge(c,'top',12);edge(c,'bottom',5)
 for i,v in enumerate('xyz',3):put(b[i],v,True,False,10.5);edge(b[i],'bottom',7)
 def head(title):
  r=t.add_row().cells;put(r[0].merge(r[-1]),title,b=True,size=11,line=21)
 def row(vals):
  for j,(c,v) in enumerate(zip(t.add_row().cells,vals)):put(c,v,j<6,size=10.5 if j==6 else 11)
 def co(x,prec):return f'{x:.{prec}f}'.replace('-','−')
 for letter,title,g in ([('A','All faces, pooled dynamic and static','FP_all'),('B','Dynamic faces','FP_dynamic'),('C','Static faces','FP_static')] if not page else [('M','Dynamic > static faces, within-study contrasts','FP_motion')]):
  head(f'{letter}.  {title} ({len(audit["samples"][g])} samples)')
  records=peaks[peaks.group==g]
  assert len(records)==len(pd.read_csv(src/g/'clusters.csv'))
  for r in records.itertuples():
   assert lookup([r.x,r.y,r.z])==r.AAL3
   row([r.ID,f'{r.volume_mm3:,}',f'{r.mean_z:.2f}',*[co(x,0) for x in (r.x,r.y,r.z)],region(r.AAL3)])
 if page:
  head('D.  Spatial overlap of dynamic and static maps (geometric centroids)')
  for r in over.sort_values('mm3',ascending=False).itertuples():
   row([f'D{r.id:02}',f'{r.mm3:,}','—',*[co(x,2) for x in (r.centroid_x,r.centroid_y,r.centroid_z)],region(r.AAL3)])
  head('E.  Between-group ALE subtraction (11 dynamic and 64 static samples)')
  for name,title in [('dynamic_gt_static','Dynamic > static'),('static_gt_dynamic','Static > dynamic')]:
   assert pd.read_csv(src/'contrast'/name/'clusters.csv').empty
   r=t.add_row().cells;left=r[0].merge(r[5]);put(left,title);put(r[6],'No significant clusters')
  for cell in [left,r[6]]:edge(cell,'bottom',12)
 else:
  for cell in t.rows[-1].cells:edge(cell,'bottom',12)
 p=doc.add_paragraph();fmt(p,line=12);p.paragraph_format.space_before=Pt(6)
 run(p,'Note. ',9.5,ital=True)
 run(p,'A–C and M report one peak per cluster. Mean z is the mean uncorrected voxelwise z within the cluster. Labels use AAL3. L = left, R = right. Cluster-forming p < .001, cluster-size FWE p < .05, 10,000 permutations.' if not page else 'M pools direct contrasts reported by individual studies. D labels the nearest voxel to each centroid and has no separate significance test. E excludes the shared sample from both groups. Interpret the small dynamic and motion samples and the subtraction analysis as exploratory.',9.5)
doc.save(out/'FP_Table3_10000.docx')
