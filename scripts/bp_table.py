"""Run python scripts/bp_table.py in the project root. Requires openpyxl and python-docx."""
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
root=Path(__file__).resolve().parents[1]
base=root/'results/BP_10000/formal'
if len(sys.argv)>1:
 src=Path(sys.argv[1])
else:
 options=[p/'BP_AAL3/BP_AAL3_10000.xlsx' for p in [base,*base.glob('*/')]]
 files=[p for p in options if p.exists()]
 if len(files)!=1:raise SystemExit('Run bp_locate.py first or specify the path to one BP_AAL3_10000.xlsx')
 src=files[0]
book=load_workbook(src,data_only=True)
peaks,over,cover,tests=[list(s.values)[1:] for s in book.worksheets[:4]]
if len(peaks)!=16 or len(over)!=4 or dict(tests)!={'dynamic_gt_static':0,'static_gt_dynamic':0}:
 raise ValueError('Results changed. Review the BP table template.')
def read(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
formal=src.parent.parent
for code,g in zip('ABC',['BP_all','BP_dynamic','BP_static']):
 data=read(formal/g/'clusters.csv')
 rows={r[0]:r for r in peaks if r[1]==g}
 if len(rows)!=len(data):raise ValueError(g)
 for x in data:
  r=rows[code+x['cluster'].zfill(2)]
  if not all(math.isclose(float(x[k]),y,abs_tol=1e-6) for k,y in zip(['volume_mm3','mean_z','x','y','z'],r[2:7])):raise ValueError(r)
for x in read(formal/'overlap.csv'):
 r={r[0]:r for r in over}['D'+x['id'].zfill(2)]
 if not all(math.isclose(float(x[k]),y,abs_tol=1e-6) for k,y in zip(['voxels','mm3','centroid_x','centroid_y','centroid_z'],r[1:6])):raise ValueError(r)
for k,v in tests:
 if len(read(formal/'contrast'/k/'clusters.csv'))!=v:raise ValueError(k)
names=dict(Temporal_Mid='Middle temporal gyrus',Occipital_Mid='Middle occipital gyrus',Fusiform='Fusiform gyrus',Precentral='Precentral gyrus',Postcentral='Postcentral gyrus',Frontal_Inf_Oper='Inferior frontal gyrus, pars opercularis',SupraMarginal='Supramarginal gyrus')
def region(k):
 name,side=k.rsplit('_',1)
 return side+' '+names[name]
doc=Document();sec=doc.sections[0];sec.page_width=Mm(210);sec.page_height=Mm(297)
sec.left_margin=sec.right_margin=Mm(14);sec.top_margin=sec.bottom_margin=Mm(14)
def run(p,text,size=10.5,bold=False,ital=False):
 r=p.add_run(text);r.font.name='Times New Roman';r.font.size=Pt(size);r.bold=bold;r.italic=ital
def fmt(p,center=False,line=14):
 p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0);p.paragraph_format.line_spacing=Pt(line)
 p.alignment=Align.CENTER if center else Align.LEFT
p=doc.add_paragraph();fmt(p,True,19);run(p,'Table 2. ',13,True);run(p,'ALE results for biological motion and body perception',12.5)
p.paragraph_format.space_after=Pt(5)
t=doc.add_table(rows=0,cols=7);t.autofit=False;t.alignment=TA.CENTER
for col,width in zip(t.columns,[14,24,18,16,16,16,78]):col.width=Mm(width)
def edge(cell,side,w):
 b=OxmlElement('w:tcBorders');e=OxmlElement('w:'+side)
 for attr,val in [('val','single'),('sz',str(w)),('color','111111')]:e.set(qn('w:'+attr),val)
 b.append(e);cell._tc.get_or_add_tcPr().append(b)
def put(c,s,center=False,b=False,size=10.5,line=18.5):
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
for letter,title in zip('ABC',['All stimuli, including mixed formats (43 samples)','Dynamic stimuli (22 samples)','Static stimuli (19 samples)']):
 head(letter+'.  '+title+'  —  ALE peaks')
 for r in peaks:
  if r[0][0]==letter:row([r[0],f'{r[2]:,}',f'{r[3]:.2f}',*[co(x,0) for x in r[4:7]],region(r[10])])
head('D.  Spatial overlap of dynamic and static maps  —  centroids')
for r in sorted(over,key=lambda x:-x[1]):row([r[0],f'{r[2]:,}','—',*[co(x,2) for x in r[3:6]],region(r[6])])
head('E.  Dynamic versus static contrasts')
for k in ('Dynamic > static','Static > dynamic'):
 r=t.add_row().cells;left=r[0].merge(r[5]);put(left,k);put(r[6],'No significant clusters')
for cell in [left,r[6]]:edge(cell,'bottom',12)
p=doc.add_paragraph();fmt(p,line=12);p.paragraph_format.space_before=Pt(5)
run(p,'Note. ',9.5,ital=True)
run(p,'A–C report one ALE peak per cluster. Mean z is the average uncorrected voxelwise z score within each significant cluster. D reports geometric centroids of overlapping regions, labeled at the nearest voxel. Overlap is descriptive and has no separate z statistic. E reports both directions of a two-sided subtraction test.',9.5)
p=doc.add_paragraph();fmt(p,line=12);p.paragraph_format.space_before=Pt(3)
run(p,'Analyses used 10,000 iterations, a cluster-forming threshold of p < .001 and cluster-size FWE correction at p < .05. AAL3 = Automated Anatomical Labeling 3. L = left, R = right. Mixed samples were included in A only.',9.5)
doc.save(src.parent/'BP_Table2_10000.docx')

print(src.parent/'BP_Table2_10000.docx')
