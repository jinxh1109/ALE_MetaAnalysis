from pathlib import Path
import xml.etree.ElementTree as ET
import nibabel as nib,numpy as np,csv
from scipy.ndimage import label
from docx import Document
from docx.shared import Pt,Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
root=Path(__file__).resolve().parents[1]
out=root/'results/Cross_10000'
atlas=nib.load(root/'AAL3/AAL3v1.nii')
lut={int(i.findtext('index')):i.findtext('name') for i in ET.parse(root/'AAL3/AAL3v1.xml').iter('label')}
doc=Document()
s=doc.sections[0]
s.left_margin=s.right_margin=Inches(.7)
s.top_margin=s.bottom_margin=Inches(.72)
style=doc.styles['Normal']
style.font.name='Times New Roman'
style.font.size=Pt(11)
style.paragraph_format.space_after=Pt(4)
style.paragraph_format.line_spacing=1.12
data=[]
def line(row,edge):
 for cell in row.cells:
  border=OxmlElement('w:tcBorders')
  b=OxmlElement('w:'+edge)
  b.set(qn('w:val'),'single')
  b.set(qn('w:sz'),'9')
  border.append(b)
  cell._tc.get_or_add_tcPr().append(border)
for j,group in enumerate(['SI_BP','SI_BP_FP']):
 if j:doc.add_page_break()
 doc.add_paragraph().add_run('Table '+str(j+1)+'. Spatial overlap of '+group.replace('_',' ∩ ')+' across stimulus conditions').bold=True
 table=doc.add_table(rows=0,cols=7)
 table.autofit=False
 for col,w in zip(table.columns,[.48,.68,.94,.65,.65,.65,2.9]):col.width=Inches(w)
 def add(values):
  row=table.add_row()
  for i,(cell,val) in enumerate(zip(row.cells,values)):
   p=cell.paragraphs[0];p.alignment=int(i<6);p.add_run(str(val))
  return row
 r=add(['ID','Voxels','mm³','x','y','z','AAL3 at centroid'])
 line(r,'top');line(r,'bottom')
 for t in ['all','dynamic','static']:
  im=nib.load(out/'cluster_overlap'/f'{t}_{group}.nii.gz')
  mask=im.get_fdata()>0
  assert np.allclose(im.header.get_zooms(),2)
  src=[]
  for g in group.split('_'):
   a=nib.load(root/'results'/f'{g}_10000'/f'{g}_{t}'/'cluster_labels.nii.gz')
   assert np.allclose(a.affine,im.affine)
   src.append(a.get_fdata()>0)
  assert np.array_equal(mask,np.logical_and.reduce(src))
  labs,n=label(mask,np.ones((3,3,3)))
  print(group,t,mask.sum(),n)
  r=table.add_row();r.cells[0].merge(r.cells[-1]).paragraphs[0].add_run(f'{t.capitalize()} stimuli   ({mask.sum():,} voxels)').bold=True
  for k in sorted(range(1,n+1),key=lambda i:-(labs==i).sum()):
   v=np.argwhere(labs==k)
   xyz=nib.affines.apply_affine(im.affine,v.mean(0))
   idx=np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine),xyz)).astype(int)
   name=lut.get(int(atlas.dataobj[tuple(idx)]),'Unassigned')
   vals=[k,len(v),8*len(v),*[f'{x:.1f}' for x in xyz],name]
   data.append([group,t,*vals]);add(vals)
 line(table.rows[-1],'bottom')
 doc.add_paragraph('Note. Coordinates are geometric centroids in MNI space (mm), not statistical peaks. The AAL3 label refers to the nearest atlas voxel at the centroid and may not represent the entire component. IDs are local to each condition. All 26-connected components are shown, including isolated voxels.')
 doc.add_paragraph('Each input ALE map used a cluster-forming threshold of p < .001 and cluster FWE p < .05 (10,000 permutations). Intersections describe spatial overlap without a separate conjunction test. SI ∩ BP includes voxels also present in FP.')
 doc.add_paragraph('SI = social interaction. BP = biological motion and body perception. FP = face perception.')
doc.save(out/'Shared_AAL3.docx')
with open(out/'Shared_AAL3.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('domains condition id voxels mm3 centroid_x centroid_y centroid_z AAL3'.split());w.writerows(data)
