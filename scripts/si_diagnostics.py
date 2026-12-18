"""Run python si_diagnostics.py in the repository. NiMARE 0.22.1 only."""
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
base=Path(__file__).resolve().parent/'results/SI_10000/formal'
out=base/'SI_diagnostics';out.mkdir(exist_ok=True)
mask=get_template('ale_2mm',mask='brain')
def fit(ds):
 return ALE(null_method='approximate',n_cores=1).fit(ds).get_map('stat')
def group(g,prefix):
 root=base/g
 source=json.loads((root/'dataset.json').read_text(encoding='utf-8-sig'))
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
 for g,p in zip(['SI_dynamic','SI_static','SI_all'],'BCA'):group(g,p)
