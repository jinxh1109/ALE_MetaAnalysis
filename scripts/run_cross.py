"""Run from project root: python scripts/run_cross.py overlap|test|all|dynamic|static"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,itertools,argparse,hashlib,xml.etree.ElementTree as ET
import numpy as np,pandas as pd,nibabel as nib
from scipy.ndimage import label
root=Path(__file__).resolve().parents[1]
domains=['SI','BP','FP']
strata=['all','dynamic','static']
atlas=nib.load(root/'AAL3/AAL3v1.nii')
lut={int(i.findtext('index')):i.findtext('name') for i in ET.parse(root/'AAL3/AAL3v1.xml').iter('label')}
lut[0]='Unassigned'
def region(x):
 return lut.get(int(atlas.dataobj[tuple(np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine),x)).astype(int))]),'Unassigned')
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,m):nib.save(nib.Nifti1Image(m.astype('uint8'),ref.affine),p)
def put(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def csv(p,d):d.to_csv(p,index=False,encoding='utf-8-sig')
def read(g,t):
 global ref
 folder=root/'results'/(g+'_10000')
 a=load(folder/'audit.json');c=a['config']
 assert c['n_iters']==10000 and c['voxel_threshold']==.001 and c['alpha']==.05
 name=g+'_'+t;p=folder/name
 data=load(p/'dataset.json')
 assert set(data)==set(a['samples'][name])
 x=[]
 for f in ['cluster_labels','ale_logp_level-voxel_corr-FWE_method-montecarlo']:
  im=nib.load(p/(f+'.nii.gz'))
  if ref is None:ref=im
  assert im.shape==ref.shape and np.allclose(im.affine,ref.affine) and np.allclose(im.header.get_zooms(),2)
  x.append(im.get_fdata())
 return data,x[0]>0,x[1]>-np.log10(.05/9)
def diff(a,b,x,y,p,test):
 import nimare
 from nimare.dataset import Dataset
 from nimare.utils import get_template
 from nimare.meta.cbma.ale import ALESubtraction
 from nimare.correct import FWECorrector
 assert nimare.__version__=='0.22.1' and not set(x)&set(y)
 mask=get_template('ale_2mm',mask='brain')
 assert np.allclose(mask.affine,ref.affine) and mask.shape==ref.shape
 kw=dict(n_iters=32 if test else 10000,n_cores=1 if test else 4)
 info=dict(**kw,seed=20261203,threshold=.001,alpha=.05/9,group1=a,group2=b,inputs=hashlib.sha256(json.dumps([x,y],sort_keys=True).encode()).hexdigest())
 p.mkdir(exist_ok=True,parents=True)
 if (p/'DONE.json').exists() and load(p/'DONE.json')==info:return
 (p/'DONE.json').unlink(missing_ok=True)
 def ds(v):return Dataset(v,target='ale_2mm',mask=mask)
 model=ALESubtraction(**kw,random_state=info['seed'],voxel_thresh=.001,vfwe_only=False)
 r=model.fit(ds(x),ds(y))
 c=FWECorrector(method='montecarlo',voxel_thresh=.001,vfwe_only=False,**kw).transform(r)
 c.save_maps(output_dir=str(p))
 key=next(k for k in c.maps if k.startswith('logp_desc-group1MinusGroup2Size_level-cluster_corr-FWE'))
 prob=10.**(-c.get_map(key).get_fdata())
 stat=r.get_map('stat_desc-group1MinusGroup2').get_fdata()
 for first,second,sign in [(a,b,1),(b,a,-1)]:
  name=first+'_gt_'+second
  keep=(prob<info['alpha'])&(sign*stat>0)&(mask.get_fdata()>0)
  save(p/(name+'.nii.gz'),keep)
  labs,n=label(keep);rows=[]
  for k in range(1,n+1):
   v=labs==k;pt=np.argwhere(v)[np.argmax(abs(stat[v]))];xyz=nib.affines.apply_affine(ref.affine,pt)
   rows.append([k,int(v.sum()*8),*xyz,region(xyz),stat[tuple(pt)],prob[tuple(pt)]])
  csv(p/(name+'.csv'),pd.DataFrame(rows,columns='id mm3 x y z AAL3 signed_ALE_difference p_cluster_FWE'.split()))
  print(name,n,flush=True)
 put(p/'DONE.json',info)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('stage',choices=['overlap','test',*strata,'full'],default='overlap',nargs='?')
 ap.add_argument('--pair',choices=['SI_BP','SI_FP','BP_FP'])
 ap.add_argument('--same-paper',action='store_true',help='Sensitivity: omit all samples from matching Study_IDs in both groups')
 args=ap.parse_args()
 ref=None;out=root/'results/Cross_10000';out.mkdir(exist_ok=True,parents=True)
 prep=root/'data/Cross';prep.mkdir(exist_ok=True,parents=True)
 summary=[];parts=[];pairs=[];jobs=[]
 for t in strata:
  d={g:read(g,t) for g in domains}
  for group in [*itertools.combinations(domains,2),tuple(domains)]:
   tag='_'.join(group)
   if len(group)==2:
    a,b=group;x,y=[d[g][0] for g in group]
    paper=lambda s:s.rsplit('_S',1)[0]
    common=set(x)&set(y);papers=set(map(paper,x))&set(map(paper,y))
    def subset(u):return {k:v for k,v in u.items() if k not in common and not(args.same_paper and paper(k) in papers)}
    u,v=subset(x),subset(y)
    pairs.append([t,tag,len(x),len(y),len(u),len(v),'; '.join(sorted(common)),'; '.join(sorted(papers)),'; '.join(sorted(set(x)-set(u))),'; '.join(sorted(set(y)-set(v)))])
    if (args.stage in (t,'full') or (args.stage=='test' and t=='all')) and (not args.pair or args.pair==tag):jobs.append((t,tag,a,b,u,v))
   row=[t,tag]
   for idx,kind in [(1,'cluster_overlap'),(2,'voxel_FWE_joint')]:
    m=np.logical_and.reduce([d[g][idx] for g in group])
    p=out/kind;p.mkdir(exist_ok=True)
    save(p/(t+'_'+tag+'.nii.gz'),m)
    labs,n=label(m,np.ones((3,3,3)))
    row.extend([int(m.sum()),int(m.sum()*8),n])
    for k in range(1,n+1):
     vox=np.argwhere(labs==k);center=nib.affines.apply_affine(ref.affine,vox.mean(0))
     parts.append([t,tag,kind,k,len(vox),len(vox)*8,*center,region(center)])
   summary.append(row)
 mode='same_paper' if args.same_paper else 'same_ID'
 tables={'Overlap':pd.DataFrame(summary,columns='condition domains overlap_voxels overlap_mm3 components joint_voxels joint_mm3 joint_components'.split()),'Components':pd.DataFrame(parts,columns='condition domains method id voxels mm3 centroid_x centroid_y centroid_z nearest_AAL3'.split()),'Samples':pd.DataFrame(pairs,columns='condition pair initial_A initial_B kept_A kept_B identical_ID common_paper excluded_A excluded_B'.split())}
 for k,v in tables.items():csv((prep/('Samples_'+mode+'.csv')) if k=='Samples' else out/(k+'.csv'),v)
 print(tables['Overlap'].to_string(index=False),flush=True)
 for t,tag,a,b,u,v in jobs:
  p=(root/'results/Cross_test' if args.stage=='test' else out)/('contrast_'+mode)/(t+'_'+tag)
  print(p,len(u),len(v),flush=True)
  diff(a,b,u,v,p,args.stage=='test')
