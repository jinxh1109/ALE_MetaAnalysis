"""SI coordinate meta-analysis, NiMARE 0.22.1."""
import argparse, json, hashlib, sys, os
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np, pandas as pd, yaml, nibabel as nib
from scipy.ndimage import label
import nimare
from nimare.utils import get_template
from nimare.dataset import Dataset
from nimare.meta.cbma.ale import ALE,ALESubtraction
from nimare.correct import FWECorrector

ROOT=Path(__file__).resolve().parents[1]
def require(test,why):
    if not test: raise ValueError(why)

def write(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')

def payload(df):
    data={}
    for sid,t in df.groupby('Sample_ID'):
        coords=t[['x','y','z']].to_dict('list')
        coords['space']='MNI'
        data[sid]={'contrasts':{'1':{'coords':coords,'metadata':{'sample_sizes':[int(t.N.iloc[0])]}}}}
    return data

def same_input(old,new):
    if old.keys()!=new.keys():return False
    for sid in new:
        a,b=[obj[sid]['contrasts']['1'] for obj in (old,new)]
        if a['metadata']!=b['metadata'] or a['coords']['space']!=b['coords']['space']:return False
        for axis in 'xyz':
            x,y=a['coords'][axis],b['coords'][axis]
            if len(x)!=len(y) or not np.allclose(x,y,rtol=0,atol=1e-10):return False
    return True

def save(path,data):
    nib.save(nib.Nifti1Image(data,template.affine),path)

def summarize(path,mask,stat,z,p=None):
    # Face connectivity matches NiMARE 0.22.1 FWE inference.
    labs,n=label(mask)
    save(path/'significant_mask.nii.gz',mask.astype('uint8'))
    save(path/'cluster_labels.nii.gz',labs.astype('int32'))
    rows=[]
    for k in range(1,n+1):
        region=labs==k
        vox=np.argwhere(region)
        ijk=vox[np.abs(stat[region]).argmax()]
        pt=tuple(ijk)
        rows.append([k,len(vox),8*len(vox),*nib.affines.apply_affine(template.affine,ijk),
                     stat[pt],z[pt],z[region].mean(),p[pt] if p is not None else None])
    cols='cluster voxels volume_mm3 x y z peak_stat peak_z mean_z p_cluster_FWE'.split()
    pd.DataFrame(rows,columns=cols).sort_values('voxels',ascending=False).to_csv(path/'clusters.csv',index=False)
    print(path.name,n,'clusters',flush=True)

def main():
    global template
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','migrate','test','main','overlap','contrast','all'],nargs='?',default='check')
    args=parser.parse_args()
    require(nimare.__version__=='0.22.1','Use nimare==0.22.1')
    cfg=yaml.safe_load((ROOT/'config_si.yaml').read_text(encoding='utf-8-sig'))
    src=ROOT/cfg['input']
    test=args.stage=='test'
    if test:cfg.update(n_iters=32,n_cores=1)
    suffix='_with_Calvo' if cfg.get('include_calvo') else ''
    prepared=src.parent/('prepared'+suffix)
    prepared.mkdir(parents=True,exist_ok=True)
    base=ROOT/cfg['output']
    base=base.with_name(('SI_test' if test else base.name)+suffix)
    print('Prepared:',prepared,flush=True)
    template=get_template('ale_2mm',mask='brain')
    brain=template.get_fdata()>0
    df = pd.read_csv(src, dtype={'Sample_ID': str})

    df = df[
        (df['Domain'] == 'SI') &
        (df['Whole_brain'] == 'yes') &
        (df['Include'] == 'yes')
    ].copy()

    df = df.rename(columns={
        'Stimulus': 'condition',
        'Space': 'space'
    })

    df = df[['condition', 'Sample_ID', 'N',
            'x', 'y', 'z', 'space']].copy()
    require(not df.isna().any().any() and set(df.condition)=={'dynamic','static'} and set(df.space)=={'MNI'},'Check missing data, condition and MNI space')
    require(df.Sample_ID.str.strip().eq(df.Sample_ID).all() and df.Sample_ID.str.len().min()>0,'Invalid ID')
    require(np.isfinite(df[['N','x','y','z']]).all().all() and (df.N>=2).all() and (df.N%1==0).all() and df.groupby('Sample_ID').N.nunique().max()==1,'Check N and coordinates')
    require(not df.duplicated(['condition','Sample_ID','x','y','z']).any(),'Duplicate coordinates within sample')
    ijk=np.rint(nib.affines.apply_affine(np.linalg.inv(template.affine),df[['x','y','z']].values)).astype(int)
    require(((ijk>=0)&(ijk<np.array(template.shape))).all(),'Coordinates outside image grid')
    outside=df.loc[~brain[tuple(ijk.T)]]
    outside.to_csv(prepared/'outside_mask.csv',index=False)
    print('Outside mask (retained as input):',len(outside))
    D,S=[df[df.condition==c] for c in ['dynamic','static']]
    shared=sorted(set(D.Sample_ID)&set(S.Sample_ID))
    require('Munin_2025_S01' not in set(S.Sample_ID),'Munin static excluded by analysis plan')
    require(not shared, f'Review shared IDs before analysis: {shared}')
    sets=[D,S,df.drop_duplicates(['Sample_ID','x','y','z']),D,S]
    names=['SI_dynamic','SI_static','SI_all','contrast_dynamic','contrast_static']
    counts=pd.DataFrame([[g,t.Sample_ID.nunique(),len(t)] for g,t in zip(names,sets)],columns=['group','samples','foci'])
    counts.to_csv(prepared/'counts.csv',index=False)
    print(counts.to_string(index=False),'shared',shared,flush=True)
    audit=dict(policy='Munin_2025_S01 dynamic only',config=cfg,shared=shared,nimare=nimare.__version__,python=sys.version,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),samples={g:sorted(t.Sample_ID.unique()) for g,t in zip(names,sets)})
    df.to_csv(prepared/'SI_master_MNI.csv',index=False)
    for name,t in zip(names,sets):
        t.to_csv(prepared/(name+'_input.csv'),index=False)
    if 'mixed' in set(df.condition):
        df[df.condition=='mixed'].to_csv(prepared/'BP_mixed_input.csv',index=False)
    write(prepared/'preparation.json',{k:audit[k] for k in ['policy','samples','shared','sha256']})
    if args.stage=='check':return
    from datetime import datetime
    import shutil
    print('Results:',base,flush=True)
    audit['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    managed=['audit.json','contrast','overlap.csv','overlap.nii.gz',*names[:3]]
    existing=[base/n for n in managed if (base/n).exists()]
    if args.stage=='migrate':
        require(not existing,'Flat results already exist. No files changed in results.')
        old=ROOT/cfg['output']/'formal'
        matches=[]
        for p in [old,*old.glob('*/')]:
            if not all((p/n).exists() for n in managed):continue
            previous=json.loads((p/'audit.json').read_text(encoding='utf-8-sig'))
            if any(previous.get(k)!=audit[k] for k in ['config','samples','nimare','shared']):continue
            if previous.get('sha256')!=audit['sha256']:
                if not all((p/n/'dataset.json').exists() and same_input(json.loads((p/n/'dataset.json').read_text(encoding='utf-8-sig')),payload(t)) for n,t in zip(names[:3],sets)):continue
            if all((p/n/'clusters.csv').exists() for n in names[:3]) and all((p/'contrast'/direction/'clusters.csv').exists() for direction in ['dynamic_gt_static','static_gt_dynamic']):matches.append(p)
        require(len(matches)==1,f'Expected one matching run, found {matches}. Original results preserved.')
        p=matches[0]
        base.mkdir(parents=True,exist_ok=True)
        for n in managed:
            if n=='audit.json':continue
            if (p/n).is_dir():shutil.copytree(p/n,base/n)
            else:shutil.copy2(p/n,base/n)
        shutil.copy2(p/'audit.json',base/'source_audit.json')
        write(base/'audit.json',audit)
        print('Copied statistics from',p,'Original results retained.')
        return
    if existing:
        a=base/'audit.json'
        if not a.exists() or json.loads(a.read_text(encoding='utf-8-sig'))!=audit:
            require(args.stage in ('main','all','test'),'Run all first: inputs or configuration changed')
            dest=base.parent/'archive'/(base.name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            dest.mkdir(parents=True)
            for item in list(base.iterdir()):
                if item.name in managed or item.name.startswith('SI_') or item.name=='source_audit.json':
                    item.rename(dest/item.name)
            print('Archived previous run:',dest)
    base.mkdir(parents=True,exist_ok=True)
    write(base/'audit.json',audit)


    kw=dict(n_iters=cfg['n_iters'],n_cores=cfg['n_cores'])
    v=cfg['voxel_threshold']
    def ds(t):
        require(t.Sample_ID.nunique()>=cfg['min_experiments'],'Too few samples')
        obj=Dataset(payload(t),target='ale_2mm',mask=template)
        require(len(obj.ids)==t.Sample_ID.nunique() and len(obj.coordinates)==len(t),'Dataset mismatch')
        return obj
    def analyze(path,t,other=None):
        if (path/'DONE').exists():return
        path.mkdir(exist_ok=True,parents=True)
        pair=other is not None
        opt=dict(**kw,random_state=cfg['seed'])
        print('Starting',path,flush=True)
        if pair:
            require(not set(t.Sample_ID)&set(other.Sample_ID),'Not independent')
            model=ALESubtraction(**opt,voxel_thresh=v,vfwe_only=False)
            result=model.fit(ds(t),ds(other))
        else:
            write(path/'dataset.json',payload(t))
            result=ALE(**opt,null_method='approximate').fit(ds(t))
        corrected=FWECorrector(method='montecarlo',voxel_thresh=v,vfwe_only=False,**kw).transform(result)
        corrected.save_maps(output_dir=str(path),prefix='' if pair else 'ale_')
        desc='group1MinusGroup2Size' if pair else 'size'
        key=next(k for k in corrected.maps if k.startswith('logp_desc-'+desc+'_level-cluster_corr-FWE'))
        p=10.0**(-corrected.get_map(key).get_fdata())
        sig=brain & np.isfinite(p) & (p<cfg['alpha'])
        suffix='_desc-group1MinusGroup2' if pair else ''
        stat,z=[result.get_map(k+suffix).get_fdata() for k in ['stat','z']]
        if pair:
            for name,direction in [('dynamic_gt_static',stat>0),('static_gt_dynamic',stat<0)]:
                dest=path/name;dest.mkdir(exist_ok=True)
                summarize(dest,sig&direction,stat,z,p)
        else:
            summarize(path,sig,stat,z,p)
            save(path/'significant_ALE.nii.gz',np.where(sig,stat,0.))
        (path/'DONE').write_text(key)
    if args.stage in ('main','test','all'):
        for g,t in zip(names[:3],sets):analyze(base/g,t)
    if args.stage in ('overlap','test','all'):
        masks=[]
        for g in names[:2]:
            require((base/g/'DONE').exists(),'Run main first')
            masks.append(nib.load(base/g/'significant_mask.nii.gz').get_fdata()>0)
        both=masks[0]&masks[1]
        save(base/'overlap.nii.gz',both.astype('uint8'))
        labs,n=label(both,np.ones((3,3,3)))
        rows=[]
        for i in range(1,n+1):
            pts=np.argwhere(labs==i)
            rows.append([i,len(pts),8*len(pts),*nib.affines.apply_affine(template.affine,pts.mean(0))])
        pd.DataFrame(rows,columns='id voxels mm3 centroid_x centroid_y centroid_z'.split()).to_csv(base/'overlap.csv',index=False)
    if args.stage in ('contrast','test','all'):analyze(base/'contrast',*sets[3:])
if __name__=='__main__':main()

