"""FP coordinate meta-analysis, NiMARE 0.22.1."""
import yaml
import argparse, json, hashlib, sys, os
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np, pandas as pd, nibabel as nib
from scipy.ndimage import label
import nimare
from nimare.utils import get_template
from nimare.dataset import Dataset
from nimare.meta.cbma.ale import ALE,ALESubtraction
from nimare.correct import FWECorrector

ROOT=Path(__file__).resolve().parent
if ROOT.name.lower()=='scripts':ROOT=ROOT.parent
from nimare.utils import tal2mni
from collections import Counter
def prepare(src,base,omit):
    ex,*tabs=pd.read_excel(src,sheet_name=['Experiment','FP_dynamic','FP_static','FP_motion'],engine='openpyxl').values()
    key=['Study_ID','Contrast_ID']
    xyz=['x','y','z']
    cols=key+xyz+['Coordinate_space']
    issues=[]
    print('Workbook:',src,flush=True)
    for sheet,t in zip(['Experiment','FP_dynamic','FP_static','FP_motion'],[ex,*tabs]):
        t.columns=t.columns.str.strip()
        fields=key+['Sample_ID','N_total'] if sheet=='Experiment' else cols
        require(set(fields)<=set(t.columns),f'{sheet}: missing columns {set(fields)-set(t.columns)}')
        t.dropna(how='all',subset=fields,inplace=True)
        for field in fields:
            if field in key+['Sample_ID','Coordinate_space']:
                t[field]=t[field].astype('string').str.strip().replace('',pd.NA)
            else:
                t[field]=pd.to_numeric(t[field],errors='coerce')
            for i in t.index[t[field].isna()]:
                issues.append([sheet,i+2,t.at[i,'Study_ID'],t.at[i,'Contrast_ID'],field+' missing or invalid'])
        typo=t.Study_ID.eq('Sato_2025') & t.Contrast_ID.eq('CO1')
        if typo.any():
            print(sheet,'Sato_2025 CO1 -> C01 (in memory only)')
            t.loc[typo,'Contrast_ID']='C01'
    for i in ex.index[ex.duplicated(key,keep=False)]:
        issues.append(['Experiment',i+2,ex.at[i,'Study_ID'],ex.at[i,'Contrast_ID'],'duplicate key'])
    pairs=set(ex[key].itertuples(index=False,name=None))
    for sheet,t in zip(['FP_dynamic','FP_static','FP_motion'],tabs):
        for i,s,c in t[key].itertuples(index=True,name=None):
            if pd.notna(s) and pd.notna(c) and (s,c) not in pairs:
                opts=ex.loc[ex.Study_ID.eq(s),'Contrast_ID'].dropna().tolist()
                issues.append([sheet,i+2,s,c,'No Experiment match. Available Contrast_ID: '+str(opts)])
    if issues:
        report=pd.DataFrame(issues,columns=['Sheet','Excel_row','Study_ID','Contrast_ID','Problem'])
        dest=base/'input_errors.csv'
        report.to_csv(dest,index=False,encoding='utf-8-sig')
        print(report.head(15).to_string(index=False))
        raise SystemExit(f'Check {dest} ({len(report)} issues). No rows silently excluded.')
    data=pd.concat([t[cols].dropna(how='all').assign(condition=c) for t,c in zip(tabs,['dynamic','static','motion'])],ignore_index=True)
    df=data.merge(ex[key+['Sample_ID','N_total']],on=key,how='left',validate='many_to_one').rename(columns={'N_total':'N','Coordinate_space':'source_space'})
    require(not df.isna().any().any(),'Missing values or unmatched experiment IDs')
    if omit:
        df=df[df.Study_ID!='Sato_2025'].copy()
    require(df.source_space.isin(['MNI','Talairach']).all(),'Unknown space')
    df[xyz]=df[xyz].astype(float)
    df[['orig_x','orig_y','orig_z']]=df[xyz]
    tal=df.source_space.eq('Talairach')
    if tal.any():df.loc[tal,xyz]=tal2mni(df.loc[tal,xyz].to_numpy())
    df['space']='MNI'
    require(df.groupby('Sample_ID').N.nunique().max()==1,'N mismatch')
    dup=df.duplicated(['condition','Sample_ID']+xyz)
    df[dup].to_csv(base/'duplicates.csv',index=False)
    df=df[~dup].copy()
    print('Talairach converted:',tal.sum(),'duplicates removed:',dup.sum())
    df.to_csv(base/'FP_master_MNI.csv',index=False)
    return df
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
    parser.add_argument('stage',choices=['check','test','main','overlap','contrast','all'],nargs='?',default='check')
    parser.add_argument('--omit-sato-2025',action='store_true',help='Sensitivity check for possible overlap with Sato 2019')
    args=parser.parse_args()
    require(nimare.__version__=='0.22.1','Use nimare==0.22.1')
    cfg=yaml.safe_load((ROOT/'config_fp.yaml').read_text(encoding='utf-8-sig'))
    require(set(cfg)==set('input output n_iters n_cores seed voxel_threshold alpha warn_below'.split()),'Check config_fp.yaml keys')
    cfg['omit_sato_2025']=args.omit_sato_2025
    src=ROOT/cfg['input']
    test=args.stage=='test'
    if test:cfg.update(n_iters=32,n_cores=1)
    suffix='_without_Sato_2025' if args.omit_sato_2025 else ''
    prepared=src.parent/('prepared'+suffix)
    prepared.mkdir(parents=True,exist_ok=True)
    cfg['output']=('results/FP_test' if test else cfg['output'])+suffix
    base=ROOT/cfg['output']
    print('Prepared data:',prepared,flush=True)
    (prepared/'input_errors.csv').unlink(missing_ok=True)
    template=get_template('ale_2mm',mask='brain')
    brain=template.get_fdata()>0
    df=prepare(src,prepared,args.omit_sato_2025)
    require(not df.isna().any().any() and set(df.condition)=={'dynamic','static','motion'} and set(df.space)=={'MNI'},'Check missing data, condition and MNI space')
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
    M=df[df.condition=='motion']
    A=pd.concat([D,S]).drop_duplicates(['Sample_ID','x','y','z'])
    sets=[D,S,A,M,D[~D.Sample_ID.isin(shared)],S[~S.Sample_ID.isin(shared)]]
    names=['FP_dynamic','FP_static','FP_all','FP_motion','contrast_dynamic','contrast_static']
    for g,t in zip(names,sets):
        t.to_csv(prepared/(g+'_input.csv'),index=False)
        if t.Sample_ID.nunique()<cfg['warn_below']:
            print('NOTE:',g,'below',cfg['warn_below'],'samples, exploratory. Continuing.')
    counts=pd.DataFrame([[g,t.Sample_ID.nunique(),len(t)] for g,t in zip(names,sets)],columns=['group','samples','foci'])
    counts.to_csv(prepared/'counts.csv',index=False)
    print(counts.to_string(index=False),'shared',shared,flush=True)
    audit=dict(policy='motion separate; all pools dynamic and static by Sample_ID; subtraction excludes shared IDs on both sides',config=cfg,shared=shared,nimare=nimare.__version__,python=sys.version,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),samples={g:sorted(t.Sample_ID.unique()) for g,t in zip(names,sets)})
    write(prepared/'preparation.json',dict(policy=audit['policy'],shared=shared,sha256=audit['sha256'],samples=audit['samples']))
    if args.stage=='check':return
    from datetime import datetime
    audit['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    managed=['audit.json','contrast','overlap.csv','overlap.nii.gz',*names[:4]]
    existing=[base/n for n in managed if (base/n).exists()]
    if existing:
        previous=base/'audit.json'
        if not previous.is_file() or json.loads(previous.read_text(encoding='utf-8'))!=audit:
            require(args.stage in ('main','all','test'),'Input or settings changed. Run all first.')
            archive=base.parent/'archive'/(base.name+'_'+datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f'))
            archive.mkdir(parents=True)
            for item in existing:
                item.rename(archive/item.name)
            print('Archived earlier results:',archive)
    base.mkdir(parents=True,exist_ok=True)
    write(base/'audit.json',audit)
    print('Results:',base,flush=True)

    kw=dict(n_iters=cfg['n_iters'],n_cores=cfg['n_cores'])
    v=cfg['voxel_threshold']
    def ds(t):
        require(len(t)>0,'No usable coordinates')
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
        for g,t in zip(names[:4],sets):analyze(base/g,t)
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
    if args.stage in ('contrast','test','all'):
        if any(t.empty for t in sets[4:]):
            print('No independent data for subtraction. Skipping.')
        else:
            analyze(base/'contrast',*sets[4:])
if __name__=='__main__':main()

