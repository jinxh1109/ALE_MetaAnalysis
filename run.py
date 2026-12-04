import argparse, json, hashlib, datetime, sys
from pathlib import Path
import yaml
from ale_pipeline.data import load_table,select,summary,cohort_audit,payload

ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['check','main','contrast','conjunction','sensitivity','paper-style'])
    p.add_argument('--config',default='config.yaml')
    p.add_argument('--input')
    p.add_argument('--group',choices=['SI_dynamic','SI_static','BM_dynamic','BM_static','FP_dynamic','FP_static','SI_all','BM_all','FP_all'])
    p.add_argument('--exploratory',action='store_true',help='Permit <17 independent samples; labels outputs exploratory')
    a=p.parse_args()
    cfg=yaml.safe_load((ROOT/a.config).read_text())
    src=ROOT/(a.input or cfg['input'])
    df=load_table(src)
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    base=ROOT/cfg['output']
    base.mkdir(exist_ok=True,parents=True)
    report=base/'quality_control'; report.mkdir(exist_ok=True)
    s=summary(df,cfg['groups'])
    s.to_csv(report/'group_counts.csv',index=False)
    cohort_audit(df).to_csv(report/'cohort_audit.csv',index=False)
    print(s.to_string(index=False))
    if a.stage=='check': return
    from ale_pipeline.analysis import dataset,main_ale,compare,conjunction
    import nimare
    mode='exploratory' if a.exploratory else 'primary'
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    # Use configuration + data identity to prevent mixing runs.
    tag=hashlib.sha256((digest+json.dumps(cfg,sort_keys=True)+nimare.__version__).encode()).hexdigest()[:16]
    root=base/mode/tag
    root.mkdir(parents=True,exist_ok=True)
    (root/'provenance.json').write_text(json.dumps({'data_sha256':digest,'config':cfg,'nimare':nimare.__version__,'python':sys.version},indent=2))
    min_n=2 if a.exploratory else cfg['min_experiments']
    def rows(g):
        r=select(df,g); n=r.Sample_ID.nunique()
        if n<min_n:
            print(f'SKIP {g}: {n} independent samples; minimum {min_n}')
            return None
        if n<cfg['recommended_experiments']: print(f'WARNING {g}: only {n} independent samples')
        return r
    def ds(r):
        return dataset(r, cfg['target'], allow_outside_mask=cfg.get('allow_outside_mask', False))
    if a.stage in ('main','paper-style','sensitivity'):
        for g in ([a.group] if a.group else cfg['groups']):
            r=rows(g)
            if r is None: continue
            out=root/a.stage/g
            if a.stage=='sensitivity':
                for sid in sorted(r.Sample_ID.unique()):
                    reduced=r[r.Sample_ID!=sid]
                    if reduced.Sample_ID.nunique()<min_n: print(f'SKIP leave-out {sid}: too few samples'); continue
                    safe=hashlib.sha256(sid.encode()).hexdigest()[:12]
                    dest=out/safe; dest.mkdir(parents=True,exist_ok=True)
                    (dest/'excluded_sample.txt').write_text(sid)
                    main_ale(ds(reduced),cfg,dest)
            else:
                out.mkdir(parents=True,exist_ok=True)
                (out/'dataset.json').write_text(json.dumps(payload(r),indent=2))
                main_ale(ds(r),cfg,out,fixed_fwhm=8 if a.stage=='paper-style' else None,fdr=a.stage=='paper-style')
    elif a.stage=='contrast':
        for g1,g2 in cfg['contrasts']:
            r1,r2=rows(g1),rows(g2)
            if r1 is None or r2 is None: continue
            overlap=set(r1.Sample_ID)&set(r2.Sample_ID)
            if overlap: print(f'SKIP {g1} vs {g2}: shared cohorts {sorted(overlap)}'); continue
            compare(ds(r1),ds(r2),cfg,root/'contrast'/f'{g1}_vs_{g2}')
    elif a.stage=='conjunction':
        for gs in cfg['conjunctions']:
            paths=[root/'main'/g/'significant_mask.nii.gz' for g in gs]
            if not all(p.exists() for p in paths): print(f'SKIP {gs}: missing primary masks'); continue
            conjunction(paths,root/'conjunction'/'__'.join(gs))
if __name__=='__main__': main()
