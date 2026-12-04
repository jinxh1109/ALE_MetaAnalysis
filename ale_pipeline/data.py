from pathlib import Path
import re
import numpy as np
import pandas as pd

REQUIRED = ['Study_ID','Experiment_ID','Sample_ID','Domain','Stimulus','N','Space','x','y','z','Contrast','Whole_brain','Include']
GROUPS = [f'{d}_{s}' for d in ('SI','BM','FP') for s in ('dynamic','static','all')]
YES = {'yes','true','1','是'}
NO = {'no','false','0','否'}

def load_table(path):
    path = Path(path)
    df = pd.read_excel(path, dtype=str) if path.suffix.lower()=='.xlsx' else pd.read_csv(path, dtype=str)
    df.columns = df.columns.str.strip()
    missing = set(REQUIRED)-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    df = df.fillna('').apply(lambda c: c.str.strip())
    if not len(df): raise ValueError('Empty coordinate table; populate it before analysis.')
    for col in ['Include','Whole_brain']:
        df[col] = df[col].str.lower()
        if not df[col].isin(YES|NO).all(): raise ValueError(f'Explicit yes/no required: {col}')
    df = df[df.Include.isin(YES)].copy()
    if not len(df): raise ValueError('No included rows.')
    if not df.Whole_brain.isin(YES).all(): raise ValueError('Included ROI/SVC/non-whole-brain rows detected.')
    for col in ['Study_ID','Experiment_ID','Sample_ID','Contrast']:
        if (df[col]=='').any(): raise ValueError(f'Missing {col}')
    df.Domain = df.Domain.str.upper()
    df.Stimulus = df.Stimulus.str.lower()
    df.Space = df.Space.str.upper()
    if not df.Domain.isin(['SI','BM','FP']).all(): raise ValueError('Domain must be SI, BM or FP.')
    if not df.Stimulus.isin(['dynamic','static']).all(): raise ValueError('Stimulus must be dynamic/static.')
    if not df.Space.isin(['MNI','TAL']).all(): raise ValueError('Space must be MNI or TAL; confirm original space.')
    for col in ['N','x','y','z']:
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col]).all(): raise ValueError(f'Non-finite {col}')
    if not ((df.N>=2)&(df.N==df.N.astype(int))).all(): raise ValueError('N must be integer >=2.')
    if not ((df[['x','y','z']].abs()<=120).all(axis=1)).all(): raise ValueError('Coordinate outside plausible bounds; inspect units.')
    df.N = df.N.astype(int)
    # A sample ID is a global independent cohort, not a contrast ID.
    for sid,g in df.groupby('Sample_ID'):
        if g.N.nunique()!=1: raise ValueError(f'{sid}: differing N; resolve overlap/subsamples manually.')
    return df

def select(df,group):
    if group not in GROUPS: raise ValueError(group)
    domain,stim = group.split('_')
    out = df[df.Domain==domain]
    return out if stim=='all' else out[out.Stimulus==stim]

def payload(df):
    # One MA map per independent participant sample. Merge eligible contrasts.
    output={}
    for sid,g in df.groupby('Sample_ID',sort=True):
        if g.Space.nunique()!=1: raise ValueError(f'{sid}: mixed spaces; harmonize explicitly before merging.')
        xyz=g[['x','y','z']].drop_duplicates()
        output[str(sid)]={'contrasts':{'1':{
            'coords':{'space':g.Space.iloc[0], **{c:xyz[c].astype(float).tolist() for c in ('x','y','z')}},
            'metadata':{'sample_sizes':[int(g.N.iloc[0])]}
        }}}
    return output

def summary(df,groups):
    return pd.DataFrame([{'group':g,'papers':select(df,g).Study_ID.nunique(),
        'experiments':select(df,g).Experiment_ID.nunique(),'independent_samples':select(df,g).Sample_ID.nunique(),
        'foci_rows':len(select(df,g))} for g in groups])

def cohort_audit(df):
    return df.groupby('Sample_ID').agg(N=('N','first'),papers=('Study_ID',lambda s:'; '.join(sorted(set(s)))),
        experiments=('Experiment_ID',lambda s:'; '.join(sorted(set(s)))),
        conditions=('Stimulus',lambda s:'; '.join(sorted(set(s)))),
        domains=('Domain',lambda s:'; '.join(sorted(set(s)))),
        foci=('x','size')).reset_index()
