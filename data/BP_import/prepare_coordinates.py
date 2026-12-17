"""Import BM workbook into the ALE project; explicit cohort-level review required."""
import argparse, csv, math, re
from pathlib import Path
from collections import defaultdict, Counter
import openpyxl

FIELDS='Study_ID Experiment_ID Sample_ID Domain Stimulus N Space x y z Contrast DOI Whole_brain Include'.split()
REV='Review_ID Study_ID Experiment_ID Stimulus N Space Contrast Whole_brain Source_Include Sample_ID Decision Notes Foci Source_sheet Source_rows'.split()
def write(path, rows, fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def txt(v): return '' if v is None else str(v).strip()
def space(v):
    return {'mni':'MNI','talairach':'TAL','tal':'TAL'}.get(txt(v).lower(),'')
def records(ws):
    rows=list(ws.values); headers=[txt(x) for x in rows[0]]
    return [(i,dict(zip(headers,r))) for i,r in enumerate(rows[1:],2) if any(v is not None for v in r)]
def extract(path):
    w=openpyxl.load_workbook(path,data_only=True)
    pubs={txt(r['Study_ID']):r for _,r in records(w['Publications（文献信息）'])}
    exps={}
    for row,r in records(w['Experiments']):
        eid=txt(r['Experiment_ID'])
        if not eid: continue
        sid=txt(r['Study_ID'])
        if not sid:
            matches=[s for s in pubs if eid.startswith(s+'_exp')]
            if len(matches)!=1: raise ValueError(f'Cannot resolve blank Study_ID at Experiments row {row}')
            sid=matches[0]
        if sid not in pubs or eid in exps: raise ValueError(f'Invalid/duplicate experiment {eid}')
        exps[eid]=(sid,r)
    points=defaultdict(list); metadata={}; issues=[]
    for typ,sheet in [('dynamic','Dynamic Coordinates'),('static','Static Coordinates')]:
        ws=w[sheet]; merged={}
        for region in ws.merged_cells.ranges:
            if region.min_col==region.max_col==6:
                for i in range(region.min_row,region.max_row+1): merged[i]=ws.cell(region.min_row,6).value
        current=None; subgroup=''
        for row,r in records(ws):
            raw=txt(r['Experiment_ID']); cid=txt(r['Coordinate_ID'])
            if raw in exps: current=raw; subgroup=''
            elif raw=='right-hands' and current=='Willems_2010': subgroup='right-hands'
            elif raw:
                matches=[e for e in exps if e.startswith(raw+'_exp')]
                if len(matches)!=1: raise ValueError(f'Unknown Experiment_ID {raw} at {sheet}:{row}')
                current=matches[0]; subgroup=''
            if not current: raise ValueError(f'Missing experiment at {sheet}:{row}')
            sid,exp=exps[current]; pub=pubs[sid]
            if not cid: raise ValueError(f'Missing coordinate ID at {sheet}:{row}')
            xyz=[r[c] for c in ('x','y','z')]
            if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in xyz): raise ValueError(f'Invalid coordinate {sheet}:{row}')
            pspace=space(pub['Coordinate_space']); cspace=space(r['Coordinate_space'] or merged.get(row))
            key=f'{current}__{subgroup}' if subgroup else current
            if key not in metadata:
                notes=[]
                n=exp['N_total']; proposed=sid
                if current.startswith('Peelen_2005_exp'): proposed=''; notes.append('Different N across contrasts: confirm cohort independence/overlap')
                if sid.startswith('Ross_'): proposed='Ross_2014_2019_pending'; notes.append('Potential same participants across Ross 2014 and 2019; verify')
                if sid.startswith('Hodzic_2009'): proposed=''; notes.append('Check overlap across Hodzic publications')
                if sid=='Willems_2010': proposed=''; n=''; notes.append('Separate handedness blocks; N_total=32 may be combined, verify per-block N and cohort')
                if not n: notes.append('Missing or unverified contrast-specific N')
                if not cspace: notes.append('Missing coordinate-sheet space; verify publication space')
                if cspace and pspace and cspace!=pspace: notes.append(f'Space conflict: coordinates={cspace}, publication={pspace}')
                whole=txt(pub['Whole_brain']).lower()
                if whole not in ('yes','no'): notes.append('Whole-brain status not recorded; verify original table')
                if typ!=txt(pub['Category']).lower(): notes.append('Stimulus category differs from publication')
                contrast=txt(exp['Contrast'])
                if re.search(r'baseline|basline|inverted|rotating body',contrast,re.I): notes.append('Comparator may not meet prespecified inclusion criteria')
                if 'static walker' in contrast: notes.append('Mixed static/dynamic contrast: verify eligible coordinates')
                if sid=='Grèzes_2007': notes.append('Stimulus includes video and still images; verify actual contrast')
                if cid and not cid.startswith(current): notes.append('Coordinate ID mismatch; experiment link used; verify source')
                metadata[key]=dict(Review_ID=key,Study_ID=sid,Experiment_ID=current,Stimulus=typ,N=n or '',Space=cspace or pspace,Contrast=contrast,Whole_brain=whole,Source_Include=txt(pub['Include_ALE']),Sample_ID=proposed,Decision='pending',Notes='; '.join(notes),DOI=txt(pub['DOI']),Source_sheet=sheet)
                if txt(pub['Include_ALE']).lower()=='no' or whole=='no': metadata[key]['Decision']='exclude'
            m=metadata[key]
            if cspace and m['Space']!=cspace: raise ValueError(f'Coordinate space varies inside {key}')
            if not cid.startswith(current) and 'Coordinate ID mismatch' not in m['Notes']:
                m['Notes']+='; Coordinate ID mismatch; verify source'
            points[key].append(dict(x=xyz[0],y=xyz[1],z=xyz[2],Coordinate_ID=cid,Source_row=row,Source_sheet=sheet))
    # Flag reused IDs, missing coordinate experiments; preserve every numeric row.
    counts=Counter(p['Coordinate_ID'] for ps in points.values() for p in ps)
    for k,ps in points.items():
        m=metadata[k]; m['Foci']=len(ps); m['Source_rows']=f"rows {ps[0]['Source_row']}-{ps[-1]['Source_row']}"
        if any(counts[p['Coordinate_ID']]>1 for p in ps): m['Notes']+='; Duplicate coordinate ID in workbook (rows retained)'
    for eid,(sid,e) in exps.items():
        if not any(m['Experiment_ID']==eid for m in metadata.values()): issues.append(dict(Experiment_ID=eid,Study_ID=sid,Issue='Experiment present but no coordinate rows'))
    for sid,p in pubs.items():
        if txt(p['Include_ALE']).lower()=='yes' and not any(m['Study_ID']==sid for m in metadata.values()):
            issues.append(dict(Experiment_ID='',Study_ID=sid,Issue='Publication marked include but no coordinate rows'))
    return metadata,points,issues
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--outdir',type=Path,default=Path('data/bm_import'))
    ap.add_argument('--review',type=Path,help='Edited review CSV. Only explicit include records exported.')
    a=ap.parse_args(); a.outdir.mkdir(parents=True,exist_ok=True)
    meta,points,issues=extract(a.input)
    reviews=list(meta.values())
    if a.review:
        with a.review.open(encoding='utf-8-sig',newline='') as f: edited=list(csv.DictReader(f))
        by={r['Review_ID']:r for r in edited}
        if len(by)!=len(edited) or set(by)!=set(meta): raise ValueError('Review must contain each current Review_ID exactly once; regenerate after source changes.')
        for k,m in meta.items():
            for field in ('Study_ID','Experiment_ID','Stimulus','Contrast','Foci','Source_sheet','Source_rows'):
                if txt(by[k][field])!=txt(m[field]): raise ValueError(f'Review no longer matches source: {k} {field}')
    else:
        by=meta
        dest=a.outdir/'review.csv'
        if dest.exists(): raise FileExistsError(f'{dest} already exists; preserve edited file or use a new outdir.')
        write(dest,reviews,REV)
    write(a.outdir/'missing_coordinates.csv',issues,['Study_ID','Experiment_ID','Issue'])
    candidate=[]; official=[]
    for k,ps in points.items():
        r=by[k]; m=meta[k]; dec=txt(r['Decision']).lower()
        if dec not in ('pending','include','exclude'): raise ValueError(f'Invalid decision {k}')
        n=txt(r['N']); sample=txt(r['Sample_ID']); sp=txt(r['Space']).upper(); whole=txt(r['Whole_brain']).lower()
        if dec=='include':
            if not(n.isdigit() and int(n)>=2 and sample and sp in ('MNI','TAL') and whole=='yes'):
                raise ValueError(f'{k}: include requires confirmed N, Sample_ID, MNI/TAL and Whole_brain=yes')
            if txt(m['Source_Include']).lower()=='no': raise ValueError(f'{k}: original publication excluded; revise source before inclusion')
        for p in ps:
            row=dict(Study_ID=m['Study_ID'],Experiment_ID=k,Sample_ID=sample,Domain='BM',Stimulus=m['Stimulus'],N=n,Space=sp,Contrast=m['Contrast'],DOI=m['DOI'],Whole_brain=whole,Include='yes' if dec=='include' else 'no',**p,Decision=dec,Notes=m['Notes'])
            candidate.append(row)
            if dec=='include': official.append(row)
    write(a.outdir/'candidate_coordinates.csv',candidate,FIELDS+['Coordinate_ID','Source_sheet','Source_row','Decision','Notes'])
    write(a.outdir/'coordinates.csv',official,FIELDS)
    for typ in ('dynamic','static'):
        rs=[r for r in reviews if r['Stimulus']==typ]
        print(f'{typ}: {len(rs)} coordinate blocks, {len(set(r["Study_ID"] for r in rs))} publications, {sum(r["Foci"] for r in rs)} foci')
    print(f'Approved foci: {len(official)}; pending data retained in candidate_coordinates.csv')
if __name__=='__main__': main()
