from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

def dataset(rows,target,*,allow_outside_mask=False):
    from nimare.dataset import Dataset
    from .data import payload
    if rows.empty: raise ValueError('Empty group')
    ds=Dataset(payload(rows),target=target)
    # Check the actual inference mask after coordinate conversion.
    import nibabel as nib
    mask=ds.masker.mask_img_
    xyz=ds.coordinates[['x','y','z']].to_numpy()
    ijk=np.rint(nib.affines.apply_affine(np.linalg.inv(mask.affine),xyz)).astype(int)
    shape=np.array(mask.shape[:3])
    good=((ijk>=0)&(ijk<shape)).all(axis=1)
    ids=np.flatnonzero(good)
    good[ids]=np.asarray(mask.dataobj)[tuple(ijk[ids].T)]>0
    if not good.all():
        message = f'{(~good).sum()} foci outside ALE mask; inspect coordinate space and mask.'
        if not allow_outside_mask:
            raise ValueError(message)
        warnings.warn(f'{message} Continuing with the original inference mask.', stacklevel=2)
    return ds

def main_ale(ds,cfg,out, fixed_fwhm=None, fdr=False):
    from nimare.meta.cbma.ale import ALE
    from nimare.meta.kernel import ALEKernel
    from nimare.correct import FWECorrector,FDRCorrector
    out.mkdir(parents=True,exist_ok=True)
    np.random.seed(cfg['seed'])
    model=ALE(kernel_transformer=ALEKernel(fwhm=fixed_fwhm),null_method='approximate')
    res=model.fit(ds)
    corrector=FDRCorrector(method='indep',alpha=cfg['alpha']) if fdr else FWECorrector(
        method='montecarlo',n_iters=cfg['n_iters'],voxel_thresh=cfg['voxel_threshold'],n_cores=cfg['n_cores'])
    res=corrector.transform(res)
    res.save_maps(output_dir=str(out),prefix='ale')
    (out/'map_keys.json').write_text(json.dumps(sorted(res.maps),indent=2))
    if not fdr:
        key=next((k for k in res.maps if k.lower().startswith('logp_desc-size_level-cluster_corr-fwe_method-montecarlo')),None)
        if key is None: raise RuntimeError(f'Missing cluster-size FWE logp map: {list(res.maps)}')
        img=res.get_map(key)
        logp=img.get_fdata()
        keep=np.isfinite(logp)&(logp>=-np.log10(cfg['alpha']))
        save_map(img,keep.astype('uint8'),out/'significant_mask.nii.gz')
        ale_img=res.get_map('stat')
        save_map(ale_img,np.where(keep,ale_img.get_fdata(),0),out/'significant_ALE.nii.gz')
        clusters(ale_img,keep,out)
    return res

def save_map(ref,arr,path):
    import nibabel as nib
    nib.save(nib.Nifti1Image(arr,ref.affine),str(path))

def clusters(img,keep,out):
    from scipy.ndimage import label,generate_binary_structure
    from nibabel.affines import apply_affine
    from nilearn import plotting
    lab,n=label(keep,structure=generate_binary_structure(3,1))
    values=img.get_fdata()
    rows=[]
    voxel_volume=abs(np.linalg.det(img.affine[:3,:3]))
    for j in range(1,n+1):
        loc=np.argwhere(lab==j)
        peak=loc[np.argmax(values[tuple(loc.T)])]
        x,y,z=apply_affine(img.affine,peak)
        rows.append(dict(cluster=j,voxels=len(loc),volume_mm3=len(loc)*voxel_volume,x=x,y=y,z=z,peak_ALE=values[tuple(peak)]))
    pd.DataFrame(rows,columns=['cluster','voxels','volume_mm3','x','y','z','peak_ALE']).sort_values('volume_mm3',ascending=False).to_csv(out/'clusters.csv',index=False)
    if n:
        display=plotting.plot_stat_map(str(out/'significant_ALE.nii.gz'),title='Cluster-FWE significant ALE')
        display.savefig(str(out/'brain_slices.png'),dpi=180); display.close()
        display=plotting.plot_glass_brain(str(out/'significant_ALE.nii.gz'),display_mode='lyrz')
        display.savefig(str(out/'glass_brain.png'),dpi=180); display.close()

def compare(ds1,ds2,cfg,out):
    from nimare.meta.cbma.ale import ALESubtraction
    from nimare.correct import FDRCorrector
    out.mkdir(parents=True,exist_ok=True)
    np.random.seed(cfg['seed'])
    res=ALESubtraction(n_iters=cfg['n_iters'],n_cores=cfg['n_cores']).fit(ds1,ds2)
    res.save_maps(output_dir=str(out),prefix='contrast_uncorrected')
    # Use a documented NiMARE correction only if its paired p map exists.
    # Do not silently interpret raw z maps as corrected.
    (out/'map_keys.json').write_text(json.dumps(sorted(res.maps),indent=2))
    from scipy.stats import norm
    from statsmodels.stats.multitest import multipletests
    key='z_desc-group1MinusGroup2'
    z=np.asarray(res.get_map(key,return_type='array')).ravel()
    if not np.isfinite(z).all(): raise ValueError('Nonfinite subtraction z values')
    # Signed two-sided z from ALESubtraction; BH across analysis-mask voxels.
    p=2*norm.sf(np.abs(z))
    reject,q,_,_=multipletests(p,alpha=cfg['alpha'],method='fdr_bh')
    masker=res.masker
    masker.inverse_transform(np.where(reject,z,0)).to_filename(str(out/'contrast_FDR_BH_signed_z.nii.gz'))
    masker.inverse_transform((reject&(z>0)).astype(float)).to_filename(str(out/'group1_gt_group2.nii.gz'))
    masker.inverse_transform((reject&(z<0)).astype(float)).to_filename(str(out/'group2_gt_group1.nii.gz'))

def conjunction(paths,out):
    import nibabel as nib
    out.mkdir(parents=True,exist_ok=True)
    imgs=[nib.load(str(p)) for p in paths]
    ref=imgs[0]
    if any(i.shape!=ref.shape or not np.allclose(i.affine,ref.affine) for i in imgs[1:]):
        raise ValueError('Maps have different grids')
    arr=np.logical_and.reduce([i.get_fdata()>0 for i in imgs])
    save_map(ref,arr.astype('uint8'),out/'intersection_mask.nii.gz')
