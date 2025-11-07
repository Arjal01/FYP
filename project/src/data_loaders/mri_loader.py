# src/data_loaders/mri_loader.py
from nilearn import datasets
from nilearn.input_data import NiftiLabelsMasker
from nilearn import image

def fetch_oasis(n_subjects=100, data_dir=None):
    oasis = datasets.fetch_oasis_vbm(n_subjects=n_subjects, data_dir=data_dir)
    return oasis  # has 'gray_matter_maps' and 'ext_vars'

def extract_roifeatures(graymap_paths, atlas='aal', standardize=True):
    if atlas == 'aal':
        atlas = datasets.fetch_atlas_aal()
        labels_img = atlas.maps
    else:
        atlas = datasets.fetch_atlas_schaefer_2018(n_rois=200)
        labels_img = atlas.maps
    masker = NiftiLabelsMasker(labels_img=labels_img, standardize=standardize)
    X = masker.fit_transform(graymap_paths)
    return X
