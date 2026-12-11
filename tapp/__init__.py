"""Task-Adapter++ elastic-segmentation experiments (formal plan v5).

Library layout:
  tapp.paths       project paths ($PROJ layout, plan §9.1)
  tapp.fileio      atomic writes, hashing, yaml/json helpers
  tapp.config      run configuration (§9.2) and resolution (budget lock, params)
  tapp.corpus      T0 / Tv / paraphrase corpora and text perturbations
  tapp.models      adapted Task-Adapter++ modules and the unified model
  tapp.scoring     fixed windows, LGA, semi-relaxed OT, Soft-DTW, semantic_score
  tapp.data        frame sampling, episode manifests, loaders
  tapp.engine      training / validation loop with resume
  tapp.evaluation  evaluation protocols (closed, diag4, R6, R7)
  tapp.metrics     accuracy, CI, bootstrap, AUROC, OSCR
  tapp.runio       run directories, STATUS / FLAGS, code snapshots
  tapp.jobqueue    file-locked job queue
  tapp.registry    experiment matrix, dependencies, priorities (§3, §9.4)
  tapp.schedule    list-scheduling simulation (§11.2)
"""

__version__ = "1.0.0"
