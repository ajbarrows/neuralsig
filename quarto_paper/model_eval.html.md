---
title: "Model Evaluation"
jupyter:
    kernelspec:
        name: "brain_signature"
        language: "python"
        display_name: "Brain Signature"
keep-md: true
---

::: {#63d6237c .cell execution_count=1}
``` {.python .cell-code}
from display_functions import *
```
:::


``` {.python .cell-code}
produce_model_diagnostic(tasks, parameters, plot_path)
```
::: {.panel-tabset group='task'}
# N-Back
:::: {.panel-tabset group='contrast'}
## 2-back vs. 0-back
#### Model Fit
![](reports/figures/nback/roc_collage_pooled_2b-0b.pdf){width='100%' height='300px'}
  
![](reports/figures/nback/probability_collage_pooled_2b-0b.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/nback/neuralsig_features_2b-0b.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/nback/neuralsig_std_2b-0b.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/nback/icc_collage_2b-0b.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/nback/long_diffcollage_2b-0b.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/nback/long_features_2b-0b.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/nback/behavioral_performance_combined_2b-0b.pdf){width='100%' height='1000px'}
  
## Faces vs. Places
#### Model Fit
![](reports/figures/nback/roc_collage_pooled_face-place.pdf){width='100%' height='300px'}
  
![](reports/figures/nback/probability_collage_pooled_face-place.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/nback/neuralsig_features_face-place.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/nback/neuralsig_std_face-place.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/nback/icc_collage_face-place.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/nback/long_diffcollage_face-place.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/nback/long_features_face-place.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/nback/behavioral_performance_combined_face-place.pdf){width='100%' height='1000px'}
  
::::
# MID
:::: {.panel-tabset group='contrast'}
## Large Loss Ant. vs. Neutral
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_lla-na.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_lla-na.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_lla-na.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_lla-na.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_lla-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_lla-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_lla-na.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_lla-na.pdf){width='100%' height='1000px'}
  
## Large Reward Ant. vs. Neutral
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_lra-na.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_lra-na.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_lra-na.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_lra-na.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_lra-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_lra-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_lra-na.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_lra-na.pdf){width='100%' height='1000px'}
  
## Loss Ant. vs. Neutral
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_la-na.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_la-na.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_la-na.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_la-na.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_la-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_la-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_la-na.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_la-na.pdf){width='100%' height='1000px'}
  
## Reward Ant. vs. Neutral
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_ra-na.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_ra-na.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_ra-na.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_ra-na.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_ra-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_ra-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_ra-na.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_ra-na.pdf){width='100%' height='1000px'}
  
## Large vs. Small Loss Ant.
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_lla-sla.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_lla-sla.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_lla-sla.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_lla-sla.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_lla-sla.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_lla-sla.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_lla-sla.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_lla-sla.pdf){width='100%' height='1000px'}
  
## Large vs. Small Reward Ant.
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_lra-sra.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_lra-sra.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_lra-sra.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_lra-sra.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_lra-sra.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_lra-sra.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_lra-sra.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_lra-sra.pdf){width='100%' height='1000px'}
  
## Small Loss Ant. vs. Neutral
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_sla-na.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_sla-na.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_sla-na.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_sla-na.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_sla-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_sla-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_sla-na.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_sla-na.pdf){width='100%' height='1000px'}
  
## Small Reward Ant. vs. Neutral
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_sra-na.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_sra-na.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_sra-na.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_sra-na.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_sra-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_sra-na.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_sra-na.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_sra-na.pdf){width='100%' height='1000px'}
  
## Loss Pos. vs. Neg. Feedback
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_lpf-lnf.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_lpf-lnf.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_lpf-lnf.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_lpf-lnf.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_lpf-lnf.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_lpf-lnf.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_lpf-lnf.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_lpf-lnf.pdf){width='100%' height='1000px'}
  
## Reward Pos. vs. Neg. Feedback
#### Model Fit
![](reports/figures/mid/roc_collage_pooled_rpf-rnf.pdf){width='100%' height='300px'}
  
![](reports/figures/mid/probability_collage_pooled_rpf-rnf.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/mid/neuralsig_features_rpf-rnf.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/mid/neuralsig_std_rpf-rnf.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/mid/icc_collage_rpf-rnf.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/mid/long_diffcollage_rpf-rnf.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/mid/long_features_rpf-rnf.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/mid/behavioral_performance_combined_rpf-rnf.pdf){width='100%' height='1000px'}
  
::::
# SST
:::: {.panel-tabset group='contrast'}
## Correct Stop vs. Correct Go
#### Model Fit
![](reports/figures/sst/roc_collage_pooled_cs-cg.pdf){width='100%' height='300px'}
  
![](reports/figures/sst/probability_collage_pooled_cs-cg.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/sst/neuralsig_features_cs-cg.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/sst/neuralsig_std_cs-cg.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/sst/icc_collage_cs-cg.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/sst/long_diffcollage_cs-cg.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/sst/long_features_cs-cg.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/sst/behavioral_performance_combined_cs-cg.pdf){width='100%' height='1000px'}
  
## Incorrect Stop vs. Correct Go
#### Model Fit
![](reports/figures/sst/roc_collage_pooled_is-cg.pdf){width='100%' height='300px'}
  
![](reports/figures/sst/probability_collage_pooled_is-cg.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/sst/neuralsig_features_is-cg.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/sst/neuralsig_std_is-cg.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/sst/icc_collage_is-cg.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/sst/long_diffcollage_is-cg.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/sst/long_features_is-cg.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/sst/behavioral_performance_combined_is-cg.pdf){width='100%' height='1000px'}
  
## Correct Stop vs Incorrect Stop
#### Model Fit
![](reports/figures/sst/roc_collage_pooled_cs-is.pdf){width='100%' height='300px'}
  
![](reports/figures/sst/probability_collage_pooled_cs-is.pdf){width='100%' height='300px'}
  
#### Haufe-Transformed Feature Importance
![](reports/figures/sst/neuralsig_features_cs-is.png){width='100%' height='300px'}
  
#### Neural Signature Stability Across Folds
![](reports/figures/sst/neuralsig_std_cs-is.png){width='100%' height='300px'}
  
#### Run1-Run2 Reliability (ICC)
![](reports/figures/sst/icc_collage_cs-is.pdf){width='100%' height='500px'}
  
#### Neural Signature Difference Scores Over Time
![](reports/figures/sst/long_diffcollage_cs-is.pdf){width='100%' height='500px'}
  
#### Neural Signature Feature Weights Over Time
![](reports/figures/sst/long_features_cs-is.png){width='100%' height='300px'}
  
#### Associations with Behavior
![](reports/figures/sst/behavioral_performance_combined_cs-is.pdf){width='100%' height='1000px'}
  
::::
:::


