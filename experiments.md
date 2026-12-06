# Experiment Log

Auto-appended by training scripts. Decisions are made on overall OOF ROC-AUC only.

| time | model | groups | n_feat | folds | seeds | fold AUCs | OOF AUC | min | notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-06 14:25 | lgbm_v1_raw (lr=0.05) | raw | 27 | 5 | 42 | 0.83529 0.83585 0.83442 0.83577 0.83533 | **0.835328** | 2.9 | Phase1 benchmark: raw 27 feats, native cats |
| 2026-12-06 14:33 | abl_anomaly (lr=0.05) | anomaly | 30 | 5 | 42 | 0.83528 0.83582 0.83437 0.83600 0.83518 | **0.835325** | 4.1 | Phase2 ablation: raw+anomaly |
| 2026-12-06 14:38 | abl_wellbeing (lr=0.05) | wellbeing | 31 | 5 | 42 | 0.83504 0.83550 0.83426 0.83574 0.83494 | **0.835093** | 4.6 | Phase2 ablation: raw+wellbeing |
| 2026-12-06 14:46 | abl_compensation (lr=0.05) | compensation | 30 | 5 | 42 | 0.83514 0.83553 0.83432 0.83578 0.83514 | **0.835175** | 8.5 | Phase2 ablation: raw+compensation |
| 2026-12-06 14:51 | abl_groupdev (lr=0.05) | groupdev | 31 | 5 | 42 | 0.83516 0.83550 0.83434 0.83586 0.83508 | **0.835185** | 4.8 | Phase2 ablation: raw+groupdev |
| 2026-12-06 14:54 | abl_career (lr=0.05) | career | 30 | 5 | 42 | 0.83520 0.83564 0.83450 0.83579 0.83508 | **0.835239** | 2.8 | Phase2 ablation: raw+career |
| 2026-12-06 14:57 | abl_freq (lr=0.05) | freq | 31 | 5 | 42 | 0.83518 0.83565 0.83447 0.83581 0.83515 | **0.835248** | 3.0 | Phase2 ablation: raw+freq |
| 2026-12-06 15:00 | abl_role_mode_ai (lr=0.05) | role_mode_ai | 29 | 5 | 42 | 0.83359 0.83448 0.83306 0.83449 0.83400 | **0.833916** | 2.8 | Phase2 ablation: raw+role_mode_ai |
