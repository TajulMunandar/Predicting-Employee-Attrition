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
| 2026-12-06 15:05 | lgbm (lr=0.05,nl=63,mcs=100,ff=0.7,l2=1.0) | raw | 27 | 5 | 42 | 0.83529 0.83585 0.83442 0.83577 0.83533 | **0.835328** | 3.7 | refactor regression check (expect 0.835328) |
| 2026-12-06 15:08 | lgbm (lr=0.05,nl=63,mcs=100,ff=0.7,l2=1.0) | role_mode_ai_te | 28 | 5 | 42 | 0.83501 0.83570 0.83435 0.83580 0.83509 | **0.835184** | 3.1 | Phase2: TE-only role_mode_ai |
| 2026-12-06 15:12 | lgbm (lr=0.05,nl=63,mcs=100,ff=0.7,l2=1.0) | num_te | 47 | 5 | 42 | 0.83545 0.83582 0.83462 0.83614 0.83547 | **0.835494** | 4.5 | Phase2: in-fold TE of each numeric value |
| 2026-12-06 15:18 | lgbm (lr=0.05,nl=15,mcs=100,ff=0.7,l2=1.0) | raw | 27 | 5 | 42 | 0.83580 0.83614 0.83468 0.83626 0.83550 | **0.835670** | 5.4 | Phase2 tune: leaves 15 |
| 2026-12-06 15:23 | lgbm (lr=0.05,nl=31,mcs=100,ff=0.7,l2=1.0) | raw | 27 | 5 | 42 | 0.83553 0.83600 0.83465 0.83607 0.83539 | **0.835524** | 4.7 | Phase2 tune: leaves 31 |
| 2026-12-06 15:27 | lgbm (lr=0.05,nl=127,mcs=200,ff=0.7,l2=1.0) | raw | 27 | 5 | 42 | 0.83504 0.83562 0.83406 0.83530 0.83499 | **0.834998** | 4.0 | Phase2 tune: leaves 127 |
| 2026-12-06 15:35 | lgbm (lr=0.05,nl=7,mcs=100,ff=0.7,l2=1.0) | raw | 27 | 5 | 42 | 0.83590 0.83629 0.83508 0.83643 0.83569 | **0.835872** | 8.3 | Phase2 tune: leaves 7 |
| 2026-12-06 18:18 | lr (C=0.05,min_freq=100) | raw | 27 | 5 | 42 | 0.83515 0.83539 0.83383 0.83616 0.83485 | **0.835072** | 1.8 | additive one-hot LR |
| 2026-12-06 18:24 | lgbm (lr=0.05,nl=3,mcs=100,ff=0.7,l2=1.0) | raw | 27 | 5 | 42 | 0.83622 0.83648 0.83515 0.83693 0.83598 | **0.836148** | 6.0 | leaves 3 |
| 2026-12-06 18:30 | lgbm_te (lr=0.05,nl=3,mcs=100,ff=0.7,l2=1.0) | num_te | 47 | 5 | 42 | 0.83650 0.83684 0.83540 0.83733 0.83632 | **0.836479** | 5.3 | leaves 3 + num_te |
| 2026-12-06 18:39 | xgb (lr=0.05,d=2) | raw | 27 | 5 | 42 | 0.83624 0.83654 0.83525 0.83694 0.83600 | **0.836190** | 9.7 | depth 2 |

**ens5_4models** `lr,lgbm,lgbm_te,xgb` (5-fold honest CV, mean per-fold AUC): raw_mean=0.836617, rank_mean=0.836613, raw_nelder_mead=0.836659, rank_nelder_mead=0.836658, rank_hill_climb=0.836662, logit_stack=0.836659 -> **rank_hill_climb** (best single lgbm_te=0.836479) -> `ens5_4models_rank_hill_climb.csv`
