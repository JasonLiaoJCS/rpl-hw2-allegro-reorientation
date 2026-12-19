# P1 球的狀態式模仿學習短測

第 391 班的動作反推對照未達門檻。這次改用同一批模擬示範的狀態欄位。輸入 NPZ 需要 `t`（秒）、`q`（16 個 Allegro 關節角，rad）、`ball_pos`（掌心座標，m）、`ball_quat`（掌心座標的 wxyz 四元數）與 `valid`（布林遮罩）。讀取器只取這五欄。先切開無效幀與超過兩個控制步的缺口，再按 0.05 秒控制週期重採樣。

- **H1 示範狀態起點。** 每五個控制步抽一個候選姿態。以原 MuJoCo 模型把關節目標設為當前關節角、速度清零，重播三個控制步。球須在掉落高度之上、位移不超過 2 cm，且最後仍有手與球接觸。原 cache 全部保留，混合 cache 的 25% 從通過重播的姿態抽樣。訓練用現有 reset term，評估用原 cache。
- **H2 運動先驗。** 判別器區分連續兩步的示範與 PPO 狀態。每步包含 16 個正規化關節角、球在掌心座標的位置，以及兩個基底向量旋轉後的方向（球的 x、y 軸各 3 維）。同一旋轉的正負四元數有相同表示。PPO rollout 用既有 critic 狀態計算對應特徵，略過自動 reset 的跨回合轉移。給 PPO 的額外獎勵是「示範機率 × 0.1 × 當步環境批次任務獎勵的平均絕對值」。actor 的輸入與 checkpoint 格式沿用 P1 v3。

## 本機重現

在 HW2 根目錄用 PowerShell 執行。下列路徑參數由工作台在 `github_repo` 中解析。準備資料時請選一個新的輸出目錄。

```powershell
$hw2 = '.\tools\hw2.ps1'
$config = 'configs/selected/p1_ball_v3.yaml'
$prepared = '../human_video_il/smoke_396/reproduction'
& $hw2 module hw2_dexhand.student.state_demonstrations --config $config --takes-dir ../human_video_il/smoke_381_corrected/expert --output $prepared --seed 1
$small = @('algo.num_envs=16', 'algo.num_steps_per_env=8', 'algo.max_iterations=2', 'algo.algorithm.num_learning_epochs=1', 'algo.algorithm.num_mini_batches=2', 'algo.seed=1', 'training.device=cpu')
& $hw2 start hvil_h1_repro train so3_absolute/ball --config $config @small training.log_dir=runs/research/hvil_h1_repro "env.events.reset_from_grasp_cache.params.cache_path=$prepared/reset_cache.npy"
& $hw2 start hvil_h2_repro train so3_absolute/ball --config $config @small training.log_dir=runs/research/hvil_h2_repro algo.algorithm.class_name=hw2_dexhand.student.motion_prior_ppo.MotionPriorPPO "algo.algorithm.motion_dataset=$prepared/motion_pairs.pt" algo.algorithm.motion_seed=1
# 待兩個工作 finished 後評估。
& $hw2 eval so3_absolute/ball runs/research/hvil_h1_repro/model_1.pt --config $config --episodes 8 --num-envs 8 --seed 0
& $hw2 eval so3_absolute/ball runs/research/hvil_h2_repro/model_1.pt --config $config --episodes 8 --num-envs 8 --seed 0
```

`manifest.json` 保留輸入、設定與輸出 SHA-256。如果沒有姿態通過 H1 重播，工具仍會輸出 H2 的配對檔，`cache_rows` 記為 0。

## 已驗證結果

64 個模擬 take 產生 25,136 個連續狀態對；5,042 個候選姿態有 4,956 個通過 H1 重播，混合 cache 共 40,000 列。重新產生的三份輸出 SHA-256 逐一相同。H1、H2 各完成 256 次互動。H2 兩輪的判別損失為 0.6921 和 0.6885，平均額外獎勵為 0.0256 和 0.0164，有效狀態對各為 112 和 119（每輪 128 次互動）。兩個 checkpoint 均由原 P1 v3 設定及官方 CPU 評估器載入並跑完 8 回合，各得 0 個目標。98 項測試通過。

另從 H2 checkpoint 載入後續跑一輪。判別器最佳化器的步數由 8 接續到 12，隨機數狀態有更新，兩份 checkpoint 中的判別器權重均為有限值，資料雜湊與種子保持一致。

這些是管線短測。真人 NPZ、與正式長訓練相同的 GPU 物理設定、以及兩個訓練種子的配對成績仍待驗證。正式比較按研究大綱以 P1 球 v3 同配方，對照、H1、H2 都使用同一訓練預算；4096 × 24 × 375 = 36,864,000 次互動。先確認真人重定向資料與 H1 重播，再安排比較。模型提交清單沿用原版本。
