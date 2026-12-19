# H2b 相對運動先驗

原 H2 保留原本的資料格式和判別器。啟用 `algo.algorithm.motion_relative=true` 才會採用 H2b。每個特徵包含起始正規化手部關節角、兩步的關節角差、兩步的掌心相對球位置，以及以掌心座標表示的球相對旋轉向量，共 41 維。判別器以平衡的示範與 rollout 批次更新共享均值與標準差。示範樣本的輸入梯度平方和乘 5 後加到分類損失；診斷仍分別記錄分類損失、梯度懲罰和實際額外獎勵。額外獎勵比例沿用 H2。

從 HW2 根目錄執行。真人資料需提供完整的 v3 NPZ 和同一目錄的 manifest。選用新輸出目錄，供兩步都通過原官方 CPU 重播的連續狀態對使用。無合格連續對時，manifest 會記 0，資料檔不會生成。

```powershell
& .\tools\hw2.ps1 module hw2_dexhand.student.state_demonstrations --config configs/selected/p1_ball_v3.yaml --takes-dir ../human_video_il/takes_v3 --output ../human_video_il/h2b_prepared --motion-relative
& .\tools\hw2.ps1 module scripts.il_state_results --results ../records/research_plan/results --output ../records/research_plan/results/il_state_summary.json
& .\tools\hw2.ps1 module scripts.il_motion_diagnostics --jobs ../jobs --output ../records/research_plan/results/il_motion_diagnostics.png
```

H2b 的訓練資料參數指向產出的 `motion_relative_pairs.pt`。原 H2 的 `motion_pairs.pt` 仍只用於原版本。統計腳本在每個訓練 seed 的五份官方評估全到齊後才算該 seed 的平均，並等兩個方法各五個訓練 seed 才做主要統計。診斷圖可呈現尚未跑完的曲線，完整 run 才判讀第 50 輪後的門檻。

兩段模擬示範共 651 個控制幀，其中 642 通過重播，產出 637 對。CPU 短測執行三輪共 192 次互動，分類損失 0.6912／0.6847／0.6782，平均獎勵 0.0299／0.0295／0.0266；checkpoint 的正規化統計已計入 12,288 筆抽樣輸入。統計腳本以既有 PPO s1、s2、H1 s1 的結果試跑，並以人工分數驗證精確排列共 252 種。真人 v3 正式 H2b 訓練由研究排程另行確認。
