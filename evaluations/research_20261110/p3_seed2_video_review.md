# DAgger seed2 失敗影片審查

2026-11-10 Codex 18:00 班檢查兩段官方 CPU rollout 的失敗片段與縮圖表。兩段各自的完整64回合都與原評估 episode records 完全相等；詳見各目錄 `result.json` 的 `reference_check`，不是只比平均分數。

| 片段 | 選中的回合 | 錄到的控制步 | 高度首／末 | 最後誤差 | 全回合目標數 |
|---|---|---|---|---|---|
| 預設官方 held-out | round0/env10，step141結束 | 82–141 | 0.13090／0.12599 m | 2.677 rad | 9 |
| 公開 in_range | round1/env9，step169結束 | 110–169 | 0.13760／0.12628 m | 0.434 rad | 11 |

縮圖中目標軸會切換、球上的標記持續轉動，手指也持續調整，沒有看到畫面卡死或數值爆掉。預設 held-out 片段的後段，球移到支撐較少的一側，方向誤差再次拉大；in_range 片段仍能轉向接近目標，但末段高度下降，表示「方向接近」不保證抓握能維持。兩段最後一步前的高度，都只比掉落門檻0.125 m高約1 mm。

這裡只保存終止前的狀態，沒有終止後的接觸力或碰撞資料，因此不能斷定是哪根手指、摩擦或動作峰值造成掉落。raw action有很大的未截斷輸出，但必須和integrated action映射一起解讀，不能把raw數字直接當作施加的力矩。

片段選取要求至少40步，較早的掉落仍全部算在64回合的成績內。這兩段只用來診斷，也不是兩個不同的訓練seed，更不是作業要求的真人操作影片。

對應檔案：

- `p3_dagger_seed2_failure/failure.mp4`、`sheet.png`、`trace_summary.json`。
- `p3_dagger_seed2_in_range_failure/failure.mp4`、`sheet.png`、`trace_summary.json`。
- in_range reference 從 seed0 的官方公開情境原結果抽出，來源SHA記在 HW2 的 `records/research_plan/queue_shift_1800_videos_20261110.json`。

本候選因公開in_range/sticky、friction_high/light_slippery_weak及補充驗證退步而不升級。影片提供可能需要改善穩定抓握的線索，尚未用消融證明根因。
