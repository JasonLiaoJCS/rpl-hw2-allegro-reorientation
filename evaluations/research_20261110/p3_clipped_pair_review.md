# P3 clipped DAgger 雙seed決策

事前門檻：兩組主要平均再平均須 > 18.254937202，且每組各自通過完整門檻。
目前雙組平均：PARTIAL。
資料狀態：PARTIAL。
決策：依Claude206在第一組完整失敗後停止此方向；第二組只完成評估seed0/100，其他驗證取消，不當作已完成的雙seed比較。

- both_development_complete: False
- paired_mean_above_raw_mean_plus_sd: False
- seed1_passes_full_individual_gate: False
- seed2_passes_full_individual_gate: False

| 訓練seed | 主要平均／最低 | 掉落率 | 補充平均／最低 | public／stress完成數 |
|---|---|---|---|---|
| dagger_clipped_s1 | 0.284375 / 0.156250 | 91.88% | 0.312500 / 0.265625 | 8/8；16/16 |
| dagger_clipped_s2 | PARTIAL | PARTIAL | PARTIAL | 8/8；0/16 |

只換seed造成的單次高分不當作方法進步；三組raw的SD是這次的實務餘裕，不是統計顯著性界線。不得把held-out資料加入訓練。
