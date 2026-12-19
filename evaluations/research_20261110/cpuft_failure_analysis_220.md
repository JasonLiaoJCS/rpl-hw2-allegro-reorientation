# 為什麼方塊正式物理續訓沒有改善

這次可以確認的是：此續訓配方在方塊產生了較弱的提交策略，而且已測的較早存檔也沒有救回來。現有資料尚不能把原因單獨歸給noslip、學習率、entropy或reward其中一項。保留cube v2，圓柱維持v3，不增加存檔試評估或延長失敗配方。

| 方塊策略 | 五組官方平均 | 最低base seed | 掉落／320回合 | 訓練收集 |
|---|---:|---:|---:|---:|
| 原cube v2 | 6.409375 | 5.609375 | 70 | 147,456,000 |
| CPU正式物理續訓最後存檔 | 5.521875 | 5.187500 | 86 | 154,828,800 |

五組配對平均差−0.8875；對五個base-seed群組做探索性bootstrap，95%區間[−1.43125, −0.390625]。這些是開發／選模資料，只比較同一parent的一次續訓，並非獨立training seeds的廣泛結論。續訓新收集7,372,800筆，不能把不同預算寫成同成本。

**不是只挑錯最後一個存檔。** 事前固定的cube 1600／2000／2400，seed0分別5.78125／5.9375／5.296875，皆低於原cube v2的6.171875。最後2698為5.8125；這幾個點並非單調下降，不能據此斷言「只要早停就能改善」或已找到最優存檔。圓柱2000／2400為6.6875／6.640625，對現役seed0 6.625的增加也遠小於事前+0.5門檻。五個pilot全部未通過，所以沒有再排完整seed網格。[protocol及結果](cpuft_pilot_results_220.md)保留全部點。

**訓練曲線沒有數值崩潰或std爆增的跡象。** 方塊mean std從1.789平滑降到1.384，圓柱從1.866降到1.406。方塊最後50輪的平均回合長342.30步、訓練goal counter約5.36，圓柱分別343.68步、6.73。完整曲線顯示兩者啟動後回合長很快到約340步；方塊目標指標大致平台，圓柱維持較高目標指標。方塊訓練reward末50輪均59.81，初50輪41.24，但初期有隨機起始episode length與短回合，這不是相同回合分佈下的持續改善證據。不能用訓練reward上升取代官方完成目標數。

**目前合理的解讀。** 額外PPO更新同時改了物理後端、學習率、entropy與rollout batch；訓練又含Gaussian探索，官方用確定性策略評估。它可能使策略朝較有利於訓練的複合reward或到訪狀態移動，而未改善官方重定向。這是待檢驗的策略漂移／目標不完全一致假說；本輪沒有單因子對照、固定狀態動作分析或接觸力資料，不能把它寫成已證明的根因。std反而在下降，所以至少不支持「這次方塊因std爆增而崩壞」的敘述。圓柱在相同類型續訓改善，不代表效果能直接移植到方塊。

**影片與數據一起看。** 另做同一cell/config/seed及相同兩次目標四元數的兩段15秒自動預覽（不是額外官方checkpoint pilot）：兩者都能旋轉方塊並在後段靠近目標，沒有整段凍結。parent在frame22發生reset，CPUft在frame42 reset；CPUft在第二次改目標後需要較久才降到小誤差。事件log沒有終止類型，所以不直接把這兩次reset當作掉落；也未儲存初始state供逐值比對。各片後續到訪狀態因policy與reset時刻不同，不能逐幀當成相同狀態的因果對照，也不能把CPUft首個reset較晚當作整體更穩。完整官方五組仍是裁決依據。這些影片明標AUTOMATED SMOKE，不能當真人方向鍵示範。

**資料與重現。** episode metrics只有部分iteration有紀錄：cube goal counter為685/1200、cylinder為626/1200。缺值保留為缺值，沒有補零；CSV每列是原始scalar紀錄，不是獨立試驗。粗線是最近50個iteration內可用紀錄的均值（至少5點），淡線是原值。圖中的訓練goal是logged episode-counter aggregate，並非官方goals/episode。訓練termination tag甚至可能大於1，不能直接當掉落機率；掉落率以官方episode records計算。初期短回合與UniLab訓練入口`init_at_random_ep_len=True`相容，不能把首點到終點的回合長增加當成控制能力大幅進步。

![訓練曲線](cpuft_training_curves_220.png)

- [原始scalar CSV](cpuft_training_scalars_220.csv)、[官方比較、統計及來源SHA](cpuft_diagnostics_220.json)
- [parent預覽](cp220_cube_parent_preview.mp4)、[CPUft預覽](cp220_cube_cpuft_preview.mp4)，同名JSON保留模型SHA、目標與reset事件
- 由repo執行：`python scripts/plot_cpuft_diagnostics.py evaluations/research_20261110/cpuft_training_scalars_220.csv outputs/rebuilt_cpuft_curves`，只需CSV，不需本機runs或重新訓練。

下一步先等現有球／P2正式物理續訓及GPU entropy0結果，各物件分別判斷；沒有因方塊退步而停止其他已排實驗。要區分物理、探索與reward作用，仍需要受控對照，本班沒有額外開這類訓練。
