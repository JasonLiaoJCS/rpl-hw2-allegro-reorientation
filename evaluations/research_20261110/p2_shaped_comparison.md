# P2 shaped reward：修復評估後的比較

| 模型 | ball均／drop | cube均／drop | cylinder均／drop | pooled最差物件 | 五seed官方最差均／最低 |
|---|---|---|---|---|---|
| p2_v3 | 24.018750 / 23.44% | 11.081250 / 24.69% | 13.628125 / 31.56% | 11.081250 | 11.081250 / 9.812500 |
| shaped | 2.887500 / 100.00% | 0.909375 / 99.69% | 1.153125 / 99.38% | 0.909375 | 0.871875 / 0.734375 |

訓練cost：v3=147,505,152，shaped=147,456,000，差49,152（一次PPO batch）；不寫成完全相等預算。
原5項失敗是training-only progress reward引用objects，官方逐物件場景只有object。新overlay只移除reward根區塊，三物件的actor觀測、網路、action配置完全相同且通過P2合法性檢查；正式CPU評估已成功。
保留p2_v3。這個reward組合在目前配方下大幅退步；未隔離progress/drop/action-rate各項的個別原因。
