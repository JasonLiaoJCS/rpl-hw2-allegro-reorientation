# P3 DAgger 隨機種子審查

| 分支 | 官方五seed均／最低 | 補充驗證均／最低 | 公開格退步超1.5 | 輕物／摩擦／增益退步超2 | 數據結果 |
|---|---|---|---|---|---|
| dagger_full | 17.796875 / 15.562500 | 15.681250 / 14.671875 | in_range -1.734375; weak_motor -1.578125 | light_slippery_weak -2.640625 | 不通過／未完成 |
| dagger_full_seed2 | 18.196875 / 17.250000 | 16.221875 / 14.218750 | in_range -3.156250; sticky -1.593750 | friction_high -2.578125; light_slippery_weak -2.156250 | 不通過／未完成 |
| dagger_full_seed3 | 17.090625 / 15.906250 | 16.275000 / 14.359375 | in_range -3.218750; sticky -2.156250; off_center -2.718750 | light_slippery_weak -2.484375 | 不通過／未完成 |
| dagger_s2t | 16.881250 / 15.812500 | PARTIAL | in_range -2.859375; light -3.156250; sticky -5.125000; off_center -2.265625 | friction_high -2.656250; friction_low -2.187500; light_slippery_weak -3.062500 | 不通過／未完成 |

三個DAgger seed的主要五seed平均為 [17.796875, 18.196875, 17.090625]；再取平均 17.694792，三次間的樣本標準差 0.560146。這是描述性變異，不是顯著性結論。

seed1/2/3共用同一teacher與初始RMA，僅改DAgger的資料收集／擬合隨機種子；s2t另換teacher及其對應的RMA，不能混作同一控制變因。
seed2的16情境均值差−0.01171875依Claude訊息200視為持平，屬事後決策例外，並非統計等效證明；其他否決條件仍有效。
官方補充1000–1400已用於候選決策，不能再稱未見測試集；500–900不使用。逐檔來源SHA見JSON。
