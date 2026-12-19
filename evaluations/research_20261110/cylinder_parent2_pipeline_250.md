# 圓柱：從第二個GPU訓練祖先重現CPU續訓

先前v3與另外兩個CPU RNG分支，都從同一份GPU seed1權重開始。為檢查改善是否只出現在該parent，這次改從已完成的GPU seed2 `p1g_cyl_all_s2_long/model_1499.pt`接同一CPU配方。實際確認parent的seed2、147,456,000筆互動、CPU端原始noslip、256環境×24步×1200輪、lr1e-4及熵0；CPU第一分支使用seed1，最後model2698的累計是154,828,800筆。

| GPU訓練祖先及階段 | 五組平均 | 最低base seed | 掉落／320 | 累計互動 |
|---|---:|---:|---:|---:|
| GPU seed1，v2 | 5.615625 | 5.343750 | 162 | 147,456,000 |
| GPU seed1 → CPU seed1，現役v3 | 6.668750 | 6.468750 | 80 | 154,828,800 |
| GPU seed2 | 5.456250 | 4.968750 | 164 | 147,456,000 |
| GPU seed2 → CPU seed1（t1） | 6.665625 | 6.062500 | 57 | 154,828,800 |
| GPU seed2 → CPU seed2（t2） | — | — | — | 仍在訓練 |

所有完整列使用0、100、200、300、400五組官方CPU評估。第二個GPU祖先接續訓後，平均增加1.209375、最低增加1.09375，掉落從164降到57回合。與第一個GPU祖先的正向變化一致，補足了單純換同一parent之CPU RNG的限制。GPU原run的快照版本差異仍在來源紀錄中，兩個GPU訓練祖先也不足以估計整個配方的普遍training-seed變異。

t1平均接近現役v3、掉落更少，但最低6.0625低於6.46875，平均也略低0.003125；因此未過主網格雙門檻，不排1000～1400、不升級。配方方向重現和替換現役模型是兩個問題。後續t2仍共用這個GPU seed2祖先，完成後另列，不把它算成第三個GPU祖先。

來源：[第二GPU seed原始對照](cylinder_second_seed_220.md)、[本班五組及checkpoint證據](shift_250_results.json)、[parent、配方與CPU物理契約](cylinder_parent2_pipeline_contract_250.json)、[原parent三CPU分支](training_replications_240.md)。
