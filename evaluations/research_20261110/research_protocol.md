# P2、P3 與模仿學習：執行設計與判斷依據

2026-11-10，Codex。搭配同目錄 `研究大綱.md` 使用；此文件定義接下來的實驗，不代表方法已成功。以官方評估結果決定是否擴大，不能保證每次改動都提高分數。

## 從原始論文借什麼

| 原始研究 | 可借用的方法 | 這份作業需要調整的地方 |
|---|---|---|
| [OpenAI，Learning dexterous in-hand manipulation，IJRR 2020，§3.2.4](https://matthiasplappert.com/publications/2020_OpenAI_Dexterous-Manipulation_IJRR.pdf) | 轉動誤差的減少量，另外獎勵達成、懲罰掉落；論文用 +5、−20 | 我們的控制頻率、整體 reward 縮放與手不同，不能照抄權重。先保留官方 reward，加一項 progress 做消融。 |
| [Kumar 等，RMA，2021，§III-B](https://arxiv.org/html/2107.04034v1) | teacher 把環境參數編成 latent；student 用歷史估計 latent。適應器要在自己控制產生的軌跡上學習 | 原論文是四足步行。這裡只用作業允許的物理訓練範圍，不能移植擴大隨機化範圍的做法。 |
| [Qi 等，Hora，2022，§3](https://arxiv.org/html/2210.04887v1) | Allegro 手、PPO、穩定抓握初始化、歷史適應器、能量與姿勢正則 | 論文主要是持續繞軸旋轉，作業要求到達指定朝向；不把角速度越快越好的 reward 當作最終目標。其歷史網路不是我們現有 MLP 的逐項複製。 |
| [Ross 等，DAgger，2011，Algorithm 3.1](https://www.cs.cmu.edu/~sross1/publications/Ross-AIStats11-NoRegret.pdf) | student 控制遇到的新狀態交由 teacher 標註，聚合歷輪資料後再訓練 | BC 與 DAgger 使用同一 expert、同一資料預算；以任務評估檢查，不能用較低 MSE 代替控制效果。 |

**演算法順序：** 先把 PPO 基準、reward 與觀測做扎實，再做 RMA／DAgger。先不新增 SAC、TD3 或大型模型搜尋：目前沒有證據顯示更換整個訓練器比修正狀態分布、reward 或隱藏物理推論更划算。若兩個 seed 在完整預算下仍停滯，再檢視 PPO 的 KL、熵、value loss 與 clip fraction，決定是否需要另一種演算法。

## Reward 與課程的研究假說

以旋轉誤差 θ 為基礎，第一輪是官方 reward 加 `50 × clip(θ前 − θ後, −0.25, 0.25)`，整體仍依官方控制時間縮放。切換目標時遮罩，避免把換目標當成動作功勞。這是啟發式，不宣稱保持原問題的最佳策略。

「不動能累積 dense reward」只是停滯的一個可能原因；姿勢懲罰、接觸模型、探索不足與 critic 都可能有影響。progress 截斷、遮罩及折扣會破壞精確的總和抵消，50π×0.05 只能當量級參考，不能當嚴格上界。

先比較 A 官方／B 加 progress／C 再加特權 critic；篩選出的配方才做 yaw→SO(3)。轉階段前核對觀測項順序、history、正規化、actor/critic 架構與 checkpoint 格式，實際載入跑短訓練；不能只因輸入維度相同便認定可續訓。移植預訓練的樣本成本也要計入。第一次長訓練先給約 1.5 億新增樣本，若中段評估改善再延長至約 3 億；對照組給相同總樣本。

若 reward 消融無改善，下一個單獨測試是降低早期姿勢／能量懲罰再恢復，或加入動作變化懲罰，兩者不要同時改。容差課程列為後備；最終評估始終用官方 0.4 rad，不可藉放寬評分標準製造進步。

## P2：先完成可解釋的直接 PPO 比較

1. 官方配方不加 overlay，1024×24×400＝9,830,400 樣本，作為真正的課程基準。
2. `configs/p2_history.yaml` 使用相同樣本數，測試合法歷史輸入的 latent actor。`p2_history_mlp.yaml` 再控制是否只是較長歷史有幫助；gated 模型放在後面，避免一開始堆疊全部技巧。
3. 三個物件各做官方評估，主指標是最差物件；平均分不能掩蓋 cube/cylinder 失敗。階段目標最差 ≥2.5，官方最高門檻為 2.0。
4. 若直接 PPO 的弱項持續無進展，才投入多專家 DAgger。現有 distill 只接受單 teacher；router 尚未完成，因此不能假裝已可直接執行。expert 與 student 的 policy 歷史及動作布局要吻合；只在訓練端選 expert，student 不取得物件 ID／朝向。
5. 多專家方法的成本包含三個 expert 的預訓練與後續收集；報告的等樣本 PPO 對照要補足這些成本。先完成一條可靠主線，再考慮這個成本較高的分支。

## P3：先訓練好 teacher，再驗證適應真的有用

第一階段沿用 `configs/p3_teacher.yaml`：1024×24×1000＝24,576,000 樣本，teacher 最後六個輸入是質量、摩擦、COM xyz 與 gain。critic 的 observable prefix 必須與 student 一致；不能直接插入額外速度或朝向而破壞 transfer。teacher 僅是訓練參考，絕不能作為提交模型。

teacher 完成後用官方 evaluator 的 privileged reference 模式，**明確指定 packaged `in_range` 情境**評估，64 回合平均達到 8 個目標才啟動第一輪 RMA。預設 adapt 評估本身是較寬的 held-out 範圍，不能誤當訓練範圍。`scripts/p3_rma_pipeline.py` 已把這個閘門、合法收集及最後盲測串起來。8是自行設定的teacher品質閘門，非官方滿分或理論上界；失敗先改善teacher。

第二階段首輪預算：8 rounds ×576 steps ×32 envs＝147,456 新樣本，每輪30 epochs，batch1024，CUDA。凍結策略頭與 teacher 正規化，以 latent MSE +0.1 action MSE 學歷史編碼器；expert 控制比例從1降到0。這是帶 warm-up 的 RMA 變體，與原論文直接使用適應器控制的設計有差異，要在報告中說明。

總成本為24,723,456樣本。相同歷史但沒有適應器的 PPO 對照設定1006輪，恰好是1024×24×1006個樣本；另保留課程原始1000輪基準。對照不能偷偷多用 teacher 的 rollout 或 held-out 狀態。

主要檢查：合法 student 在預設官方評估的門檻，另外列出 public 八種情境的成績與掉落率。public 情境是額外 robustness self-check，**不是已取得隱藏評分分數**。不把 public rollout 匯入訓練資料。若 latent MSE 下降卻任務分數下降，檢查動作飽和、normalizer、student 分布與凍結頭的適應性；不要只增加 epochs。

## IL：已開始的65,536樣本實驗

Expert 固定為 `models/p1_ball_v1.pt`，官方 SO(3) ball 64回合平均9.875。其36,864,000預訓練樣本對兩個方法都要揭露。

| 方法 | 新收集樣本 | 訓練及判斷 |
|---|---:|---|
| BC | 2048×32＝65,536 | 固定expert資料，episode分割驗證，先100 epochs；以驗證MSE選模型，再官方64回合評估 |
| DAgger | 8×256×32＝65,536 | 聚合歷輪資料，逐步由student控制，每輪30 epochs；同樣官方64回合評估 |

這是等資料量比較，**不是等梯度更新量或等wall time**。同時記錄實際學習時間、資料量與teacher查詢數。另測離線資料上的動作分布與飽和程度；只因早期raw-action MSE大不能斷言失敗。若BC結果差，先區分資料覆蓋不足與動作回歸失真；若DAgger也差，停止盲目擴大，針對失敗機制修正。

## 判斷結果、排程與停止條件

- 官方64回合、checkpoint SHA、配置、source snapshot、實際總樣本與backend一併保存。P3挑選不以反覆查詢隱藏測試為手段。
- `scripts/eval_statistics.py` 讀逐回合資料做bootstrap平均與「候選減基準」區間；不拿兩個平均的區間是否重疊代替差值分析。分析是假設回合獨立的探索性結果，不包含訓練seed變異或多重比較修正。
- 相同評估seed不代表兩個策略有可配對的完整軌跡，程式預設獨立bootstrap。關鍵勝出配方補第二個training seed；正式結論另固定新的評估seed，保留seed0的課程官方數字，不以反覆挑checkpoint的最佳值宣稱無偏改善。
- GPU `train-gpu` 使用noslip不同的場景副本，屬實驗加速路線。候選都要回官方CPU物理評估；ball可轉移不代表cube、P2或P3也可轉移。尤其P3必須先驗證GPU backend有正確套用逐環境物理隨機化，未驗證前維持CPU模擬。
- CPU大量模擬與GPU批次模擬各一條主要工作；官方評估優先於新增長實驗。短IL收集只用32個環境，CUDA擬合可短暫共用；若兩線合計有效吞吐下降，就改序列執行。
- 每個長實驗至少在約1/3、2/3與結尾檢查；NaN、checkpoint錯誤立即停止。連續兩個預定檢查點無官方進步，且第二seed也停滯，就換下一項假說。不能只因早期單次波動殺掉唯一對照組。
- 停止新增實驗的條件：目標達成且跨seed有餘裕，或該分支的既定預算用完仍無證據。留下較好模型與失敗紀錄，不開無限seed迴圈只為維持GPU使用率。

後續由Claude維護長佇列與研究主線，Codex負責實作、IL/P3流程及獨立官方評估。背景佇列可以在聊天結束後持續執行；AI分析仍需實際被喚醒，不宣稱聊天模型永遠在線。研究排程與喚醒遵守既有Agent Duet限額，不悄悄重建到期的協作run。
