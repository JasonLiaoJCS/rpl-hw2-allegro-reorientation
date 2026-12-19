# P3 clipped DAgger：要驗證什麼

原本的 full-network DAgger 擬合教師未截斷的動作輸出。失敗軌跡中有很大的 raw action，但本作業的 integrated position action 會先把每一維動作限制在 [-1,1]，再乘上尺度、累加到關節目標，最後限制在關節範圍。因此，教師的 raw action 大小未必對應不同的實際控制量。

若以 $q_t^*$ 表示目前關節位置目標、$s$ 表示每維控制尺度，原始動作映射為

$$q_{t+1}^*=\operatorname{clip}_{joint}\!\left(q_t^*+s\odot\operatorname{clip}(a_t,-1,1)\right).$$

同一狀態下把教師標籤改成 $y_t=\operatorname{clip}(a_t^T,-1,1)$，送進這個動作映射後與教師原本動作等效。這項等效只適用於同一筆教師控制，並不保證訓練出的學生或其後續軌跡等效。

本次讓學生擬合 $y_t$：

$$L=\frac1N\sum_t\|a_\theta(o_t)-y_t\|^2.$$

loss 裡的學生預測 $a_\theta(o_t)$ 保持未截斷，避免輸出超過界線時被 clip 的零梯度卡住。資料檔仍保存原始教師 action；只有擬合標籤轉換，且 checkpoint 的 fit contract 明記 `action_target=clipped`，不能與 raw 的 optimizer 恢復混用。

這是假設：去掉對控制無意義的巨大 raw 輸出幅度，可能讓學生較容易擬合動作方向。但它也會改變回歸問題與誤差分布，可能喪失原本對狀態變化的反應餘裕。因此必須用任務成績與失敗影片判斷，不能拿 raw 與 clipped 的 loss 數值直接比較優劣。

## 固定的對照

與 raw warm-start DAgger 使用相同 teacher、初始 RMA、設定及預算，每組新增147,456筆資料；只改動作標籤方式，從一開始就排定seed1/2。teacher和初始模型的SHA、全部參數、來源及事前決策寫在 [protocol](p3_clipped_pair_protocol.json)。訓練只用官方training range，隱藏物理值不進入student；held-out rollout不回灌訓練。

raw三次主要平均為17.796875、18.196875、17.090625，平均17.694792，三次之間樣本SD約0.560146。依Claude訊息204，clipped兩組主要平均再平均必須嚴格高於18.254937202，且各組各自通過v2的全部公開情境、極端情境及補充驗證門檻，才考慮升級。SD僅當實務餘裕，不解釋為顯著性界線。結果與逐項原因見 [雙seed決策](p3_clipped_pair_review.md)。模型升級還需要來源、影片與乾淨官方grade審查。

程式依據：[原始動作映射](../../src/hw2_dexhand/tasks/allegro_inhand/terms/actions.py)；[監督標籤與loss實作](../../src/hw2_dexhand/student/distill.py)。兩者在本次實驗都沒有修改。
