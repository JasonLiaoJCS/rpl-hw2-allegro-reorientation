# P3 極端情境篩檢

> **Running the recorded commands.** The commands in these records were run through our local launcher, which is not part of the submission. `tools\hw2.ps1 module M ARGS` is `hw2py -m M ARGS`, `tools\hw2.ps1 eval ...` is `hw2 eval ...`, and `tools\hw2.ps1 train-gpu ...` is explained in [`student/gpu_training/commands.md`](../../src/hw2_dexhand/student/gpu_training/commands.md), where `hw2py` is defined. Absolute paths inside raw logs and evaluation JSON files are the machine paths at the time of the run, kept as recorded.

這是本機自行設計的評估，不是助教的隱藏測資，也不是隱藏分數的估計。
`scenarios.yaml` 預先固定 16 個情境：六個單一參數端點、四個抽定的質心角落，
以及六種組合。每個策略、每個情境跑官方 CPU evaluator 的 64 回合，
base seed 從 1000 起，每個情境相差 100；四個 round seed 作為 bootstrap 群組。

`protocol.json`、`policies.json` 固定情境、checkpoint、設定檔的 SHA256。
紀錄中的絕對路徑是實驗當時的來源證據；換電腦請 prepare 新 suite，不能竄改舊紀錄。
只要尚有缺項，彙整會標示 PARTIAL。後續加入的候選策略各自獨立評估。

## 解讀

主要看每個策略的 16 情境平均、最差情境，以及每個情境的絕對目標數與掉落率。
這 16 個情境刻意偏重邊界，不代表隨機抽樣下的平均使用情況。

`ignores` 是現有不讀物理值的 PPO baseline，但它訓練時有使用官方訓練範圍的
物理隨機化；不能冒充助教固定物理參考策略的精確複製品。
`reads` 是自己的 GPU teacher，評估時可以讀取物理值；它也可能在範圍外失效。
兩者均不是助教參考策略。

正規化分數是 clip((student−ignores)/(reads−ignores), 0, 1)。分母不為正時
不給點估計。bootstrap 同時重抽三者的完整 round 群組；只要有一次重抽造成
參考排序反轉，區間就標成無資訊的 [0,1]，不能只刪除不利的重抽樣。
每個情境只有四個群組，區間是探索性估計，尚未納入訓練 seed 的變異。

## 執行

從 HW2 PowerShell 執行：

```powershell
tools\hw2.ps1 module hw2_dexhand.student.stress_eval summarize --suite evaluations/p3_stress_v1
tools\hw2.ps1 module hw2_dexhand.student.stress_eval run --suite evaluations/p3_stress_v1 --scenario all_extremes_heavy
```

現有相符結果會保留，不重跑。更換策略須用新的 role 名稱；新增策略用
`add-policy --role NAME --checkpoint PATH --config PATH`，其餘參數同上。
COM 角落事件只允許在 evaluation_scope 中啟動，不能用於訓練。
DAgger 與延遲訓練都使用 compose_student 的原始訓練範圍，不讀取本資料夾的 rollout。

## 目前已確認的弱點

全部不利的組合（質量2.0、摩擦0.4、增益0.5、質心[+.02,−.02,+.02]）下，
RMA v2 平均只有 0.890625 個目標，掉落率 90.625%；teacher 也只有 1.015625。
這顯示問題同時存在於專家策略，不能只歸咎於 student 的 adaptation。
這是觀察到的共同失敗，尚不能單憑此判定失敗的物理成因。

`video_all_extremes_v2` 重現全部 64 回合的 episode records，與原始結果完全相同。
第一個失敗在 round0/env3 的第4步，影片只有四張前終止畫面（0.2秒）；
畫面仍看到物體位於掌上，不能據此斷言是哪根手指失去接觸。
另外錄製較晚失敗的案例，避免只憑短片作因果推論。

`video_all_extremes_v2_late` 另選 round0/env1 的第41步失敗，取得41張畫面，
全部64回合的數據也完全重現。畫面可見物體持續重定向、並逐漸往掌側偏移；
追蹤位置的 z 從0.137962降到最後一張前終止畫面的0.125375公尺。
官方紀錄該回合有1個目標，但 `first_goal_step=0`，起始誤差本來就小於容許值，
不能把這個數字解讀成完成一次困難轉向。第一個目標切換後的誤差下降，
最後仍約0.533弧度，大於0.4門檻，隨後掉落。影片沒有終止後的接觸力與狀態，
所以「弱增益下支撐不足」目前只是機制假說，不當成已證實的因果解釋。
