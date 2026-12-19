# 2026-11-10 首輪研究結果

> **A dated research log.** Entries describe the state at the time they were written; words such as "running" or "waiting" refer to that moment. The final results are in [`report.md`](../../report.md).
>
> **Running the recorded commands.** The commands in these records were run through our local launcher, which is not part of the submission. `tools\hw2.ps1 module M ARGS` is `hw2py -m M ARGS`, `tools\hw2.ps1 eval ...` is `hw2 eval ...`, and `tools\hw2.ps1 train-gpu ...` is explained in [`student/gpu_training/commands.md`](../../src/hw2_dexhand/student/gpu_training/commands.md), where `hw2py` is defined. Absolute paths inside raw logs and evaluation JSON files are the machine paths at the time of the run, kept as recorded.

以下均由未修改的官方 CPU evaluator 評估，seed0、64回合、16環境、每回合最多20秒、成功容差0.4 rad。checkpoint 依訓練預定結尾或離線驗證誤差選取，沒有逐一掃描所有checkpoint後只報最好數字。這是單一training seed的探索性結果，不能宣稱跨seed穩定。

## 球體 SO(3) 模仿學習

固定expert：`models/p1_ball_v1.pt`，36,864,000 PPO樣本，官方平均9.875。三個student都採用 `configs/selected/p1_ball_v1.yaml`，學生架構[256,128]；每組新增65,536筆樣本。artifact_manifest.json保存從原run複製的模型SHA，原始evaluation JSON保留當時執行路徑，沒有改寫成新跑的實驗。

| 方法 | 官方平均目標數 | 掉落率 | 新資料 | 擬合預算 |
|---|---:|---:|---:|---|
| 原始動作BC | 6.46875 | 0.500000 | 65,536 | 100 epochs |
| DAgger | 8.46875 | 0.265625 | 65,536 | 8 rounds，每輪30 epochs、聚合歷輪資料 |
| 截斷動作標籤BC | 8.50000 | 0.109375 | 沿用同一份BC資料 | 100 epochs |
| 截斷動作標籤DAgger（後續新增） | 9.18750 | 0.125000 | 另收集65,536 | 8 rounds，每輪30 epochs、聚合歷輪資料 |

三個模型都越過該格5.0的最高門檻。教師仍是P1較好的已驗證候選；學生模型是IL比較產物，不取代教師。

DAgger相對原始BC的平均差為+2.0，獨立episode bootstrap名目95%區間[0.546875,3.5]。截斷BC相對原始BC為+2.03125，區間[0.71875,3.375]。這些是未修正多重比較、未包含training seed變異的探索性區間；**8.50與8.47不能據此宣稱誰比較好**。同資料量不等於同梯度更新量或同wall time。

### 固定模型後的evaluation seed17複驗

後續固定模型的seed0–4結果需要校正：官方每round以base seed+round_index重設亂數，因此每模型320筆只有128個不同回合、其餘192筆完全重複。舊加權平均7.175/8.63125/8.85是這份重疊表的平均，不能當320次獨立驗證。去重後BC/clipped BC/DAgger平均為7.086/8.594/8.773，掉落率43.0%/10.9%/26.6%；[校正分析](robustness_overlap_corrected/README.md)改以8組round seed做cluster bootstrap。原始記錄與停用的舊分析保留於[歷史結果](robustness_seed0_4/README.md)。下一階段須採互不重疊base seeds，並完成另一training seed，才能擴充穩健性證據。下面seed17不與0–4重疊，排名反轉仍完整保留。

在看過seed0結果後，三個模型全部固定，再指定seed17、各64回合；沒有依seed17結果重新挑checkpoint或訓練模型。

| 方法 | seed0平均／掉落率 | seed17平均／掉落率 |
|---|---|---|
| 原始BC | 6.46875／0.500000 | 8.250000／0.218750 |
| DAgger | 8.46875／0.265625 | 7.515625／0.375000 |
| 截斷BC | 8.50000／0.109375 | 7.859375／0.140625 |

**排名改變，因此不能宣稱DAgger或clipped標籤已穩定優於BC。** seed17下，DAgger−BC差值區間[-2.140625,0.6875]，clipped−raw區間約[-1.6723,0.890625]，都包含0。三個模型在兩組evaluation seed均越過5.0，但仍需要獨立student training seed複驗；這不是已經做了兩個training seed。

`checkpoint_counters.json`由實際checkpoint讀取，確認三個IL模型的總樣本皆為36,929,536、全部actor tensor有限。該檔中的DAgger `tot_time`只計最後一輪擬合，不能當完整DAgger耗時；端到端時間應讀job.json的started/ended，各方法當時共用資源的程度也不同，因此不據此宣稱單純速度勝負。

動作診斷：在BC資料均勻取出的8192筆中，expert原始動作有92.23%超過[-1,1]，絕對值中位數8.10。環境先把動作截到[-1,1]，再積分為關節目標。因此新增 `--action-target clipped`，只改回歸標籤、不改環境、teacher或原資料；預設仍是raw。clipped label是本次實測提出的消融，不能用原始MSE與clipped MSE直接比較勝負。

對照模型：

- `models/il_ball_bc_raw_65536.pt`
- `models/il_ball_dagger_65536.pt`
- `models/il_ball_bc_clipped_65536.pt`

共同成本是expert的36,864,000樣本＋student收集65,536＝36,929,536。BC的同一份資料只收集一次、兩個擬合分支共用；三個實驗成本不能相加時再把同一expert實體訓練重複算成機器總耗用。

重現官方評估（從HW2呼叫）：

```powershell
.\tools\hw2.ps1 eval so3_absolute/ball models/il_ball_bc_clipped_65536.pt --config configs/selected/p1_ball_v1.yaml --episodes 64 --num-envs 16 --out outputs/il_clipped_recheck.json
```

原始訓練指令在HW2 `jobs/il_bc_data_65536`、`il_bc_fit_65536`、`il_dagger_65536`、`il_bc_clipped_65536`的job.json。操作規格及完整預算見HW2 `records/research_plan/P2_P3_IL執行設計.md`。不把任務評估資料回灌訓練。

clipped BC的200-frame控制播放已另存於`previews/clipped_bc_control_preview.mp4`及GIF，附checkpoint SHA與事件metadata。這是自動目標操作的視覺檢查，不是官方評分影片，也不是使用者真人示範。

另以每0.5秒取一張、5×4張的contact sheet檢查：球體維持在指間、紋理朝向改變；第一段誤差約由1.61降至0.06 rad，之後換目標也再收斂，抽樣畫面沒有看到掉落。這不能排除幀間短暫抖動，更不能取代多回合官方評估。檔案為`previews/clipped_bc_control_sheet.png`。

![Clipped BC automatic control preview](previews/clipped_bc_control_preview.gif)

DAgger 另有 `previews/dagger_control_complete.mp4`、GIF、metadata 與 contact sheet。已檢查每 0.5 秒一張的 20 張抽圖：球體持續留在手指間、紋理方向有改變，第一目標誤差約 1.60 降至 0.065 rad；第 5 秒換目標後再次降到約 0.12–0.18 rad。抽圖未見掉落，但後半段仍有姿態和手指位置變化；不能由抽圖判定細微抖動，也不能解釋正式 320 回合約 24% 的掉落原因。下一次行為診斷要針對官方 evaluation 的實際掉落回合取片段，而非只看此短成功片段。

這段是 200-frame、單環境自動控制測試，**不是人類示範或官方成績**。先前雙 GPU 工作競爭期間的 54-frame 片段留在本機紀錄，不混入完整示範。

## GPU物理轉移測試

`yaw_absolute/ball`，C配方（progress＋非對稱critic），4096×24×300＝29,491,200樣本。GPU物理使用移除noslip的副本，並非官方CPU物理的完全等價替代。最後模型回官方CPU評估得到23.50、掉落率0.140625；模型為 `models/yaw_ball_gpu_C_v1.pt`，配方為 `configs/selected/yaw_ball_gpu_C_v1.yaml`。mean bootstrap區間[21.171875,25.765625]。

model150的9.140625只是一個較早進度點。它和最終模型的差異是**同一條訓練曲線**，不是等樣本量A/B消融。這是yaw結果，不能當P1 SO(3)成績。

GPU cube C在第140輪取樣時，環境2721的obj_linvel變成NaN，程式正常報錯停止；最後完整checkpoint為model100。該checkpoint官方yaw cube平均1.171875，但僅用9,928,704樣本，不能當300輪完整結果。

另開 `s1g_cube_C_dt0025`，sim_dt由.005降至.0025，ctrl_dt仍.05，重新訓練300輪。這次完整完成且沒有NaN；最後model299回官方CPU評估為2.796875，掉落率仍高達0.703125。因此只確認單次穩定跑完並可轉移，不能稱為永久修復或理想接觸穩定性。UniLab原始碼及官方評估保持不變。

同期CPU physics B配方（progress、沒有新增特權critic）完成300輪，官方yaw cube為3.1875。它和GPU C使用不同backend／時間步長／critic，不能把兩者差異歸因於單一技巧。CPU C也已完整完成300輪，官方平均3.421875、掉落率0.703125；B掉落率0.625。C−B平均差0.234375，探索性95% bootstrap區間[-0.875,1.328125]，不足以認定加入特權critic有改善。原始檔與分析為 `s1_cube_C.json`、`s1_cube_C_vs_B_statistics.json`；CPU A完整續訓仍待完成。上述皆為yaw，不是P1 SO(3)。

上述GPU完整執行及官方yaw門檻通過後，已啟動 `p1g_cube_C_dt0025`：**全新SO(3) cube**、C配方、sim_dt.0025、4096×24×1500＝147,456,000樣本。這是先覆蓋P1難題的有上限實驗，不是宣稱C已在消融中勝出。最終official eval固定讀model1499；若中途失敗，不得挑中途checkpoint冒充完整預算。執行中，尚無SO(3)結果。掉落與sim-to-sim差異若持續，再以CPU物理收尾訓練驗證。

## 下一個可執行階段

P2 history＋官方評估、P3 teacher＋品質閘門RMA、等總樣本的P3 history control已加入背景佇列，依賴各自前置工作完成。P3 teacher只在訓練範圍學習，先用packaged in_range的特權reference評估；平均不足8就不做RMA。student的最終官方評估一律移除特權資訊。public診斷不是隱藏評分結果。

新流程通過14項unit tests與11個配置組合檢查；實際弱teacher gate smoke也如預期拒絕啟動adapter。這不代表P2/P3效果已驗證，仍等待完整訓練結果。額外evaluation seed17已完成；獨立student training seed2的BC、clipped BC及DAgger複驗接續排入佇列，每組相同65,536收集預算、同樣的離線擬合規格，固定評估seed0及17。

## 官方失敗回合的影片診斷（2026/11/10）

新增 `student.failure_video`：以只讀觀測包裝官方CPU rollout，保存失敗前的狀態，再離線渲染。兩次64回合實測（未過濾、選擇至少40步的失敗）均與原始 `il_dagger_65536.json` 的**全部episode記錄完全一致**。`dagger_failure_seed0/`、`dagger_late_failure_seed0/` 各含原始結果、MP4、GIF、contact sheet、NPZ與分析JSON。

已看兩份contact sheet並對照trace：

- round0/env15於第6步終止、0個目標。初始物件高度0.125344 m，僅比官方0.125 m門檻高0.344 mm；末個pre-step剩0.193 mm。相同索引的teacher、raw BC、clipped BC分別在14、4、5步失敗，提示初始抓握本身值得檢查。這不是修改官方cache或剔除難回合的理由。
- round0/env7於第284步終止、已達6個目標。最後60幀中，球體在指間轉動、誤差反覆回升，z由0.145661降至0.126926 m，距終止門檻僅1.926 mm；片段最低朝向誤差0.475 rad，未達0.4 rad容差。動畫止於終止步前，沒有顯示落地，不能宣稱接觸力或滑落成因已確認。
- 後者raw action最大絕對值33.35，88.125%分量超過1；環境原本即截斷至[-1,1]後積分到關節目標。這是「原始標籤的尺度是否影響模仿學習」的實驗線索，不能單憑飽和比例判定壞policy。相同索引的teacher/raw BC都跑滿400步、達11個目標，clipped BC卻在3步就失敗；整體較低掉落率不保證每個抓握都比較好，跨policy索引也不是完整軌跡配對。

![DAgger official failed episode, last three seconds before termination](dagger_late_failure_seed0/failure.gif)

據此另開 `il_dagger_clipped_65536`，與raw DAgger相同8輪×256步×32環境、每輪30 epochs、seed1、相同expert；唯一指定方法差異是 `--action-target clipped`。8輪完整跑完，端到端259.19秒，checkpoint實際總樣本36,929,536（含teacher36,864,000），所有actor張量有限。存檔 `models/il_ball_dagger_clipped_65536.pt`，SHA與8輪完成標記見 `il_dagger_clipped_provenance.json`。

官方seed0平均9.1875、掉落率.125；seed17平均8.359375、掉落率.140625。raw DAgger對應為8.46875/.265625、7.515625/.375。兩組方向一致，支持保留此候選；但均值差的探索性95%區間分別[-.46875,1.9375]及[-.46875,2.140625]，仍跨0，尚不能宣稱方法穩定勝出。兩條DAgger的student狀態分布會隨政策分歧；這不是固定資料集的純離線標籤消融。seed1–4另跑作重現/重疊分析，不能當獨立新增256回合；後續要用互不重疊seed與另一training seed確認。長訓練主線保持執行。

四方法的完整[去重校正比較](robustness_overlap_corrected4/README.md)已完成：clipped DAgger去重平均9.2734375、掉落率.109375；整批round-seed bootstrap區間[8.859375,9.640625]。四方法每個只有8個不同round seed共128回合，不能把這個探索區間當跨訓練seed保證。新分支6次官方工作（base seeds0–4及17）的實際命令、模型SHA和成功狀態另存 `il_dagger_clipped_eval_provenance.json`。

新模型的官方失敗影片在 `dagger_clipped_late_failure_seed0/`。再次確認64筆episode與原官方結果完全相同；已看20張抽圖。round0/env5達7個目標，第350步終止；片段中目標軸切換、物件紋理轉動，最後球體高度由.145916降至.128264m，距門檻剩3.264mm。仍有較晚失敗，沒有宣稱問題全解決。該片段raw action超界比例20.3125%，最大2.283；它與舊片段是不同env/目標軌跡，不能據此推導整體動作幅度改善或因果。相同env索引raw DAgger反而跑滿400步達11個目標；新方法不是每個回合都贏。

## Clipped DAgger：不重疊評估確認

固定training seed1模型，再評估base seeds0、100、200、300、400，各64回合。原始job參數已核對seed及模型SHA，五個工作皆成功完成；320筆對應20組round seed，沒有重複回合。每組平均如下：

| base seed | 平均目標數 | 掉落率 |
|---|---:|---:|
| 0 | 9.1875 | 12.50% |
| 100 | 8.640625 | 15.625% |
| 200 | 8.59375 | 15.625% |
| 300 | 8.609375 | 7.8125% |
| 400 | 8.828125 | 9.375% |

合併平均8.771875，掉落率12.1875%；整組round-seed cluster bootstrap探索性95%區間[8.4125,9.11875]。五組平均與區間下界都超過內部6.0目標，但這仍只證明這一個已訓練模型在所測分布表現良好。已啟動相同expert與65536收集預算的student training seed2複驗；兩個student seeds共用同一expert，不能寫成兩次獨立expert訓練成功。

來源與方法：`il_dagger_clipped_disjoint_audit.json`、`il_dagger_clipped_disjoint_provenance.json`及四份新增原始JSON。分析器 `scripts/eval_seed_audit.py` 依(base seed+round,env)核對重複，若同key的記錄不同會報錯；scorer JSON沒有seed欄位，必須同時核對原始job參數，不能只相信檔名。

### 第二個student training seed確認

student seed2同樣8×256×32=65,536新增樣本、每輪30 epochs，端到端290.53秒完成。8輪完成標記與模型SHA均核對，全部actor張量有限，實際checkpoint總樣本36,929,536（含共用expert）。模型為 `models/il_ball_dagger_clipped_s2_65536.pt`，SHA `8b14a4afe4822b70e044cfdd30161e287520447af5b52d144c275c499050236b`。

| student training seed | base0 | base100 | base200 | base300 | base400 | 合併平均 | 掉落率 | round-seed cluster探索性95%區間 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 9.1875 | 8.640625 | 8.59375 | 8.609375 | 8.828125 | 8.771875 | 12.1875% | [8.4125,9.11875] |
| 2 | 8.515625 | 8.765625 | 8.3125 | 9.015625 | 8.40625 | 8.603125 | 14.0625% | [8.2625,8.90625] |

兩個student各有320個不重複回合、20組round seed；各base mean及條件區間下界皆超過內部6.0目標。這是同一expert下兩次student訓練的重現證據，不是兩次獨立PPO expert訓練；兩個模型也使用相同評估情境，不能稱640個不同初始情境。不能只由這個表宣稱優於所有IL方法或保證未知情境滿分。

seed2失敗錄影在 `dagger_clipped_s2_late_failure_seed0/`，64筆episode記錄再次與原官方seed0完全相等。已看20格抽圖（18格有影像）：round1/env8完成1個目標、在第55步終止，換目標後高度下降；末個pre-step z=.126029m，距.125m門檻剩1.029mm。片段不含真正終止或落地畫面。影片顯示仍有掉落限制，不能寫成抓握問題已全部解決。

原始五個official JSON、`il_dagger_clipped_s2_disjoint_audit.json`、`il_dagger_clipped_s2_eval_provenance.json`、checkpoint metadata和訓練provenance均已保存。這完成此IL候選的內部數值與看片驗證；P2/P3、完整作業報告及最終提交驗收仍另行完成。

## P1 SO(3) cube提交候選：p1_cube_v1

GPU physics全新訓練1500輪完成，實際checkpoint計數147,456,000樣本、iter1499、actor張量有限。模型封存為 `models/p1_cube_v1.pt`（SHA bb4050b9593e40b4e286de5242c4628568353d10176419c4167c3ddfda532b17）。`configs/selected/p1_cube_v1.yaml`逐byte複製自官方seed0評估工作的pinned config；官方評估仍固定CPU物理。

| base seed | 平均目標數 | 掉落率 |
|---|---:|---:|
| 0 | 5.65625 | 28.125% |
| 100 | 5.15625 | 28.125% |
| 200 | 6.296875 | 17.1875% |
| 300 | 5.75000 | 20.3125% |
| 400 | 5.828125 | 17.1875% |

320個不同回合、20組round seed，合併平均5.7375、掉落率22.1875%；cluster bootstrap探索性95%區間[5.362421875,6.10625]。五組平均及區間下界都超過cube官方最高級距1.5及內部1.8目標；目前只有一個training seed，第二個已排程，尚不能宣稱完整重訓穩健性驗收。五個工作已核對相同checkpoint/config SHA與原始seed參數，見 `p1_cube_v1_eval_provenance.json`、`p1_cube_v1_disjoint_audit.json`。

失敗影片 `cube_v1_failure_seed0/`：加入只讀觀測後全部64筆episode與原official結果完全相同。已檢查20張抽圖，選中round0/env14，完成1個目標後在第75步（3.75秒）終止。圖中方塊持續轉動，後半段呈角落朝下並往畫面右側傾移；末段高度下降，最後pre-step z=.106269m，距.105m門檻僅1.269mm。片段z曾上升到.153074m，不能描述成整段單調下沉；也沒有接觸力資料，不能判定是哪根手指失力。影片不包含終止瞬間。

全部320回合共71次掉落，其中10次在40步內，52次已完成至少1個目標才掉落（`p1_cube_v1_drop_breakdown.json`）。單一失敗影片不能代表其餘70次，但這支持測試高度餘裕或換目標後穩定性的訓練獎勵假設。仍須以相同預算做對照，避免高度獎勵再次鼓勵「拿著不轉」。yaw cube約70%的掉落與本SO(3)模型22.2%屬不同任務和預算，不能當作公平的改進幅度。

互動工具審查：`viewer.set_texts`在`viewer.lock()`外呼叫，已核對安裝版本支援單tuple；改用公開success_tolerance_rad與正確的<=文字。原生視窗6秒無按鍵回歸測試正常exit0、產生18幀並自行關閉，抽圖看見粗目標軸與細目前軸；這只驗證未再死鎖，沒有證明互動效能達20FPS。`previews/interactive_axes_review_0404*`為無人操作的回歸證據，不是人類示範影片。

## 06:00 P2/P3恢復與GPU正式分支

`p2g_probe`、`p3g_probe`其實都完成30輪，checkpoint model29各有2,949,120樣本且actor有限；`p3_base_official`的model399也完整保存9,830,400樣本。P3原始失敗堆疊位於訓練結束後的`play_ppo`，錯誤解析到舊P1 run的model6；該來源run的policy群組與目標P3不符。原始P3訓練run_config已正確為actor:[actor]、critic:[critic]、env.critic_observation_group=critic，並非訓練時讀錯群組。P2結尾播放則找錯log root而警告、exit0。原始failed/blocked歷史不改寫。

用官方CPU evaluator直接載入P3 model399，得到5.0625、drop50%、公開計分格tier1。追加8個診斷情境：in_range5.265625、light5.1875、heavy4.0、slippery4.75、sticky6.265625、off_center4.5625、weak_motor5.96875、strong_motor4.296875。這些是baseline診斷，尚未達8.0最高門檻，也不是隱藏情境分數。原始JSON為`p3_base_recovered{,_public}.json`。

`configs/p3_gpu_probe.yaml`只顯式指定合法group mapping與`training.no_play:true`，保留官方training-range事件；重新GPU訓練30×1024×24=737280樣本正常exit0、model29有限。這驗證路徑可用，沒有更動UniLab或評分器。原4,096-env P3探針約115.50訓練秒收集2,949,120樣本，新1,024-env約115.04秒收集737,280樣本；批次吞吐差異值得後續量測，不能僅因改GPU就宣稱所有設定加速。

CPU P3的teacher/RMA/history control已改依賴成功的`p3_base_recovered_eval`、由blocked恢復pending；原producer仍保留failed。queue變更先完整備份，保留CPU P2 history/MLP/gated優先順序。新GPU P2 baseline與history各1500×1024×24=36,864,000樣本，最終都讀model1499，排在原P1 cube seed2前；CPU 400輪對照保持原樣。只能把同預算36.9M兩條GPU分支作正式等樣本比較，不能拿history1500輪對CPU baseline400輪宣稱公平。

GPU P3 teacher排在P2 GPU history之後，維持1024×1000×24=24,576,000樣本與原CPU版相同；其RMA另接既有品質閘門pipeline，採允許訓練範圍收集。teacher訓練時可讀critic特權，提交student仍blind。teacher與RMA目前僅排隊，不能寫成已有結果。詳見`p2p3_probe_counters.json`、`p2p3_recovery_provenance.json`、`cylinder_and_fixed_probe_counters.json`。

### P2官方baseline分物件結果

| 物件 | 平均目標數 | 掉落率 |
|---|---:|---:|
| ball | 2.8125 | 59.375% |
| cube | 1.25 | 7.8125% |
| cylinder | 1.21875 | 9.375% |

multi父結果的metrics及score已取最差物件，不是三物件平均。因此baseline分數為最差cylinder 1.21875、tier2。原始`p2_base_official.json`與摘要`p2_base_official_parts.json`均保留。GPU30輪探針的最差值0.328125，只確認checkpoint可由官方載入，不代表短訓練已達效果要求。

## P1 cylinder候選：t1_all

兩者同樣39,321,600收集樣本，官方base seeds0/100/200/300/400各64回合，均為320不同回合、20組round seed。

| 配方 | 五組平均目標數 | 合併平均 | 掉落率 | cluster探索性95%區間 |
|---|---|---:|---:|---|
| t1_big | 3.4375 / 3.078125 / 3.609375 / 3.90625 / 3.765625 | 3.559375 | 49.375% | [3.296875,3.828125] |
| t1_all | 4.71875 / 4.421875 / 4.4375 / 4.609375 / 4.3125 | 4.5 | 35.3125% | [4.246875,4.753125] |

選用每組均較高、觀察掉落較少的t1_all為候選：`models/p1_cylinder_v1.pt`、`configs/selected/p1_cylinder_v1.yaml`，模型SHA16b301b26cd8d32a7edb842f585490ce68890f337326a94b3ef8ec9fb43f8b98，config逐byte取自原eval pinned副本。兩者收集量相同但PPOepochs/minibatches不同，不能當相同梯度計算量；all也是多項技巧的複合配方，不能把差異歸因單一reward。此五seed表同時用於選擇，不能冒稱獨立的優越性確認；仍只有一個training seed。排隊的C2使用配方C，並不是all的第二個訓練seed。

`cylinder_comparison/`保留10份raw結果、原始job/seed/checkpoint SHA核對與兩份cluster分析。實際失敗影片`cylinder_v1_failure_seed0/`全64筆episode與原official相同；已看20張抽圖：env12完成1goal後在第100步（5秒）終止，換目標後持續轉動，後段向畫面右方傾斜並下降；z最高.129208、末個pre-step .105325，距.105門檻剩.325mm。沒有接觸力或真正終止狀態，不能判定哪根手指失效。此限制已記錄，依目前研究決定優先推P2/P3，沒有另加P1高度reward實驗。


## 11-10 08:26 Codex：P2 選定、P3 RMA 與佇列回歸

### P2：等收集樣本配方比較

下表 seed 0 均為官方 CPU、64 回合，GPU 僅指訓練物理。每格依序為球／方塊／圓柱，父分數是最差物件。

| 配方 | 訓練物理／實際樣本 | seed 0 三物件 | 最差物件 |
|---|---|---|---:|
| history | CPU／9,830,400 | 1.5625／1.5／1.375 | 1.375 |
| history MLP | CPU／9,830,400 | 1.234375／1.25／1.125 | 1.125 |
| gated | CPU／9,830,400 | 1.5625／1.375／1.375 | 1.375 |
| 官方 baseline 長訓練 | GPU／36,864,000 | 10.203125／5.859375／5.8125 | 5.8125 |
| history 長訓練 | GPU／36,864,000 | 8.046875／3.40625／4.796875 | 3.40625 |

「增加訓練量比改架構影響更大」至多是初步觀察，CPU400 與 GPU1500 同時改變物理 backend、sim_dt 與樣本預算，不能單獨歸因。GPU baseline 與 history 的收集樣本相同，但網路寬度、歷史、learning rate 都不同，這也是整套配方比較，不是只有 history 一項的因果消融。

兩條 GPU 配方均以 base seeds 0、100、200、300、400 評估，每物件 320 不重複回合、20 個 round-seed 群組。baseline 合併球10.834375／方塊5.31875／圓柱6.09375，最差合併值5.31875，joint cluster 探索性95%區間[4.871875,5.753125]；history 對應8.18125／3.353125／4.66875，最差3.353125、區間[3.003125,3.7]。兩組每個 base seed 的最差值均超過內部2.4。

依預定較高 CI 下界選 baseline，封存 `models/p2_v1.pt`（565ca639…9482），config 由原 run_config 的完整 algo 與必要欄位重建，沒有假稱原本存在 overlay。選擇用過這些 seeds，區間不代表獨立優越性確認，也未涵蓋 training-seed 變異。`scripts/multi_seed_audit.py` 在每次 bootstrap 內先聯合抽樣三物件的 round seed，再取最差平均，不能把不同 seeds 的最差物件拼成同一分布；三項回歸測試通過。

新 `p2g_base_4096_long` 用相同 seed1、4096×1500×24，計畫147,456,000樣本；是加大預算分支，不是第二訓練 seed。明確依賴 P3 GPU teacher，cylinder 明確依賴此 P2，cube_s2b 再依賴 cylinder。新增最終 model1499 官方評估。原 pending queue 先備份至 `records/research_plan/queue_priority_20261110_0830`，未更改正在跑的訓練。

### P3：特權 teacher → blind RMA student

CPU teacher 實際24,576,000樣本，官方 in_range 品質閘門15.765625，通過8。RMA 只在允許 training range 收集147,456筆，含 teacher 成本合計24,723,456。student 不讀物理取樣值，模型 `models/p3_rma_v1.pt`（668cb2cb…c0db），config 逐 byte 取自 pipeline 的 student overlay。

預設官方 base0／100／200／300／400分別10.46875／11.515625／10.203125／10.640625／9.390625，合併10.44375，掉落47.5%，round-seed探索區間[9.584375,11.2375]。全數超過官方公開門檻8；但 seed400 及區間下界仍低於內部9.6，尚未完整達到內部安全餘裕，且只有一個 training seed，不能保證隱藏情境穩過。

| 公開診斷 | in_range | light | heavy | slippery | sticky | off_center | weak_motor | strong_motor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| goals/ep | 12.65625 | 15.65625 | 9.21875 | 11.328125 | 16.484375 | 11.734375 | 11.828125 | 13.265625 |

這八格是公開診斷，不是 hidden relative grade；heavy 最弱，也低於內部9.6。實際失敗片段64回合與官方逐筆相同，已看抽圖：env4第51步終止前完成2目標，後段高度變化，最後pre-step z=.130710m，離.125門檻5.710mm。沒有真正terminal狀態或接觸力，不歸因某指或宣稱全程慢慢下沉。

GPU teacher4096仍在訓練，之後走相同 in_range 閘門與 blind 蒐集流程。load_policy 不載入 optimizer/critic，資料蒐集固定32env、閘門16env，不依賴 teacher 訓練批次；現成4096-env probe 已以16env成功載入並跑16回合。這是相容性證據，尚不是新 privileged teacher 的完整驗收。新 teacher 計畫98,304,000樣本，不能與 CPU teacher24,576,000的對照宣稱等預算；原 CPU RMA 與 CPU history_control 保留等樣本對照。

### 工具與資源

queue 在「本 tick 更新完狀態後、producer 才完成」時，容量讀 job.json 已空閒，依賴卻讀舊 queue state，導致後排工作插隊。item_state 對 started 項目查真實 job 終態；修前4項測試2 fail，修後4/4 pass，保留 failed 不能滿足成功依賴。只重啟 runner 載入，訓練子程序未停。Claude 另處理插隊的 cube_s2，第94輪保留 PARTIAL，改排新 s2b，不能算完整第二 seed。

08:22 resource audit -Fix：CPU97%、GPU45%、VRAM10.3/24.6GB、RAM空34.3GB；CPU/GPU線與runner均運作，無殘留重程序；瞬時占用不是全程吞吐。未開新 TensorBoard 或 viewer。所有更動交 Claude 審查；正式報告、第二訓練種子、fresh-clone grade 與本人方向鍵影片仍待後續。


P2候選設定重建後，三物件192筆official episode與原始結果完全相同（p2_v1_config_equivalence.json）。cube實際失敗錄影64筆也與原cube評估完全相同；已看15張實際抽圖（5×4格的最後一列留白）。env13第100步終止前完成2個目標、first_goal_step79；約step81–85間換目標，後段向掌緣傾斜並下降。最後pre-step z=.105515m，距.105門檻.515mm；未保存terminal與接觸力，不歸因某指。MP4/GIF/trace/sheet封存在p2_v1_cube_failure_seed0。


## 11-10 10:15 Codex：P3 v2、等預算對照與 P2 數值診斷

### P3 候選選擇與合規

GPU teacher通過官方in_range品質閘門23.828125；blind student已補base seeds0/100/200/300/400，均64回合、合計320不同回合/20round-seed群組。

| 分支 | 實際總收集樣本（含teacher） | seed 0 | 五組合併 | 掉落率 | cluster探索性95%區間 |
|---|---:|---:|---:|---:|---|
| CPU teacher + RMA v1 | 24,723,456 | 10.46875 | 10.44375 | 47.5% | [9.584375,11.2375] |
| CPU history control | 24,723,456 | 10.546875 | 10.634375 | 49.375% | [9.721797,11.525078] |
| GPU teacher + RMA v2 | 98,451,456 | 17.4375 | **17.5875** | 37.1875% | **[16.421875,18.75]** |

v2五組為17.4375/18.953125/19.09375/17.703125/14.75，全部及區間下界高於內部9.6。依預先訂的較高CI下界準則，封存 `models/p3_rma_v2.pt`，SHA df3d0d5c…7c66；selected config為pipeline student檔逐byte副本，SHA25a07e8e…6f8e。

CPU兩組是相同收集樣本成本的不同流程（RMA含teacher成本），觀察值接近，尚無RMA優越性的證據；不能從單次10.55對10.47就斷言RMA普遍較差。未以CI是否重疊代替差值檢定。GPU分支的teacher多四倍樣本，且training backend不同，提升不能單獨歸因RMA、GPU或batch。這些seeds用於選模，亦未涵蓋第二個GPU teacher訓練seed的變異。CPU teacher_s2/RMA_s2仍跑，不能冒稱已重複v2。

| public診斷 | in_range | light | heavy | slippery | sticky | off_center | weak_motor | strong_motor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 goals/ep | 24.578125 | 25.390625 | 13.71875 | 15.53125 | 25.828125 | 20.5625 | 17.9375 | 23.34375 |

public八格全超9.6，最弱heavy13.71875；不是隱藏情境的relative grade，仍不能保證滿分。原pipeline的seed0/public JSON已含全部八格，因此只補四個default eval，沒有重複八格。

已核對teacher實際run_config的mass[.5,1.5]、friction[.6,1.4]、COM[-.01,.01]、gain[.7,1.3]，八個collection dataset皆使用相同teacher/config SHA、允許training-range標記、32env×576筆、正確累積到147456，觀測/動作有限。compose_student與compose_evaluation的actor合法檢查皆無違規；student actor只讀actor group，未讀取物理特權。teacher讀特權僅限訓練。見p3g_dataset_contract_audit.json、p3_rma_v2_provenance.json及shift159_counters.json。

已看兩支真實失敗影片，兩次完整64回合都與原official逐筆相同。最早env12在第4步掉落、0goal，四幀影片抽圖只有1張實際圖，不能假稱20個時間點；seed0另有4個回合在10步內掉落。另選>=60步的真實失敗：env14第70步完成3goals後終止，60幀影片抽出15張實際圖，可見轉動/換目標，末段高度下降，最後pre-step z=.125141m、距門檻.141mm。早期失敗仍計入統計，沒有因另選晚期片段而排除；未取得terminal/contact，不歸因某指。

### IL 第二個資料/訓練seed

| 方法（同一P1專家） | eval seed0 | eval seed17 |
|---|---:|---:|
| raw BC | 7.265625 | 7.15625 |
| clipped-label BC | 7.796875 | 8.09375 |
| raw DAgger | 7.5625 | 8.890625 |

每個學生每個eval seed64回合，兩組base不重疊，但尚非五seed驗收；這組raw DAgger不是先前已驗收的clipped DAgger seed2。共享專家成本36,864,000、新收集65,536，每個學生記帳合計36,929,536。BC與DAgger optimizer更新/資料分布不同，不能說等計算量，也不將單組排名當普遍優越性。raw JSON/job來源/模型counter分別封存在il_s2_*、shift159_ablation_sources.json、il_s2_counters.json。

### P2 4096 NaN：已定位的範圍與待驗證部分

原job最後完整記錄12,779,520樣本，之後obj_linvel報env2026 NaN；最後可重載model100實際9,928,704樣本且actor權重有限。ObjectView直接gather active body（非0乘NaN的inactive污染）；2026 mod3=1，是cube。reward是abs(lin_vel_w).sum，沒有除法，因此該速度輸入已有NaN。和先前single cube的GPU失穩一致，但缺少故障前物理dump，尚未確定contact/積分/reset哪個先出錯；也不能由1024沒爆、4096爆一次，就認定環境數是根因。原log/config/job備份在本機shift159_20261110，repo有p2_failure_localization.json及checkpoint counters。

新增自有 `student/numerics.py` 診斷reward子類：有限資料逐位維持原公式，遇NaN/Inf或sum overflow，保存最近八次active object位置/姿態/線角速度/target與壞row再中止。沒有nan_to_num，沒有把失敗藏成正常回合，沒有改UniLab、官方reward或termination，也沒有改grading的EVALUATOR_OWNED鍵。CPU/CUDA正常值、NaN/Inf、overflow、證據保存共4項測試通過；CPU實際16env×2輪=768樣本manager綁定訓練成功。這些不代表2048長GPU物理已穩定。

新 `p2g_base_2048_diag` 由零開始、seed1、2048×3000×24，計畫147,456,000樣本，sim_dt保持.0025，GPU線接cyl_all_long_b後。多一倍輪數讓計畫收集量等同原4096×1500，但PPO每輪結構不同，非等梯度計算量。最終官方eval明確讀model2999。尚排隊，吞吐與數值穩定性待實測；沒有宣稱修復完成。

原blocked全留歷史，另排cube_s2c及其eval；兩條新訓練都不對不相關的cyl_b/P2設成功依賴；GPU容量1讓它們排在目前cylinder之後，再依queue順序先P2後cube，避免把「優先順序」錯寫成「成功資料依賴」，使P2再失敗時把不相關P1也全部block。P2 eval仍必須依賴自己的成功producer。舊0192不會被拿去評估不完整model1499。

MuJoCo官方文件將timestep/integrator列為穩定性因素（https://mujoco.readthedocs.io/en/latest/computation/），這支持後續可測方向，不能取代本次故障的實證；本班不更改評分物理，也未做任意reward歸零或終止規則捷徑。

### 本班維護

resource audit-Fix：CPU54%、GPU82%、VRAM15.1/24.6GB、RAM空36.2GB，CPU/GPU線及runner均運作，沒有殘留重程序。未開TensorBoard/viewer，未停止Claude的cylinder或teacher。新增診斷source會產生新snapshot，既有訓練保留原snapshot。bootstrap minimum仍以探索性區間敘述，沒有宣稱其下界必然保守或具普遍coverage保證。


## 11-10 12:19 Codex：圓柱 v2、P3 teacher 種子變異與佇列修復

### 圓柱候選

長訓練model1499實際147,456,000樣本。base seeds0/100/200/300/400各64回合，平均依序6.109375／5.59375／5.375／5.34375／5.65625；320不同回合合併5.615625、掉落50.625%，round-seed cluster探索性95%區間[5.225,6.003125]。v1是4.5、掉落35.3125%、區間[4.246875,4.753125]。依交班預先訂的「平均與區間下界都較高」準則，封存models/p1_cylinder_v2.pt（SHA ad1e9cc0…5927），selected config為原官方eval pinned副本（662c69b9…2699）。

完成目標數增加但掉落更頻繁，不寫成穩定性改善。v1只收集39,321,600樣本，v2多3.75倍，不能當同預算方法優勢；同時用這五組選模，區間非獨立優越性確認。overlay內max_iterations400是原設定預設值，實際train CLI覆寫1500與sim_dt=.0025，完整來源在p1_cylinder_v2_provenance.json。

已看真實失敗影片抽圖：首個錄到的失敗是round0/env1，第151步終止前完成3goals；最後60幀可見圓柱轉動、目標更新，後段向畫面右邊傾斜且高度下降，末pre-step z=.111610m、距.105門檻6.610mm。沒有terminal/contact，不能說哪指失力。預設與min_steps60兩次錄到同一回合，這不是兩個獨立失敗案例；兩次全64ep都與official逐筆一致。第一張sheet按.05秒只抽到前20幀，第二張.2秒含15張實際圖、覆蓋較完整時間；MP4/GIF保留全部60幀。全64另有4步/7步等早期失敗，統計沒有排除。

### P3：固定student種子下的teacher訓練種子變異

每條CPU分支均24,723,456總樣本（含teacher24,576,000+student收集147,456），相同base0/100/200/300/400，每政策320不重複回合。

| teacher seed | student/adapt seed | 五組平均 | 掉落率 | 最低base均值 | cluster探索區間 |
|---|---|---:|---:|---:|---|
| 1 | 1 | 10.443750 | 47.500% | 9.390625 | [9.584375,11.237500] |
| 2 | 1 | 8.456250 | 55.625% | 7.546875 | [7.753125,9.140625] |
| 3 | 1 | 11.781250 | 43.125% | 10.828125 | [11.081172,12.434375] |

三個teacher平均值介於8.45625至11.78125，樣本SD=1.673055；n=3很小，不當母體估計保證。teacher seed2在eval base400為7.546875，低於官方8，不能只拿seed0的8.6875宣稱穩過。teacher seed3五組都高於內部9.6，但仍不取代已有17.5875的GPU v2。這裡是teacher seed變異：run_contract證明student/adaptation seed三條都固定1，不是假裝所有RNG來源都換種子。每政策的clusterCI只描述其評估不確定性，不涵蓋訓練種子母體變異；不同政策共享eval條件，不把全部960列當同一政策的獨立樣本。

s2/s3的teacher實際training ranges與各八輪dataset都經p3_dataset_contract_audit核對；actor/config SHA與最終counter已封存，沒有held-out收集。v2的大teacher是98.3M樣本GPU分支，不能直接用CPU三條判斷其訓練種子變異；GPU teacher seed2及後接RMA已排，student仍固定1，待完成後再比較。

### 維護、資源與尚待完成

CPU於12:01補啟動p1c_cube_C_s2_long，後面排cylinder CPU counterpart，各4096×1500、seed2、training sim_dt=.0025。它們使用CPU物理，和GPU候選不同backend，不冒充相同GPU配方的第二seed；已有GPU cube_s2c仍照排。CPU cube當班約5.5–7k samples/s、早期ETA約7小時，已覆蓋3小時以上工作需求；這是高並行負載下的估計，不是承諾完成時間或效能最佳化。GPU P3 RMA的pending順序調到第二條長CPU之前，只保留teacher資料依賴，以免等待兩條長CPU全完。

P2 2048仍跑，已讀取model1200：實際59,031,552樣本、actor tensor皆有限；當班進度超過1400/3000，尚無NaN。這是部分進度，未宣稱整條穩定或score達標，仍等final2999官方eval。和CPU/eval同時跑時GPU log throughput約14–16k/s，前段31k/s屬不同負載，不能當嚴格速度比較。

測試新入口scripts/run_tests.py：裸venv明確加入此repo的src，workbench保留PYTHONPATH指定的不可變snapshot；兩路4項numerics測試均成功，實際import位置已記錄。補test_goal_progress的標準load_tests hook後，原本被unittest漏掉的5個既有函式測試也加入，完整26項通過；未重裝UniLab或pytest。

0188／0189／0192三個舊blocked項目先備份並核對SHA後移到records/research_plan/queue_retired_20261110_1200；原job/run完整保留，不刪別人的工作。

另外12:11 runner在cmd_start讀job.json時遇瞬時FileNotFound而退出，但原s3_seed400 eval已成功。重啟後queue因同名job存在誤標failed；依真實finished/exit0及64筆結果恢復queue finished，未重跑eval。read_job新增最多5次讀取、4×50ms等待，永久缺檔/壞JSON仍raise，沒有捏造success。修前1pass/2fail/2error，修後5pass；原dependency4項仍全過。root工具與repo備份一致，SHA manifest更新；只停/重啟runner載入，CPU/GPU訓練沒停。底層filesystem瞬時讀取機制尚未直接重現，不能說9P根因已證實。

本班resource-Fix最初回報CPU閒置，已補工作；無其他殘留重程序。新結果與新故障均已記錄，影片、JSON、checkpoint SHA及queue來源都可查。P3 GPU第二teacher分支、GPU cube seed2、P2 final、完整submission/grade與本人影片仍待後續。

用語更正：前一班P3影片的「最早env12第4步」應讀作「首個錄到的失敗（round0）」；全64回合另有更短2步失敗，並未被統計排除。觀察順序不是跨所有round的最短episode排序。

## 2026-11-10 20:41：圓柱 v3、P2 reward 評估與 IL v2

圓柱以官方CPU物理續訓後，五組64回合平均6.66875、最低6.46875、掉落25%，原v2為5.615625／5.34375／50.625%。新增7,372,800樣本，總154,828,800；同時改了物理後端、LR、entropy與batch，不能單因子歸因noslip。新凍結檔與設定是`models/p1_cylinder_v3.pt`及`configs/selected/p1_cylinder_v3.yaml`，舊版保留。clean seed0精確6.625，63項測試、完整官方grade與無runs乾淨Git archive均15/15，後兩者五格完整metrics相同。這是公開五格驗收，不是整份作業滿分或隱藏測試保證。見[比較](p1_cylinder_cpuft_comparison.json)、[影片觀察](p1_cylinder_cpuft_video_review.md)、[來源](p1_cylinder_v3_provenance.json)、[封裝證據](clean_archive_febfcb5_proof.json)。

P2 shaped原評估失敗，是training-only progress reward引用`objects`，官方逐物件場景卻只有`object`。新的評估overlay只去掉reward，三物件actor/obs/action合約相同且合法；五組已重跑成功，pooled最差物件均只有0.909375，遠低於v3的11.08125，故保留v3。[完整比較](p2_shaped_comparison.md)與[修復來源](p2_shaped_eval_repair_provenance.json)保留失敗與實際預算差異。

IL v2共9個學生、45份官方評估完成。同65,536新增樣本下，兩學生training seed平均：BC raw12.85625、BC clipped11.6、DAgger raw13.8515625、DAgger clipped12.359375；共用專家為ball_v2（14.578125）。4倍資料clipped只有一個training seed，均13.853125/drop7.5%，另列，不混入同預算雙seed比較。每學生含專家祖先成本至少147,521,536，不能宣稱只用65k就從零學會。代表模型`models/il_ball_v2_dagger_raw_s1.pt`的clean seed0完整metrics與來源相等（13.9375），只供進階IL重現，不改正式五格。詳見[方法表](ilv2_method_summary.md)、[全體結果與成本](ilv2_current_comparison.md)、[失敗與自動GIF觀察](ilv2_video_review.md)。從零PPO早期存檔及精確65k/262k對照仍依表中的完成狀態解讀，未完成標PARTIAL。

## 2026-11-10：方塊 v2 升級（交班215）

`p1g_cube_all_long/model_1499.pt`凍結成`models/p1_cube_v2.pt`，新舊都收集147,456,000筆。v2五組官方均6.409375、最低5.609375，v1為5.7375、5.15625，五組同seed均提高；這是網路、觀測、reward、discount等複合配方比較，不是單因子實驗或相同計算量。掉落70/320對71/320僅少一回合，不宣稱穩定性明顯改善。

已檢查兩段失敗影片，兩個初始條件都仍可能無法完成首目標，且各有局部行為比v1差；完整資料與縮圖保留。clean凍結模型seed0完整metrics重現6.171875，63項測試、整manifest官方grade15/15；只更新cube格，ball_v2/cylinder_v3/P2v3/P3v2不變。這是公開五格結果，不是整份作業滿分保證。

來源、實際訓練CLI覆寫與限制見[provenance](p1_cube_v2_provenance.json)，[比較表](p1_cube_v2_comparison.md)，[失敗觀察](p1_cube_v2_video_review.md)，[完整grade](grade_cube_v2_215/B11501015.json)。新selected YAML等於原pinned t1_all；要重做完整GPU訓練須另外使用來源job記錄的`env.sim_dt=0.0025 algo.max_iterations=1500`，並指定新的log_dir，不要把YAML的原預設400當成此次實際訓練輪數。

方塊、球與P2的official-physics continuation已由排程另行執行；[checkpoint核對](cpuft_checkpoint_audit_215.json)確認三個parent iter為1499／1499／2999，續訓1200 iterations的最終編號為2698／2698／4198，15個eval目標及依賴皆正確。這不是完成或效果的證據；CPUft結果出來後要比較當時現役模型，方塊目前的基準已是v2。

5088fed乾淨Git archive已在沒有runs/.git的獨立Linux目錄，使用封裝自己的src/model/config實際重算方塊seed0，完整metrics與原地grade方塊格完全相等（6.171875）。其餘四格的8份model/config與全部package source，逐byte等於已驗收的318f88a；三份cache不變。這次archive實跑範圍是方塊，完整五格15/15是前述原地grade；不把兩種範圍混寫。見[archive結果](cube_archive_5088fed_eval.json)與[來源、SHA及範圍證據](cube_archive_5088fed_proof.json)。

## 2026-11-10 22:00班：中途存檔、負結果及IL對照定稿

[五個事先固定pilot](cpuft_pilot_results_220.md)均未達「現役seed0+0.5」門檻，因此不擴大網格、不換模型。方塊正式物理續訓最後均5.521875，低於v2的6.409375，drop86/320高於70/320；已測的中途存檔也沒有救回。詳[失敗分析、原始曲線與影片](cpuft_failure_analysis_220.md)，其中明分實測退步與尚未隔離的探索／reward／物理作用。每個物件不能照搬同一效果。

[圓柱配方第二個training seed](cylinder_second_seed_220.md)均5.45625、原配方5.615625，提供有限的相近量級重複證據，不稱統計等效，且不是CPU續訓改善的第二次複現。保留現役v3。

IL精確樣本PPO的20份官方評估全完成：65k／262k新增樣本的兩training-seed均值為0.0140625／0.021875，仍未學成；65k raw DAgger為13.8515625，專家14.578125。這表示有既有專家的學生可快速取得可用行為，不代表IL在含專家總成本下勝過PPO或PPO已充分調參。每個65k學生的祖先成本147.521536M；從零PPO只有1／4輪rollout更新。見[最終方法表](ilv2_method_summary.md)、[全部15policy網格](ilv2_current_comparison.md)及[75份來源與原始回合獨立重算](ilv2_final_audit_220.json)。

本班沒有修改submission、模型、selected config或src，也沒有重跑相同的完整grade。曲線可由repo內腳本及附帶CSV重繪，不需本機runs或再訓練；目前套件驗證仍沿用專用WSL的固定UniLab環境。

a580413乾淨Git archive在無runs/.git的暫存目錄，已重算75份IL/PPO來源、5個pilot門檻，並從11,133列CSV重繪曲線；PNG逐像素相同。manifest、五模型／設定及全部package source也逐byte等於已驗收的5088fed。本次是研究資料與繪圖重現，沒有新跑grade，見[archive證據](research_archive_a580413_proof.json)。

## 2026-11-11 00:00班：熵對照、IL章節與GPU重現交付

[完整負結果](overnight_results_226.md)及[35份來源的彙總](overnight_comparisons_226.json)記錄球/P2正式物理續訓與方塊熵0、0.01。全部維持既有五格模型。圓柱熵0提前停止未正式評估，不能用std單獨判定失敗；熵0.01待完整五組評估。

[方塊CPU單係數對照](cube_cpuft_ent005_protocol_226.json)只將熵0改0.005，父模型、程式快照、設定及其他覆寫相同，最後2698與五eval已排妥。[P2精確樣本基準](p2_samebudget_protocol_229.json)依助教要求排同GPU模擬器的官方預設PPO，6002輪精確147505152筆，最後6001與五eval；約6.97h的保守估算來自既有v3最後200輪，不包含等待、編譯及評估，也非速度保證。

[GPU訓練交付檔](../../src/hw2_dexhand/student/gpu_training/commands.md)含可攜入口、35份asset副本、noslip diff、SHA與五格來源命令，原工作台入口不改。新增訓練路徑不能直接或間接匯入stress_eval的AST防護測試，以及asset複製不覆寫測試。本班測試共70項通過（包含可攜入口的參數順序測試）；並未宣稱完整長訓練已用新入口重跑。

report.md已補IL方法、PPO對照、祖先樣本成本與限制，並連結既有IL GIF／失敗影片；尚非完整報告。乾淨clone且未安裝GPU模擬器的CPU grade驗收步驟已列入交付清單，尚未執行。

0ea467f的獨立Git archive再核對35份正式結果來源、35個asset副本、官方asset LF雜湊、IL二進位媒體與70測試log SHA皆通過。文字meta／審查文件另核對Git的CRLF/LF轉換後內容相同；這不是新跑grade或獨立CPU環境安裝。詳[封裝證據](delivery_archive_0ea467f_proof.json)。

## 2026-11-11 02:00班：第二training seed與續訓驗證

[完整熵後續表](entropy_followup_235.md)：cube CPU續訓entropy.005均5.84375/min4.96875，仍輸現役；cyl GPU entropy.01均4.7625/min4.484375，drop203/320，也未勝出。方塊CPU兩個熵值的差+.321875探索區間跨0，不能獨立斷言CPU物理是主要退步原因。圓柱熵0仍是提前停止未評的PARTIAL。

圓柱v3再續訓熵0已完整五組：均6.68125/min6.046875/drop69/320。雖平均+.0125、掉落少11回合，最低未過現役6.46875，不升級。[影片與失敗分析](cylinder_cpuft2_video_review_235.md)顯示固定失敗案例在75步內沒有完成目標、誤差維持約1.4 rad後掉落；官方64回合逐筆對齊reference，沒有接觸力根因證據。熵.005的既定分支繼續。

[方塊第二training seed protocol](cube_seed2_protocol_235.json)只改seed1→2，既有Python逐byte相同，1500輪與五個model1499官方評估已排妥，且實際running。P2同樣本基準也持續。完整35份官方來源、checkpoint計數與10個圓柱依賴見[本班資料](shift_235_results.json)。本班沒有改actor、模型、selected、manifest或官方asset，也沒有重跑相同grade。

本班[獨立資料稽核](shift_235_audit.json)以repo內`scripts/audit_shift_235.py`重算7個完整policy網格、35份官方JSON、9個內部連結，並核對錄影的checkpoint SHA、影片SHA及與reference相同的64回合。沒有更動actor或重新跑grade；下一個圓柱分支仍待完成。

07e225d的Git archive已在獨立Linux暫存資料夾實際執行同一稽核程式，沒有本機runs或.git，也通過35來源與影片驗證。所有src、models、selected config與manifest的220個archive項目逐byte等於已驗收的0ea467f；因此本班未重跑相同grade。這不是尚待進行的「未裝GPU模擬器」獨立安裝驗收。詳[封裝重現證據](shift_235_archive_07e225d_proof.json)。

## 2026-11-11 04:00班：候選完整驗收後不升級

[圓柱v4決定與限制](p1_cylinder_v4_decision_240.md)：主五seed均6.7375／最低6.546875，僅比v3高約1%；事先配對的1000～1400補充網格卻為v4均6.696875／最低5.859375，低於v3均6.85／最低6.546875。完整結果交Claude244後，決定保留v3，原manifest逐byte恢復。v4模型、設定、CPU完整續訓鏈、影片及所有正負證據都保留。

v4候選與恢復後v3的manifest都已實跑官方全五格15/15；恢復後圓柱6.625，五格完整metrics逐筆等於既有grade。候選及恢復後兩輪70tests皆通過。前者只是候選載入／評分驗收，不表示模型較佳；真正最後的提交仍是v3。詳[來源與兩個grade](p1_cylinder_v4_provenance.json)、[恢復後grade](grade_cylinder_v3_restored_240/B11501015.json)、[失敗影片觀察](p1_cylinder_v4_video_review.md)。

[training seed重現](training_replications_240.md)：cube第二seed均5.834375/min5.375，未勝v2；cylinder CPUft seed2均6.603125/min6.15625，未勝v3，但仍高於固定GPU parent，提供有限的續訓方向重現。seed1/2/3無撞號，CPU各分支共用parent，不稱獨立完整訓練。0684實際在producer結束後15.4秒啟動，exit0。

`python scripts/audit_cylinder_v4_240.py`能從repo獨立重算40份官方來源、核對模型／影片SHA、三份canonical cache、主／補充數字與兩個grade。見[稽核結果](p1_cylinder_v4_audit_240.json)。P2精確同樣本基準及CPU seed3仍在跑，快照狀態見[值班進度](shift_240_runtime.json)；不把未完成狀態寫成分數。

9b142d3的獨立Git archive已在沒有本機runs/.git的新Linux目錄，實際執行同一稽核程式，40份來源、候選與恢復後兩個grade、影片／模型SHA及三份cache均通過。既有runtime、模型、設定與manifest共182檔逐byte等於07e225d；src既有變更僅訓練指令與job metadata，所有既有Python及官方asset不變。見[封裝重現證據](cylinder_archive_9b142d3_proof.json)。這不是第三次grade，也不是尚待做的「未安裝GPU模擬器」獨立環境驗收。

## 2026-11-11 06:00 班：P2 同樣本比較與 P1 重現

[P2 預設 PPO 對照](p2_samebudget_comparison_250.json)由兩模型各 5 組官方 CPU 評估重算，每個物件各 320 回合。[訓練契約](p2_samebudget_contract_250.json)核對實際模擬器、資產、actor 觀測及每個 checkpoint 的 147,505,152 筆祖先樣本。圓柱平均提升 2.36，掉落由 53.13% 降至 31.56%；跨物件合併後的最弱平均由 11.269 降至 11.081，五組 seed 中最低的官方分數則由 8.109 升至 9.813。兩種指標回答不同問題。1024 環境基準權重隨證據留存，不列入提交清單。[方塊失敗錄影與逐幀檢查](p2_baseline1024_cube_review_250.md)。

[圓柱續訓重現](training_replications_240.md)補齊第一個 GPU 父模型的第三個 CPU seed；[第二個 GPU 父模型](cylinder_parent2_pipeline_250.md)的第一個 CPU 分支也改善父模型，但未過現行 v3 門檻。[P1 結果](shift_250_results.json)收錄球體第二個訓練 seed 主網格，後續依[預先固定的補充網格](p1_ball_seed2_supplemental_protocol_250.json)判定。這一班未變更提交模型。用 `python scripts/audit_shift_250.py` 可從版本庫重算比較表、確認 checkpoint 與錄影來源。

球體補充驗證已完成：[五組配對結果](p1_ball_seed2_supplemental_results_250.json)。候選 14.84375／最低 14.453125／掉落 24/320；現役 14.3375／13.71875／28/320。兩項門檻均通過，提交選擇仍待協調者決定，未做候選的完整 grade 或切換。9eff6cb 的資料稽核亦在沒有本機 runs、沒有 .git 的獨立 Linux Git archive 通過；這不是新的官方 grade。

## 球體 v3 候選驗收

[準備證據](p1_ball_v3_prepare_253.json)記錄原提交清單與兩個球體模型的雜湊。候選只替換球體；[官方五格](grade_ball_v3_253_root/B11501015.json)為 15/15，球體 seed 0 平均 15.46875，另外四格包含 P2 三物件的逐回合資料與前版相同。[驗收記錄](p1_ball_v3_acceptance_253.json)、[影片分析](p1_ball_v3_video_review_253.md)及 [72 項測試](p1_ball_v3_tests_253.json)通過後才切換提交清單。v2 仍為模仿學習的專家。

球體 v3 的[第一次驗收紀錄](grade_ball_v3_253/B11501015.json)保留了從子目錄解析相對路徑時的五格載入錯誤（job 0740，exit 1）。這份 JSON 用於說明路徑問題；[repo 根目錄同一份候選清單的成功結果](grade_ball_v3_253_root/B11501015.json)才對應最終採用的球體 v3。

## 圓柱與方塊的訓練重現

[訓練重現表](training_replications_240.md)新增兩個 GPU 父模型各三組 CPU 續訓，並列出方塊三個 GPU 訓練種子的結果。[原始評估索引](training_replications_258.json)記錄各組逐回合資料的 SHA。各組使用同一套官方 CPU 評估；候選是否升級仍按主網格與補充網格的門檻判斷。

用 python scripts/audit_training_replications_258.py 從版本庫重算兩個圓柱父模型、六條圓柱續訓及三個方塊種子，共 55 份官方來源。見[稽核摘要](training_replications_258_audit.json)。

## P2 第二訓練種子與 SO(3) 延伸

[三模型同樣本比較與 SO(3) 結果](p2_replication_265.json)可用 python scripts/p2_replication_265.py 從 20 份官方 CPU 結果重算。1024 基準的第二個種子與第一個用同配置，各 147,505,152 互動。第二種子的圓柱平均 14.331、掉落 42/320，2048 提交為 13.628、101/320，先前只對第一種子看到的改善方向未重現。最弱物件及逐組最低分另列。

SO(3) 以相同的 2048 PPO 設定學世界座標三維朝向，147,456,000 互動，方塊最弱均 5.103，逐組最低 4.984。附[訓練契約](p2_replication_contract_265.json)、[方塊重播與觀察](p2_so3_video_review_265.md)。兩個新增權重只供重現報告。

目前報告可用 python scripts/p2_replication_265.py --audit 核對表格、權重和 SO(3) 重播。[稽核結果](p2_replication_audit_265.json)。較早的 audit_shift_250.py 對應 9eff6cb 的報告與當時的提交清單。

## P3 yaw 與 SO(3) 的報告證據

[p3_report_273.json](p3_report_273.json) 由官方逐回合資料重算：yaw 標準 held-out 兩套五組結果、yaw 八個公開情境 seed 0（原始與重評逐回合一致）、SO(3) 八個公開情境與標準 held-out 各五組，以及 16 個本地固定壓力情境。SO(3) model 與 [pipeline](p3_so3_pipeline_273.json) 供延伸重現。[SO(3) 失敗影片](p3_so3_video_review_273.md) 與原始 64 回合逐筆相同。

[既有資料的情境向量檢查](p3_latent_validation_273.json) 以最後一輪原驗證回合檢查 frozen student；常數向量取訓練回合均值。結果只說明與 teacher 的向量／動作一致度，沒有用來更新模型。

## 2026-11-15 整理

`p3_candidates_latest.{json,md}`、`p3_official_only_preview.json` 與 `../p3_stress_v1/` 的彙總檔只保留報告用到的候選。[p3_clipped_pair_review.json](p3_clipped_pair_review.json) 記錄的是整理前那份候選表的 SHA-256。

`p3_candidates_latest.json`、`p3_official_only_preview.json` 與 [p3_report_273.json](p3_report_273.json) 是產生當時的快照。檔內的來源 SHA-256 記的是當時的檔案；之後來源檔重新存檔，雜湊會對不上；`p3_candidates_latest.json` 與 `p3_report_273.json` 的數值與重跑結果相同。`p3_official_only_preview.json` 反映當時的評估進度，之後補齊的評估沒有納入。`scripts/p3_report_273.py --audit` 對照的是早期中文版報告的章節標題，不適用於現行英文 `report.md`。
