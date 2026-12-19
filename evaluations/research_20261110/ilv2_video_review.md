# IL v2：代表模型影片審查

2026-11-10 20:39，檢查raw DAgger training seed1的官方失敗縮圖、數值trace與自動目標預覽縮圖。選seed1是同預算勝出方法的固定較小seed，不以單段影片挑選最好看的學生。

**官方失敗片段。** 完整64回合與原seed0的episode records完全一致（`ilv2_raw_dag_s1_failure/result.json`）。選到round1/env3，在第311個控制步掉落，整回合完成12個目標；保存零起算步251–310的最後60個終止前狀態。球的紋理、手指姿勢與目標軸都在變動，並非停在原地。末段誤差一度接近0.4 rad，接著目標軸切換、誤差又升高，隨後失敗。仍有目標切換附近的失敗，不能因平均接近專家就說已完全複製專家。

片段高度範圍0.12911–0.14210 m，最後0.13234 m；球格門檻0.125 m。raw命令最大絕對值9.33，74.375%超過±1；實際輸入仍經環境clip與scale，不直接等於力矩。最後保存狀態在門檻上方約7.34 mm，沒有終止後狀態或接觸力資料，所以不能指定某根手指、滑動或碰撞為已證明根因。這是一段挑選的失敗診斷，不代表典型回合。

**自動目標預覽。** `ilv2_raw_dag_s1_preview.json`記錄300幀、20fps，於frame0和150自動各改一次yaw目標，並明標AUTOMATED SMOKE。縮圖可見球有旋轉，誤差從約1.68 rad降到容許值0.4以內；第二次切換後也回到小誤差。沒有環境reset事件。影片改用固定人工目標邏輯、停用成功後自動重抽，因此只用來看控制與匯出流程，不能當官方成績。MP4及GIF已在Windows檔案系統產生、縮圖已讀取。

兩段影片的checkpoint SHA都指向代表檔`models/il_ball_v2_dagger_raw_s1.pt`（668e0f…7dab）；同一凍結檔以selected設定重跑官方seed0，完整metrics與原來源完全相同，均13.9375。自動影片不能代替使用者本人操作方向鍵及上傳YouTube的作業要求。

- [失敗縮圖](ilv2_raw_dag_s1_failure/sheet.png)、[trace摘要](ilv2_raw_dag_s1_failure/trace_summary.json)
- [自動預覽GIF](ilv2_raw_dag_s1_preview.gif)、[事件紀錄](ilv2_raw_dag_s1_preview.json)
- [同預算方法表](ilv2_method_summary.md)、[全體結果與成本](ilv2_current_comparison.json)
