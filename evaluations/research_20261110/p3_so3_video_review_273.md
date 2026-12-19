# P3 SO(3) 官方評估的失敗回合

依固定規則選出 seed 0、round 0、env 6。此回合在第 66 步掉落終止，完成 0 個目標。重新用凍結權重播放後，官方 64 個回合的資料完全相同。[影片](p3_so3_failure273/failure.mp4) · [GIF](p3_so3_failure273/failure.gif)。

抽幀可見球在指間轉動，後段往掌側位移。最後 60 幀的目標朝向維持不變，最小誤差仍為 2.546 rad，終止前約 3.058 rad；球體高度由 0.1265 m 到 0.1254 m。影片止於終止前，無法從畫面判斷是物理估計失準、動作選擇或某一處接觸造成掉落。[抽幀](p3_so3_failure273/review_frames.png) · [軌跡摘要](p3_so3_failure273/trace_summary.json)。

這個片段顯示有些回合未能接近第一個三維目標。整組 SO(3) 標準 held-out 五 seed 平均 6.900，掉落 161/320。[統計與原始來源](p3_report_273.json)。
