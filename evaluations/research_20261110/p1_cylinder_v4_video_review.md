# Cylinder v4：凍結模型失敗片段審查

本片使用`models/p1_cylinder_v4.pt`與selected v4設定，官方seed0的完整64回合逐筆等於原始候選評估；凍結checkpoint、config與reference SHA均已核對。已解碼檢查連續時間抽幀，包含最後一個終止前畫面，見[八幀觀察](p1_cylinder_v4_failure240/review_frames.png)及[影片](p1_cylinder_v4_failure240/failure.mp4)。

固定選取規則找到round0/env14，52步內沒有完成任何目標後掉落。保存步0～51的52個終止前狀態。圓柱僅小幅旋轉、傾斜與位移，未出現成功重定向；目標四元數未切換，error由1.599降到約1.408後回到1.460 rad，始終未達0.4 rad門檻。位置高度從0.115171 m降至0.105020 m，最後畫面接近圓柱0.105 m掉落門檻。

同一seed／round／env在v3也沒有完成目標，於100步掉落；v4在這個案例更早失敗。因此這段不能用來證明v4更穩，也不能把主五seed的平均小幅上升解釋成已解決全部卡住情況。兩策略後續狀態會隨動作分岔，這是相同初始化的個案比較，不是始終相同狀態下的控制實驗。

所有trace欄位均為有限值，未見明顯瞬移。raw action最大絕對值14.76，環境仍會clip與scale，不能當成相同大小的關節位移。影片不含終止後reset或接觸力，無法指定手指、摩擦或某次碰撞為根因。診斷片也不是使用者真人方向鍵影片。

主五seed的v4平均6.7375／最低6.546875，略高於v3的6.66875／6.46875；平均只增加1.03%，配對探索區間跨0，掉落由80/320變85/320。依Claude240的主網格決定進行升級驗收，以上不利個案與掉落變化仍完整呈現，補充網格及完整grade另列。

來源：[逐回合與模型證據](p1_cylinder_v4_failure240/result.json)、[trace摘要](p1_cylinder_v4_failure240/trace_summary.json)、[主五seed比較](p1_cylinder_v4_comparison.json)。
