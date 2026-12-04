// DB 检测后处理：复刻 paddlex DBPostProcess(box_type="quad", score_mode="fast")。
//
// 参数与官方配置一致：
//
//	thresh=0.3  box_thresh=0.6  max_candidates=1000  unclip_ratio=1.5  min_size=3
//
// 流程（boxes_from_bitmap）：
//
//	mask = pred > thresh
//	contours = findContours(mask*255, RETR_LIST, CHAIN_APPROX_SIMPLE)
//	对前 min(len,1000) 条：
//	  points, sside = get_mini_boxes(contour)        sside < 3 跳过
//	  score = box_score_fast(pred, points)           score < 0.6 跳过
//	  box = unclip(points, 1.5) → get_mini_boxes     sside < 5 跳过
//	  缩放取整：max(0, min(round(box*dest/size), dest))，round 为**银行家舍入**
package lumen

import "math"

const (
	dbThresh        = 0.3
	dbBoxThresh     = 0.6
	dbMaxCandidates = 1000
	dbUnclipRatio   = 1.5
	dbMinSize       = 3
)

// DetBoxes 复刻 boxes_from_bitmap，返回整数坐标的四边形（以 float64 承载）。
// pred 是 det 输出 [h*w] 的 float32 概率图；destW/destH 是缩放前的裁剪图尺寸，
// 返回值已按 dest/size 映射回该坐标系。
func DetBoxes(pred []float32, w, h, destW, destH int) [][4]Pt {
	mask := make([]uint8, w*h)
	for i, v := range pred {
		if v > dbThresh {
			mask[i] = 1
		}
	}
	contours := FindContours(mask, w, h)
	num := len(contours)
	if num > dbMaxCandidates {
		num = dbMaxCandidates
	}

	pf := make([]float64, w*h)
	for i, v := range pred {
		pf[i] = float64(v)
	}
	// numpy：float32 数组 * 弱类型 Python float ⇒ 全程 float32；标量先收窄成 float32
	ws := float32(float64(destW) / float64(w))
	hs := float32(float64(destH) / float64(h))

	var boxes [][4]Pt
	for i := 0; i < num; i++ {
		points, sside := GetMiniBoxes(contours[i])
		if sside < dbMinSize {
			continue
		}
		quad := points[:]
		if BoxScoreFast(pf, w, h, quad) < dbBoxThresh {
			continue
		}
		expanded := Unclip(quad, dbUnclipRatio)
		if len(expanded) == 0 {
			continue
		}
		box, sside2 := GetMiniBoxes(expanded)
		if sside2 < dbMinSize+2 {
			continue
		}
		var out [4]Pt
		for k := 0; k < 4; k++ {
			// Python：round() 是银行家舍入，且乘法在 float32 下完成
			x := math.RoundToEven(float64(float32(box[k].X) * ws))
			y := math.RoundToEven(float64(float32(box[k].Y) * hs))
			x = math.Max(0, math.Min(x, float64(destW)))
			y = math.Max(0, math.Min(y, float64(destH)))
			out[k] = Pt{x, y}
		}
		boxes = append(boxes, out)
	}
	return boxes
}

// minAreaRectQuad 复刻 CropByPolys.get_minarea_rect_crop 的对齐部分：
// 对 int32 点做 minAreaRect → boxPoints → 按 x 稳定排序 → 重排为 UL,UR,LR,LL。
func minAreaRectQuad(pts [4]Pt) [4]Pt {
	rect := MinAreaRect(pts[:])
	bp := BoxPoints(rect)
	idx := []int{0, 1, 2, 3}
	for i := 1; i < 4; i++ { // 稳定插入排序，key = x
		for j := i; j > 0 && bp[idx[j]].X < bp[idx[j-1]].X; j-- {
			idx[j], idx[j-1] = idx[j-1], idx[j]
		}
	}
	var sorted [4]Pt
	for i, ix := range idx {
		sorted[i] = bp[ix]
	}
	i1, i4 := 1, 0
	if sorted[1].Y > sorted[0].Y {
		i1, i4 = 0, 1
	}
	i2, i3 := 3, 2
	if sorted[3].Y > sorted[2].Y {
		i2, i3 = 2, 3
	}
	return [4]Pt{sorted[i1], sorted[i2], sorted[i3], sorted[i4]}
}
