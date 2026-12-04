// OCR 识别侧预处理与 CTC 解码：复刻 paddlex OCRReisizeNormImg + CTCLabelDecode。
package lumen

import (
	"math"
	"sort"
	"strings"
)

const (
	recImgH       = 48
	recImgC       = 3
	recMaxImgW    = 3200
	recBaseMaxWh  = 320.0 / 48.0 // OCRReisizeNormImg(rec_image_shape=[3,48,320]) 的基准
	recBatchSize  = 6
	recScoreThres = 0.0
)

// RecImageHeight 是识别模型的固定输入高度。推理后端拼张量时需要它。
const RecImageHeight = recImgH

// RecResizeNormImg 复刻 OCRReisizeNormImg.resize_norm_img，返回 (3,48,imgW) 的扁平张量。
func RecResizeNormImg(img *Image, maxWhRatio float64) ([]float32, int) {
	imgW := int(float64(recImgH) * maxWhRatio)
	resizedW := 0
	var resized *Image
	if imgW > recMaxImgW {
		resized = ResizeBilinear(img, recMaxImgW, recImgH)
		resizedW = recMaxImgW
		imgW = recMaxImgW
	} else {
		ratio := float64(img.W) / float64(img.H)
		if math.Ceil(float64(recImgH)*ratio) > float64(imgW) {
			resizedW = imgW
		} else {
			resizedW = int(math.Ceil(float64(recImgH) * ratio))
		}
		resized = ResizeBilinear(img, resizedW, recImgH)
	}
	// resized / 255 → -0.5 → / 0.5，全程 float32
	out := make([]float32, recImgC*recImgH*imgW)
	n := recImgH * imgW
	for c := 0; c < recImgC; c++ {
		ch := resized.Pix[c:]
		for p := 0; p < recImgH*resizedW; p++ {
			v := float32(ch[p*3]) / 255.0
			v = (v - 0.5) / 0.5
			x := p % resizedW
			y := p / resizedW
			out[c*n+y*imgW+x] = v
		}
	}
	return out, imgW
}

// RecGroupOrder 返回识别批次的分组：按宽高比升序排列后每 6 张一组。
//
// 同组内要 padding 到同一宽度才能拼成一个张量，宽高比接近的图 padding 浪费最少。
func RecGroupOrder(imgW, imgH []int) [][]int {
	idx := make([]int, len(imgW))
	for i := range idx {
		idx[i] = i
	}
	ratios := make([]float64, len(idx))
	for i := range idx {
		ratios[i] = float64(imgW[i]) / float64(imgH[i])
	}
	sort.SliceStable(idx, func(a, b int) bool { return ratios[idx[a]] < ratios[idx[b]] })
	var groups [][]int
	for s := 0; s < len(idx); s += recBatchSize {
		e := s + recBatchSize
		if e > len(idx) {
			e = len(idx)
		}
		groups = append(groups, idx[s:e])
	}
	return groups
}

// RecGroupMaxWh 复刻 max_wh = max(320/48, 组内最大 ratio)。
func RecGroupMaxWh(grp []int, imgW, imgH []int) float64 {
	m := recBaseMaxWh
	for _, i := range grp {
		if r := float64(imgW[i]) / float64(imgH[i]); r > m {
			m = r
		}
	}
	return m
}

// CTCDecode 复刻 CTCLabelDecode.decode（is_remove_duplicate=True，ignored_tokens=[0]）。
// logits 是 (T*numClass) 的扁平数组，返回解码文本与平均置信度。
func CTCDecode(logits []float32, t, numClass int) (string, float64) {
	var sb strings.Builder
	var probs []float64
	prev := -1
	for i := 0; i < t; i++ {
		row := logits[i*numClass : (i+1)*numClass]
		best := 0
		bestV := row[0]
		for k := 1; k < numClass; k++ {
			if row[k] > bestV { // argmax 取首个最大值
				bestV = row[k]
				best = k
			}
		}
		if best == prev || best == 0 { // 去重 + 丢弃 blank
			prev = best
			continue
		}
		prev = best
		switch {
		case best == len(recDict)+1:
			sb.WriteByte(' ')
		case best >= 1 && best <= len(recDict):
			sb.WriteString(recDict[best-1])
		}
		probs = append(probs, float64(bestV))
	}
	mean := 0.0
	for _, p := range probs {
		mean += p
	}
	if len(probs) > 0 {
		mean /= float64(len(probs))
	}
	return sb.String(), mean
}
