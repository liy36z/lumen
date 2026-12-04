// PP-OCRv4 推理管线：det → sort → crop → rec。
//
// 与 PaddleOCR 参考实现逐参数一致：检测预处理用 DB 的 NormalizeImage + ToCHW，
// 后处理用 DBPostProcess(box_type=quad)，识别用 6 张一组的批处理 + CTC 贪心解码。
package lumen

import "math"

// 检测预处理默认值。改动这些会直接影响与 PaddleOCR 基线的逐字一致性。
const (
	// DefaultDetLimitSideLen 是检测前的缩放基准边长。
	DefaultDetLimitSideLen = 64
	// DefaultDetLimitType 是缩放基准的取法："min" 放大短边，"max" 缩小长边。
	DefaultDetLimitType = "min"
	detMaxSideLimit     = 4000
)

// Inferencer 是两个 ONNX 会话的最小抽象，便于测试用假实现替换。
type Inferencer interface {
	// Det 输入 1×3×h×w 的 NCHW 张量，返回 h*w 的概率图。
	Det(x []float32, h, w int) ([]float32, error)
	// Rec 输入 n×3×48×w 的 NCHW 张量，返回 n×T×numClass 的 logits 与 T。
	Rec(x []float32, n, w int) ([]float32, int, error)
}

// Pipeline 组合检测与识别。
//
// 裁剪的零值语义是「不裁剪」，即整图识别。水印通常位于画面左下角，
// 调用方按需传 CropUpper/CropRight（例如 0.55 / 0.60）。
type Pipeline struct {
	Det Inferencer
	Rec Inferencer

	// CropUpper 是裁剪下边界的纵向比例（0 表示不裁），CropRight 是右边界的横向比例。
	// 两者必须同时大于 0 才生效，否则整图参与检测。
	CropUpper float64
	CropRight float64

	// DetLimitSideLen / DetLimitType 控制检测前的缩放，零值取默认值。
	DetLimitSideLen int
	DetLimitType    string
}

// Result 是一次推理的产物：识别文本、对应的四边形框（裁剪图坐标）与置信度。
type Result struct {
	Texts  []string
	Boxes  [][4]Pt
	Scores []float64
}

// RecNumClass 是识别模型输出类别数（6625 = blank + 6623 字 + 空格）。
func RecNumClass() int { return len(recDict) + 2 }

// Run 对一张图执行完整的检测 + 识别。
func (p *Pipeline) Run(src *Image) (*Result, error) {
	limitSide := p.DetLimitSideLen
	if limitSide <= 0 {
		limitSide = DefaultDetLimitSideLen
	}
	limitType := p.DetLimitType
	if limitType == "" {
		limitType = DefaultDetLimitType
	}

	// 1. 裁剪：PIL 语义 img[int(h*upper):, :int(w*right)]（半开区间）
	crop := src
	if p.CropUpper > 0 && p.CropRight > 0 {
		crop = src.CropRect(0, int(float64(src.H)*p.CropUpper),
			int(float64(src.W)*p.CropRight), src.H)
	}
	if crop.W <= 0 || crop.H <= 0 {
		return &Result{}, nil
	}

	// 2. DetResizeForTest
	in := crop
	ch, cw := crop.H, crop.W
	if ch+cw < limitSide { // image_padding
		in = NewImage(maxInt(32, crop.W), maxInt(32, crop.H))
		for y := 0; y < crop.H; y++ {
			for x := 0; x < crop.W; x++ {
				r, g, b, _ := crop.PixelAt(x, y)
				in.SetPixel(x, y, r, g, b)
			}
		}
	}
	h, w := in.H, in.W
	ratio := 1.0
	switch limitType {
	case "max":
		if maxInt(h, w) > limitSide {
			ratio = float64(limitSide) / float64(maxInt(h, w))
		}
	default: // "min"
		if minInt(h, w) < limitSide {
			if h < w {
				ratio = float64(limitSide) / float64(h)
			} else {
				ratio = float64(limitSide) / float64(w)
			}
		}
	}
	rh := int(float64(h) * ratio)
	rw := int(float64(w) * ratio)
	if maxInt(rh, rw) > detMaxSideLimit {
		ratio = float64(detMaxSideLimit) / float64(maxInt(rh, rw))
		rh, rw = int(float64(rh)*ratio), int(float64(rw)*ratio)
	}
	rh = maxInt(int(math.RoundToEven(float64(rh)/32.0))*32, 32)
	rw = maxInt(int(math.RoundToEven(float64(rw)/32.0))*32, 32)
	resized := in
	if rh != h || rw != w {
		resized = ResizeBilinear(in, rw, rh)
	}

	// 3. NormalizeImage + ToCHWImage
	x := resized.ToCHW(1.0/255.0, [3]float64{0.485, 0.456, 0.406}, [3]float64{0.229, 0.224, 0.225})
	pred, err := p.Det.Det(x, rh, rw)
	if err != nil {
		return nil, err
	}

	// 4. DBPostProcess + SortQuadBoxes
	boxes := SortQuadBoxes(DetBoxes(pred, rw, rh, cw, ch))
	if len(boxes) == 0 {
		return &Result{}, nil
	}

	// 5. CropByPolys(det_box_type="quad")
	crops := make([]*Image, len(boxes))
	for i, b := range boxes {
		crops[i] = RotateCropImage(crop, minAreaRectQuad(b))
	}

	// 6. 分组识别（按 w/h 升序，每 6 个一组）
	imgW := make([]int, len(crops))
	imgH := make([]int, len(crops))
	for i, c := range crops {
		imgW[i], imgH[i] = c.W, c.H
	}
	groups := RecGroupOrder(imgW, imgH)
	texts := make([]string, len(crops))
	scores := make([]float64, len(crops))
	numClass := RecNumClass()
	for _, grp := range groups {
		maxWh := RecGroupMaxWh(grp, imgW, imgH)
		// 组内每张图独立 resize 后都补零到同一 imgW，因此可直接首尾拼接成 NCHW 批次
		batch := make([]float32, 0, len(grp)*recImgC*recImgH*int(float64(recImgH)*maxWh))
		width := 0
		for _, gi := range grp {
			t, iw := RecResizeNormImg(crops[gi], maxWh)
			batch = append(batch, t...)
			width = iw
		}
		logits, tt, err := p.Rec.Rec(batch, len(grp), width)
		if err != nil {
			return nil, err
		}
		for slot, gi := range grp {
			off := slot * tt * numClass
			txt, score := CTCDecode(logits[off:off+tt*numClass], tt, numClass)
			if score >= recScoreThres {
				texts[gi] = txt
				scores[gi] = score
			}
		}
	}

	return &Result{Texts: texts, Boxes: boxes, Scores: scores}, nil
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
