// PP-OCRv4 推理管线：裁剪 → 检测 → 后处理 → 透视裁剪 → 识别 → CTC 解码。
//
// 每个阶段都与 PaddleOCR 的参考实现逐参数对齐，否则识别结果会在边界样本上翻转。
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
// 裁剪由 Crop 决定，零值（nil）表示整图识别；需要只看某个区域时传
// &Crop{Upper: 0.55, Right: 0.60}，或用 CropFunc 自定义规则。
type Pipeline struct {
	Det Inferencer
	Rec Inferencer

	// Crop 决定参与检测的区域，nil 表示整图。
	Crop Cropper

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

	// 裁剪：与 CropImage/CropFile/DrawLines 共用同一实现，
	// 保证调试导出的就是模型看到的画面。
	crop := src.cropBy(p.Crop)
	if crop.W <= 0 || crop.H <= 0 {
		return &Result{}, nil
	}

	// 缩放：min 模式把短边放大到 limitSide，max 模式把长边缩到 limitSide，
	// 最后四舍五入到 32 的倍数——DB 网络的下采样步长是 32，输入尺寸不是 32 的倍数
	// 会让概率图与原图对不齐。
	in := crop
	ch, cw := crop.H, crop.W
	if ch+cw < limitSide { // 极小的图先补到至少 32×32，否则缩放后会得到 0 宽高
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

	// 归一化到 ImageNet 的均值方差，并转成 NCHW 张量。
	x := resized.ToCHW(1.0/255.0, [3]float64{0.485, 0.456, 0.406}, [3]float64{0.229, 0.224, 0.225})
	pred, err := p.Det.Det(x, rh, rw)
	if err != nil {
		return nil, err
	}

	// 概率图 → 四边形：阈值化、找连通域、每个连通域取最小外接矩形，
	// 再排成阅读顺序（先按 y，同一行内按 x）。
	boxes := SortQuadBoxes(DetBoxes(pred, rw, rh, cw, ch))
	if len(boxes) == 0 {
		return &Result{}, nil
	}

	// 按四边形做透视裁剪，得到每行文字的小图（正立、去倾斜）。
	crops := make([]*Image, len(boxes))
	for i, b := range boxes {
		crops[i] = RotateCropImage(crop, minAreaRectQuad(b))
	}

	// 识别：按宽高比升序，每 6 张一批。同批内补零到同一宽度，才能拼成一个张量。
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
