// Package lumen 是 PP-OCRv4 的纯 Go 复刻：把一张图片变成若干行文字与四点框。
//
// 本包不含 ONNX Runtime 绑定，只定义 Inferencer 接口与全部前后处理（检测预处理、
// DB 后处理、透视裁剪、识别预处理、CTC 解码）。真正跑模型的是
// github.com/liy36z/lumen/ort，它需要 cgo 与 onnxruntime 动态库。
//
// 最省事的用法是直接用 ort 的一站式入口：
//
//	import "github.com/liy36z/lumen/ort"
//
//	eng, err := ort.New(ort.Config{
//		DetModel: "models/onnx/det.onnx",
//		RecModel: "models/onnx/rec.onnx",
//	})
//	if err != nil {
//		return err
//	}
//	defer eng.Close()
//
//	lines, err := eng.RecognizeFile("photo.jpg")
//	for _, l := range lines {
//		fmt.Println(l.Text, l.Score)
//	}
//
// 只想要纯文本时用 TextFile，它把各行按顺序用换行拼接起来。
//
// 零值 Options 表示整图识别，适合通用场景；需要只识别画面某一区域时传 Crop。
package lumen

import (
	"image"
	"strings"
)

// Box 是四点文本框，顺序为左上、右上、右下、左下，坐标相对输入图片。
//
// 声明成 [4][2]float64 的别名，可以直接与已有的坐标数据互换。
type Box = [4][2]float64

// Line 是一行识别结果。
type Line struct {
	Text  string  // 识别文本
	Box   Box     // 四点框，顺序见 Box
	Score float64 // CTC 解码的平均置信度，越低越可疑
}

// Crop 描述只参与识别的区域比例。
//
// 语义与 PIL 的 img[int(h*Upper):, :int(w*Right)] 一致：Upper 是从顶部开始的比例，
// Right 是从左侧开始的比例。例如 {0.55, 0.60} 表示只看画面左下角。
type Crop struct {
	Upper float64
	Right float64
}

// Options 控制预处理与识别。零值表示整图识别 + 默认检测参数。
type Options struct {
	// Crop 为 nil 时整图参与检测。
	Crop *Crop

	// DetLimitSideLen / DetLimitType 控制检测前的缩放，零值取
	// DefaultDetLimitSideLen 与 DefaultDetLimitType。
	DetLimitSideLen int
	DetLimitType    string
}

// Recognizer 把 Pipeline 包成「图进、行出」的接口。
type Recognizer struct {
	pipe *Pipeline
}

// NewRecognizer 用给定的推理后端构造识别器。inf 的生命周期由调用方管理。
func NewRecognizer(inf Inferencer, opts Options) *Recognizer {
	p := &Pipeline{
		Det:             inf,
		Rec:             inf,
		DetLimitSideLen: opts.DetLimitSideLen,
		DetLimitType:    opts.DetLimitType,
	}
	if opts.Crop != nil {
		p.CropUpper = opts.Crop.Upper
		p.CropRight = opts.Crop.Right
	}
	return &Recognizer{pipe: p}
}

// Pipeline 返回底层的推理管线，便于需要原始 Result 的调用方使用。
func (r *Recognizer) Pipeline() *Pipeline { return r.pipe }

// Recognize 识别一张标准库图片。
//
// 返回的行与检测到的文本框一一对应，置信度过低而解不出文字的框会得到空文本，
// 需要纯文本时用 Text，它会跳过这些空行。
func (r *Recognizer) Recognize(img image.Image) ([]Line, error) {
	return r.recognize(FromImage(img))
}

// RecognizeFile 识别一个图片文件，支持 JPEG / PNG / GIF / BMP。
func (r *Recognizer) RecognizeFile(path string) ([]Line, error) {
	src, err := DecodeImage(path)
	if err != nil {
		return nil, err
	}
	return r.recognize(src)
}

// Text 识别一张图片并返回按行拼接的纯文本。没有文字时返回空串。
func (r *Recognizer) Text(img image.Image) (string, error) {
	lines, err := r.Recognize(img)
	if err != nil {
		return "", err
	}
	return joinLines(lines), nil
}

// TextFile 识别一个图片文件并返回按行拼接的纯文本。
func (r *Recognizer) TextFile(path string) (string, error) {
	lines, err := r.RecognizeFile(path)
	if err != nil {
		return "", err
	}
	return joinLines(lines), nil
}

func (r *Recognizer) recognize(src *Image) ([]Line, error) {
	res, err := r.pipe.Run(src)
	if err != nil {
		return nil, err
	}
	lines := make([]Line, 0, len(res.Texts))
	for i, text := range res.Texts {
		l := Line{Text: text}
		if i < len(res.Scores) {
			l.Score = res.Scores[i]
		}
		if i < len(res.Boxes) {
			for k := 0; k < 4; k++ {
				l.Box[k] = [2]float64{res.Boxes[i][k].X, res.Boxes[i][k].Y}
			}
		}
		lines = append(lines, l)
	}
	return lines, nil
}

func joinLines(lines []Line) string {
	parts := make([]string, 0, len(lines))
	for _, l := range lines {
		if l.Text != "" {
			parts = append(parts, l.Text)
		}
	}
	return strings.Join(parts, "\n")
}
