// Package ort 是 lumen 的 ONNX Runtime 推理后端。
//
// 它把 github.com/yalue/onnxruntime_go 的动态加载包成 lumen.Inferencer，
// 并提供一站式入口 New：
//
//	eng, err := ort.New(ort.Config{
//		DetModel: "models/det.onnx",
//		RecModel: "models/rec.onnx",
//	})
//	defer eng.Close()
//	lines, err := eng.RecognizeFile("photo.jpg")
//
// 本包需要 cgo（C 编译器）与 onnxruntime 动态库。纯 Go 的前后处理在 lumen 里，
// 不需要本包也能编译，因此没有 C 工具链的环境仍然可以构建与测试算法部分。
package ort

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	"github.com/liy36z/lumen"
	ortrt "github.com/yalue/onnxruntime_go"
)

// 模型输入/输出名（来自 PP-OCRv4 导出时的默认命名）。
const (
	inputName  = "x"
	outputName = "fetch_name_0"
)

// SharedLibPath 返回 onnxruntime 动态库在 dir 下的文件名。
func SharedLibPath(dir string) string {
	switch runtime.GOOS {
	case "windows":
		return filepath.Join(dir, "onnxruntime.dll")
	case "darwin":
		return filepath.Join(dir, "libonnxruntime.dylib")
	default:
		return filepath.Join(dir, "libonnxruntime.so")
	}
}

// DefaultSharedLibDir 按以下顺序查找 onnxruntime 动态库目录：
//
//  1. 环境变量 LUMEN_ORT_DIR（兼容旧的 PICRENAME_ORT_DIR）
//  2. exe 同级目录（动态库直接放在 exe 旁边）
//  3. exe 同级与工作目录逐级向上的 third_party/onnxruntime/<os>
//
// 找不到时返回空串。
func DefaultSharedLibDir() string {
	if dir := os.Getenv("LUMEN_ORT_DIR"); dir != "" {
		return dir
	}
	if dir := os.Getenv("PICRENAME_ORT_DIR"); dir != "" {
		return dir
	}

	sub := "linux"
	switch runtime.GOOS {
	case "windows":
		sub = "windows"
	case "darwin":
		sub = "darwin"
	}

	var roots []string
	if exe, err := os.Executable(); err == nil {
		roots = append(roots, filepath.Dir(exe))
	}
	if wd, err := os.Getwd(); err == nil {
		for dir := wd; ; {
			roots = append(roots, dir)
			parent := filepath.Dir(dir)
			if parent == dir {
				break
			}
			dir = parent
		}
	}
	for _, root := range roots {
		if info, err := os.Stat(SharedLibPath(root)); err == nil && !info.IsDir() {
			return root
		}
		dir := filepath.Join(root, "third_party", "onnxruntime", sub)
		if info, err := os.Stat(dir); err == nil && info.IsDir() {
			return dir
		}
	}
	return ""
}

var (
	envOnce sync.Once
	envErr  error
)

// InitRuntime 加载动态库并初始化 ORT 环境。
//
// ORT 的环境是进程级全局状态，只有第一次调用生效，后续传入的 libPath 会被忽略；
// 第一次失败的结果同样会被缓存。因此一个进程内应始终使用同一个动态库路径。
func InitRuntime(libPath string) error {
	envOnce.Do(func() {
		if _, err := os.Stat(libPath); err != nil {
			envErr = fmt.Errorf("onnxruntime 动态库不存在: %s", libPath)
			return
		}
		ortrt.SetSharedLibraryPath(libPath)
		envErr = ortrt.InitializeEnvironment()
	})
	return envErr
}

// Session 用 ONNX Runtime 实现 lumen.Inferencer。
type Session struct {
	det, rec *ortrt.DynamicAdvancedSession
	mu       sync.Mutex // ORT 会话不是并发安全的
}

// NewSession 加载 det/rec 模型。调用前需先 InitRuntime。
func NewSession(detModel, recModel string) (*Session, error) {
	opts, err := ortrt.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("创建会话选项失败: %w", err)
	}
	defer opts.Destroy()
	if err := opts.SetGraphOptimizationLevel(ortrt.GraphOptimizationLevelEnableAll); err != nil {
		return nil, fmt.Errorf("设置图优化级别失败: %w", err)
	}
	det, err := ortrt.NewDynamicAdvancedSession(detModel, []string{inputName}, []string{outputName}, opts)
	if err != nil {
		return nil, fmt.Errorf("加载检测模型失败: %w", err)
	}
	rec, err := ortrt.NewDynamicAdvancedSession(recModel, []string{inputName}, []string{outputName}, opts)
	if err != nil {
		det.Destroy()
		return nil, fmt.Errorf("加载识别模型失败: %w", err)
	}
	return &Session{det: det, rec: rec}, nil
}

// Close 释放会话。
func (s *Session) Close() {
	if s.det != nil {
		s.det.Destroy()
		s.det = nil
	}
	if s.rec != nil {
		s.rec.Destroy()
		s.rec = nil
	}
}

// Det 输入 1×3×h×w，返回 h*w 的概率图。
func (s *Session) Det(x []float32, h, w int) ([]float32, error) {
	in, err := ortrt.NewTensor(ortrt.NewShape(1, 3, int64(h), int64(w)), x)
	if err != nil {
		return nil, err
	}
	defer in.Destroy()
	outs := []ortrt.Value{nil}
	s.mu.Lock()
	err = s.det.Run([]ortrt.Value{in}, outs)
	s.mu.Unlock()
	if err != nil {
		return nil, err
	}
	t, ok := outs[0].(*ortrt.Tensor[float32])
	if !ok {
		if outs[0] != nil {
			outs[0].Destroy()
		}
		return nil, errors.New("检测输出类型不是 float32 张量")
	}
	out := append([]float32(nil), t.GetData()...)
	t.Destroy()
	return out, nil
}

// Rec 输入 n×3×48×w，返回 n×T×numClass 的 logits 与 T。
func (s *Session) Rec(x []float32, n, w int) ([]float32, int, error) {
	in, err := ortrt.NewTensor(ortrt.NewShape(int64(n), 3, lumen.RecImageHeight, int64(w)), x)
	if err != nil {
		return nil, 0, err
	}
	defer in.Destroy()
	outs := []ortrt.Value{nil}
	s.mu.Lock()
	err = s.rec.Run([]ortrt.Value{in}, outs)
	s.mu.Unlock()
	if err != nil {
		return nil, 0, err
	}
	t, ok := outs[0].(*ortrt.Tensor[float32])
	if !ok {
		if outs[0] != nil {
			outs[0].Destroy()
		}
		return nil, 0, errors.New("识别输出类型不是 float32 张量")
	}
	shape := t.GetShape()
	if len(shape) != 3 {
		t.Destroy()
		return nil, 0, fmt.Errorf("识别输出维度异常: %v", shape)
	}
	out := append([]float32(nil), t.GetData()...)
	t.Destroy()
	return out, int(shape[1]), nil
}

// Config 是 New 的参数。
type Config struct {
	DetModel   string // det.onnx
	RecModel   string // rec.onnx
	RuntimeLib string // onnxruntime 动态库路径；空则用 DefaultSharedLibDir 自动查找

	// Options 为 nil 时整图识别（lumen.Options 的零值）。
	Options *lumen.Options
}

// Engine 是一站式入口：把 ORT 会话与识别器绑在一起，Close 时一并释放。
type Engine struct {
	*lumen.Recognizer
	sess *Session
}

// New 加载动态库与两个模型，返回可直接识别图片的引擎。
//
// 记得 defer eng.Close()。
func New(cfg Config) (*Engine, error) {
	for _, m := range []struct{ name, path string }{
		{"det", cfg.DetModel},
		{"rec", cfg.RecModel},
	} {
		if m.path == "" {
			return nil, fmt.Errorf("lumen/ort: 未指定 %s 模型路径", m.name)
		}
		if _, err := os.Stat(m.path); err != nil {
			return nil, fmt.Errorf("lumen/ort: %s 模型不可用: %s", m.name, m.path)
		}
	}

	lib := cfg.RuntimeLib
	if lib == "" {
		dir := DefaultSharedLibDir()
		if dir == "" {
			return nil, errors.New("lumen/ort: 找不到 onnxruntime 动态库；" +
				"请设置 Config.RuntimeLib 或环境变量 LUMEN_ORT_DIR")
		}
		lib = SharedLibPath(dir)
	}
	if err := InitRuntime(lib); err != nil {
		return nil, err
	}

	sess, err := NewSession(cfg.DetModel, cfg.RecModel)
	if err != nil {
		return nil, err
	}

	opts := lumen.Options{}
	if cfg.Options != nil {
		opts = *cfg.Options
	}
	return &Engine{
		Recognizer: lumen.NewRecognizer(sess, opts),
		sess:       sess,
	}, nil
}

// Close 释放 ORT 会话。
func (e *Engine) Close() error {
	if e.sess != nil {
		e.sess.Close()
		e.sess = nil
	}
	return nil
}
