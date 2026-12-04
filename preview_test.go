package lumen

import (
	"image"
	"image/color"
	"os"
	"path/filepath"
	"testing"
)

// newTwoToneImage 造一张上半红、下半蓝的图，用来确认裁的是下方。
func newTwoToneImage(w, h, split int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		c := color.RGBA{R: 255, A: 255}
		if y >= split {
			c = color.RGBA{B: 255, A: 255}
		}
		for x := 0; x < w; x++ {
			img.Set(x, y, c)
		}
	}
	return img
}

func isRed(img image.Image, x, y int) bool {
	r, g, b, _ := img.At(x, y).RGBA()
	return r>>8 > 200 && g>>8 < 60 && b>>8 < 60
}

func TestCropImageRatios(t *testing.T) {
	img := newTwoToneImage(100, 200, 110)

	got := CropImage(img, &Crop{Upper: 0.55, Right: 0.60})
	b := got.Bounds()
	if b.Dx() != 60 || b.Dy() != 90 {
		t.Fatalf("尺寸 = %dx%d，期望 60x90", b.Dx(), b.Dy())
	}

	// 裁的是 y>=110 的部分，左上角应该是蓝色
	r, _, bb, _ := got.At(0, 0).RGBA()
	if r>>8 != 0 || bb>>8 != 255 {
		t.Errorf("左上角应为蓝色，实际 r=%d b=%d", r>>8, bb>>8)
	}
}

func TestCropImageNilReturnsOriginal(t *testing.T) {
	img := newTwoToneImage(40, 30, 10)

	got := CropImage(img, nil)
	if got.Bounds() != img.Bounds() {
		t.Fatalf("nil crop 应原样返回，实际 %v", got.Bounds())
	}
}

func TestCropImageZeroRatioNoCrop(t *testing.T) {
	img := newTwoToneImage(80, 60, 10)

	// 只给一个比例时与推理一致：不裁剪
	got := CropImage(img, &Crop{Upper: 0.5})
	if got.Bounds() != img.Bounds() {
		t.Fatalf("单边比例为 0 时不应裁剪，实际 %v", got.Bounds())
	}
}

// 自定义裁剪规则：不改库代码就能换区域。
func TestCropFuncCustomRegion(t *testing.T) {
	img := newTwoToneImage(100, 100, 50)

	got := CropImage(img, CropFunc(func(w, h int) image.Rectangle {
		return image.Rect(w/4, h/4, w*3/4, h*3/4)
	}))
	b := got.Bounds()
	if b.Dx() != 50 || b.Dy() != 50 {
		t.Fatalf("尺寸 = %dx%d，期望 50x50", b.Dx(), b.Dy())
	}
}

// 越界的自定义区域应被裁到图片范围内，而不是 panic。
func TestCropFuncOutOfBounds(t *testing.T) {
	img := newTwoToneImage(50, 50, 10)

	got := CropImage(img, CropFunc(func(w, h int) image.Rectangle {
		return image.Rect(-100, -100, 1000, 1000)
	}))
	if got.Bounds().Dx() != 50 || got.Bounds().Dy() != 50 {
		t.Fatalf("越界区域应被夹到 50x50，实际 %v", got.Bounds())
	}
}

func TestCropFileWritesPNG(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "src.png")
	dst := filepath.Join(dir, "crop.png")

	if err := SavePNG(src, newTwoToneImage(80, 80, 20)); err != nil {
		t.Fatalf("SavePNG: %v", err)
	}
	if err := CropFile(src, dst, &Crop{Upper: 0.5, Right: 0.5}); err != nil {
		t.Fatalf("CropFile: %v", err)
	}

	info, err := os.Stat(dst)
	if err != nil {
		t.Fatalf("未生成输出文件: %v", err)
	}
	if info.Size() == 0 {
		t.Fatal("输出文件为空")
	}

	f, err := os.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	cfg, _, err := image.DecodeConfig(f)
	if err != nil {
		t.Fatalf("输出不是有效图片: %v", err)
	}
	if cfg.Width != 40 || cfg.Height != 40 {
		t.Errorf("输出尺寸 = %dx%d，期望 40x40", cfg.Width, cfg.Height)
	}
}

func TestSavePNGRejectsBadPath(t *testing.T) {
	err := SavePNG(filepath.Join(t.TempDir(), "no-such-dir", "x.png"), newTwoToneImage(4, 4, 1))
	if err == nil {
		t.Fatal("目录不存在时应返回错误")
	}
}

func TestDrawLinesNoCrop(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 100, 100)) // 全黑
	lines := []Line{{
		Text: "abc",
		Box:  Box{{10, 10}, {50, 10}, {50, 50}, {10, 50}},
	}}

	out := DrawLines(img, lines, nil)
	if !isRed(out, 10, 10) {
		t.Error("左上角应被画上红框")
	}
	if !isRed(out, 50, 30) {
		t.Error("右边应被画上红框")
	}
	if isRed(out, 30, 30) {
		t.Error("框内不应被填充")
	}
}

// 有裁剪时，框坐标是裁剪图坐标，画回原图必须按同一个 Cropper 平移。
func TestDrawLinesAppliesCropOffset(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 100, 100))
	c := &Crop{Upper: 0.5, Right: 0.5} // 裁剪区域 (0,50)-(50,100)，偏移 (0,50)

	lines := []Line{{
		Box: Box{{10, 0}, {30, 0}, {30, 10}, {10, 10}}, // 裁剪坐标
	}}

	out := DrawLines(img, lines, c)
	if !isRed(out, 10, 50) {
		t.Error("裁剪坐标 y=0 应落到原图 y=50")
	}
	if isRed(out, 10, 10) {
		t.Error("偏移未生效：框被画在了原图顶部")
	}
}

func TestDrawLinesFile(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "src.png")
	dst := filepath.Join(dir, "boxes.png")

	if err := SavePNG(src, newTwoToneImage(60, 60, 10)); err != nil {
		t.Fatal(err)
	}
	lines := []Line{{Box: Box{{5, 5}, {20, 5}, {20, 20}, {5, 20}}}}
	if err := DrawLinesFile(src, dst, lines, nil); err != nil {
		t.Fatalf("DrawLinesFile: %v", err)
	}
	if info, err := os.Stat(dst); err != nil || info.Size() == 0 {
		t.Fatalf("未生成图片: %v", err)
	}
}
