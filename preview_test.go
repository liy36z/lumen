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
