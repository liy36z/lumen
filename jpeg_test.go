package lumen

import (
	"image"
	"testing"
)

// 期望值由 libjpeg 的公式独立算出（不是从本实现回填），用于锁死上采样与色彩转换。
func planar(rows ...[]uint8) jpegPlanar {
	p := jpegPlanar{pix: nil, stride: len(rows[0]), w: len(rows[0]), h: len(rows)}
	for _, r := range rows {
		p.pix = append(p.pix, r...)
	}
	return p
}

func equalPlanar(got jpegPlanar, rows [][]uint8) bool {
	if got.w != len(rows[0]) || got.h != len(rows) {
		return false
	}
	for y, row := range rows {
		for x, v := range row {
			if got.pix[y*got.stride+x] != v {
				return false
			}
		}
	}
	return true
}

func TestUpsampleH2V2(t *testing.T) {
	in := planar([]uint8{10, 20, 30}, []uint8{40, 50, 60})
	want := [][]uint8{
		{10, 12, 18, 22, 28, 30},
		{18, 20, 25, 30, 35, 37},
		{33, 35, 40, 45, 50, 52},
		{40, 42, 48, 52, 58, 60},
	}
	got := upsampleH2V2(in)
	if !equalPlanar(got, want) {
		t.Errorf("upsampleH2V2 = %v，期望 %v", got.pix, want)
	}
}

func TestUpsampleH2V1(t *testing.T) {
	in := planar([]uint8{10, 20, 30}, []uint8{40, 50, 60})
	want := [][]uint8{
		{10, 13, 17, 23, 27, 30},
		{40, 43, 47, 53, 57, 60},
	}
	got := upsampleH2V1(in)
	if !equalPlanar(got, want) {
		t.Errorf("upsampleH2V1 = %v，期望 %v", got.pix, want)
	}
}

func TestUpsampleH1V2(t *testing.T) {
	in := planar([]uint8{10, 20, 30}, []uint8{40, 50, 60})
	want := [][]uint8{
		{10, 20, 30},
		{18, 28, 38},
		{32, 42, 52},
		{40, 50, 60},
	}
	got := upsampleH1V2(in)
	if !equalPlanar(got, want) {
		t.Errorf("upsampleH1V2 = %v，期望 %v", got.pix, want)
	}
}

// 越界采样必须按边缘复制处理，否则图像右边/下边一行会偏色。
func TestPlanarAtClamps(t *testing.T) {
	p := planar([]uint8{1, 2}, []uint8{3, 4})
	cases := []struct {
		x, y int
		want int32
	}{{-1, 0, 1}, {0, -1, 1}, {2, 0, 2}, {0, 2, 3}, {5, 5, 4}, {1, 1, 4}}
	for _, c := range cases {
		if got := p.at(c.x, c.y); got != c.want {
			t.Errorf("at(%d,%d) = %d，期望 %d", c.x, c.y, got, c.want)
		}
	}
}

func TestJdColorTables(t *testing.T) {
	cases := []struct {
		name string
		tab  [256]int32
		idx  int
		want int32
	}{
		{"crR", jdCrR, 0, -179}, {"crR", jdCrR, 128, 0}, {"crR", jdCrR, 255, 178},
		{"cbB", jdCbB, 0, -227}, {"cbB", jdCbB, 128, 0}, {"cbB", jdCbB, 255, 225},
		{"crG", jdCrG, 0, 5990656}, {"crG", jdCrG, 255, -5943854},
		{"cbG", jdCbG, 0, 2919680}, {"cbG", jdCbG, 255, -2831590},
	}
	for _, c := range cases {
		if got := c.tab[c.idx]; got != c.want {
			t.Errorf("%s[%d] = %d，期望 %d", c.name, c.idx, got, c.want)
		}
	}
}

// newYCbCr444 造一张无子采样的 YCbCr 图，用于验证色彩转换与钳位。
func newYCbCr444(y, cb, cr []uint8, w, h int) *image.YCbCr {
	return &image.YCbCr{
		Y:              y,
		Cb:             cb,
		Cr:             cr,
		YStride:        w,
		CStride:        w,
		SubsampleRatio: image.YCbCrSubsampleRatio444,
		Rect:           image.Rect(0, 0, w, h),
	}
}

func TestJpegRGBColorMath(t *testing.T) {
	const w, h = 2, 2
	fill := func(v uint8) []uint8 { return []uint8{v, v, v, v} }
	yc := newYCbCr444(fill(100), fill(140), fill(120), w, h)
	im := jpegRGB(yc)
	if im == nil {
		t.Fatal("jpegRGB 对 4:4:4 返回 nil")
	}
	// Y=100,Cb=140,Cr=120 → R=89, G=102, B=121
	want := []uint8{89, 102, 121}
	for i := 0; i < 4; i++ {
		got := im.Pix[i*3 : i*3+3]
		if got[0] != want[0] || got[1] != want[1] || got[2] != want[2] {
			t.Fatalf("像素 %d = %v，期望 %v", i, got, want)
		}
	}

	// 溢出必须钳到 0/255：Y=250,Cb=10,Cr=250 → R=255, G=203, B=41
	yc = newYCbCr444(fill(250), fill(10), fill(250), w, h)
	im = jpegRGB(yc)
	if got := im.Pix[:3]; got[0] != 255 || got[1] != 203 || got[2] != 41 {
		t.Errorf("钳位像素 = %v，期望 [255 203 41]", got)
	}
}

// 4:2:0 必须走 h2v2 上采样：色度平面 1x1 铺满全图时，输出应等于该色度值参与换算的结果。
func TestJpegRGB420UsesUpsample(t *testing.T) {
	const w, h = 4, 4
	us := func(v uint8, n int) []uint8 {
		out := make([]uint8, n)
		for i := range out {
			out[i] = v
		}
		return out
	}
	yc := &image.YCbCr{
		Y:              us(100, w*h),
		Cb:             us(140, 4),
		Cr:             us(120, 4),
		YStride:        w,
		CStride:        2,
		SubsampleRatio: image.YCbCrSubsampleRatio420,
		Rect:           image.Rect(0, 0, w, h),
	}
	im := jpegRGB(yc)
	if im == nil {
		t.Fatal("jpegRGB 对 4:2:0 返回 nil")
	}
	if im.W != w || im.H != h {
		t.Fatalf("尺寸 = %dx%d，期望 %dx%d", im.W, im.H, w, h)
	}
	for i := 0; i < w*h; i++ {
		if p := im.Pix[i*3 : i*3+3]; p[0] != 89 || p[1] != 102 || p[2] != 121 {
			t.Fatalf("像素 %d = %v，期望 [89 102 121]", i, p)
		}
	}
}

// 未覆盖的子采样比例必须返回 nil，让调用方回退到标准路径。
func TestJpegRGBUnsupportedRatio(t *testing.T) {
	yc := &image.YCbCr{
		Y:              []uint8{1},
		Cb:             []uint8{1},
		Cr:             []uint8{1},
		YStride:        1,
		CStride:        1,
		SubsampleRatio: image.YCbCrSubsampleRatio411,
		Rect:           image.Rect(0, 0, 1, 1),
	}
	if im := jpegRGB(yc); im != nil {
		t.Errorf("4:1:1 未覆盖，应返回 nil，实得 %+v", im)
	}
}
