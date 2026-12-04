// 调试辅助：导出裁剪区域、把检测框画回原图。
package lumen

import (
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
)

// CropImage 按 c 裁剪 img，返回裁剪结果。c 为 nil 时原样返回。
//
// 内部走与识别完全相同的路径：先 FromImage 转成 RGB 位图（JPEG 会做 libjpeg 对齐的
// 色度上采样），再用同一个 cropBy 裁剪。因此返回的像素就是送进检测模型的像素。
func CropImage(img image.Image, c Cropper) image.Image {
	if c == nil {
		return img
	}
	return FromImage(img).cropBy(c).ToImage()
}

// CropFile 读取图片文件，按 c 裁剪后写成 PNG。
//
// 调参时用它把「实际送进检测模型的画面」导出来肉眼核对：
//
//	lumen.CropFile("photo.jpg", "crop.png", &lumen.Crop{Upper: 0.55, Right: 0.60})
func CropFile(srcPath, outPath string, c Cropper) error {
	src, err := DecodeImage(srcPath)
	if err != nil {
		return err
	}
	return SavePNG(outPath, src.cropBy(c).ToImage())
}

// DrawLines 在原图上画出识别结果的四点框，返回新图。
//
// Line.Box 是相对「参与识别的区域」的坐标，所以要把识别时用的同一个 c 传进来，
// 这里会按它把框平移回原图；c 为 nil 表示当时没有裁剪。
//
//	lines, _ := eng.RecognizeFile("photo.jpg")
//	lumen.DrawLinesFile("photo.jpg", "boxes.png", lines, opts.Crop)
func DrawLines(src image.Image, lines []Line, c Cropper) image.Image {
	return drawLinesOn(FromImage(src), lines, c)
}

// DrawLinesFile 读取图片、画框并写成 PNG。
func DrawLinesFile(srcPath, outPath string, lines []Line, c Cropper) error {
	src, err := DecodeImage(srcPath)
	if err != nil {
		return err
	}
	return SavePNG(outPath, drawLinesOn(src, lines, c))
}

// drawLinesOn 在 RGB 位图上画框。红色，与多数照片底色对比明显。
func drawLinesOn(base *Image, lines []Line, c Cropper) *image.RGBA {
	out := base.toRGBA()
	dx, dy := 0, 0
	if c != nil {
		r := c.Rect(base.W, base.H)
		dx, dy = r.Min.X, r.Min.Y
	}
	boxColor := color.RGBA{R: 0xFF, A: 0xFF}
	for _, l := range lines {
		for k := 0; k < 4; k++ {
			a, b := l.Box[k], l.Box[(k+1)%4]
			drawLine(out,
				int(a[0])+dx, int(a[1])+dy,
				int(b[0])+dx, int(b[1])+dy, boxColor)
		}
	}
	return out
}

// SavePNG 把图片写成 PNG。
//
// 调试输出用无损格式，避免二次压缩干扰判断。
func SavePNG(path string, img image.Image) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("lumen: 创建文件失败: %w", err)
	}
	if err := png.Encode(f, img); err != nil {
		f.Close()
		return fmt.Errorf("lumen: 编码 PNG 失败: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("lumen: 写入失败: %w", err)
	}
	return nil
}

// drawLine 画 2 像素宽的线段（Bresenham），保证在几千万像素的原图上仍看得见。
func drawLine(img *image.RGBA, x0, y0, x1, y1 int, c color.RGBA) {
	dx := absInt(x1 - x0)
	dy := -absInt(y1 - y0)
	sx, sy := -1, -1
	if x0 < x1 {
		sx = 1
	}
	if y0 < y1 {
		sy = 1
	}
	err := dx + dy
	for {
		for _, p := range [4]image.Point{
			{X: x0, Y: y0}, {X: x0 + 1, Y: y0}, {X: x0, Y: y0 + 1}, {X: x0 + 1, Y: y0 + 1},
		} {
			if p.In(img.Rect) {
				img.SetRGBA(p.X, p.Y, c)
			}
		}
		if x0 == x1 && y0 == y1 {
			return
		}
		e2 := 2 * err
		if e2 >= dy {
			err += dy
			x0 += sx
		}
		if e2 <= dx {
			err += dx
			y0 += sy
		}
	}
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}
