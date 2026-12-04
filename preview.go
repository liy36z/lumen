// 调试辅助：把「实际参与识别的区域」导出成图片，便于核对 Crop 比例。
package lumen

import (
	"fmt"
	"image"
	"image/png"
	"os"
)

// CropImage 按 c 裁剪 img，返回裁剪结果。c 为 nil 时原样返回。
//
// 内部走与识别完全相同的路径：先 FromImage 转成 RGB 位图（JPEG 会做 libjpeg 对齐的
// 色度上采样），再按同一套比例规则裁剪。因此返回的像素就是送进检测模型的像素。
func CropImage(img image.Image, c *Crop) image.Image {
	if c == nil {
		return img
	}
	return FromImage(img).cropByRatios(c.Upper, c.Right).ToImage()
}

// CropFile 读取图片文件，按 c 裁剪后写成 PNG。
//
// 调参时用它把「实际送进检测模型的画面」导出来肉眼核对：
//
//	lumen.CropFile("photo.jpg", "crop.png", &lumen.Crop{Upper: 0.55, Right: 0.60})
//
// 想确认整条链路时，把导出的图和 RecognizeFile 的结果对着看即可：
// 图上没有的文本，识别结果里也不该出现。
func CropFile(srcPath, outPath string, c *Crop) error {
	src, err := DecodeImage(srcPath)
	if err != nil {
		return err
	}
	out := src
	if c != nil {
		out = src.cropByRatios(c.Upper, c.Right)
	}
	return SavePNG(outPath, out.ToImage())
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
