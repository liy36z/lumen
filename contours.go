// cv::findContours(RETR_LIST, CHAIN_APPROX_SIMPLE) 的逐像素移植。
//
// 权威来源：OpenCV 4.10.0 modules/imgproc/src/contours.cpp
//
//	cv::findContours_legacy(1817)  copyMakeBorder(1,1,1,1)+offset(-1,-1)，needFillBorder=0
//	cvStartFindContours_Impl(179)  img=img+step、pt=(1,1)、lnbd=(0,1)、阈值化 >0→1
//	cvFindNextContour(1029)        外轮廓/孔洞起点判据、RETR_LIST 下 parent 恒为 frame
//	icvFetchContour(511)           Suzuki-Abe 边界跟踪（CHAIN_APPROX_SIMPLE ⇒ 方向码变化才写点）
//	icvEndProcessContour(455)+cvInsertNodeIntoTree  每条轮廓头插进 frame 的子链
//	cvTreeToNodeSeq 的 DFS ⇒ 输出列表 = **检测顺序的逆序**
//
// 关键约定：
//  1. 掩码先加 1 像素零边框，扫描区间 x∈[1,w]、y∈[1,h]（padded 坐标），
//     返回的坐标再统一减 1 映射回原图（等价于 C 里的 offset(-1,-1)）。
//  2. 标记值：原始前景 1；被跟踪过的普通边界像素 → 2；被跟踪过的"内边界"像素 → -126。
//     判"非零"用 != 0；判"仍是原始前景"用 == 1。
//  3. RETR_LIST（mode=1）下所有轮廓的父节点都是 frame，且走 icvFetchContour（nbd 恒为 2）。
package lumen

// FindContours 复刻 cv::findContours(mask, RETR_LIST, CHAIN_APPROX_SIMPLE)。
// mask 是 w*h 的 0/1（非零即前景），返回的轮廓点已是原图坐标。
func FindContours(mask []uint8, w, h int) [][]Pt {
	step := w + 2
	img := make([]int8, step*(h+2)) // 边框恒为 0
	for y := 0; y < h; y++ {
		row := (y + 1) * step
		src := y * w
		for x := 0; x < w; x++ {
			if mask[src+x] != 0 {
				img[row+x+1] = 1
			}
		}
	}
	sc := &contourScanner{img: img, step: step, width: w + 1, height: h + 1, x: 1, y: 1, lnbdX: 0, lnbdY: 1}
	var out [][]Pt
	for {
		pts := sc.next()
		if pts == nil {
			break
		}
		out = append(out, pts)
	}
	// 反转：CV 的树结构是头部插入，遍历出来即检测顺序的逆序。
	for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
		out[i], out[j] = out[j], out[i]
	}
	return out
}

type contourScanner struct {
	img           []int8
	step          int
	width, height int // img_size.width / height（= padded 尺寸 - 1）
	x, y          int // scanner->pt
	lnbdX, lnbdY  int
	prev          int
}

// next 复刻一次 cvFindNextContour：返回下一条轮廓（含偏移换算后的原图坐标），没有了返回 nil。
func (s *contourScanner) next() []Pt {
	for ; s.y < s.height; s.y++ {
		for ; s.x < s.width; s.x++ {
			var p int
			for ; s.x < s.width; s.x++ {
				p = int(s.img[s.y*s.step+s.x])
				if p != s.prev {
					break
				}
			}
			if s.x >= s.width {
				break
			}

			isHole := 0
			if !(s.prev == 0 && p == 1) {
				if p != 0 || s.prev < 1 {
					s.prev = p
					if s.prev&^1 != 0 {
						s.lnbdX = s.x
					}
					continue
				}
				if s.prev&^1 != 0 {
					s.lnbdX = s.x - 1
				}
				isHole = 1
			}

			// mode=1 (RETR_LIST)：par_info 恒为 frame_info；mode==0 的过滤分支不生效。
			originY := s.y
			originX := s.x - isHole
			s.lnbdX = originX
			s.lnbdY = s.y

			pts := fetchContour(s.img, s.step, s.y*s.step+(s.x-isHole), originX-1, originY-1, isHole == 1)

			// scanner->pt.x = x+1（img_i 为 0）
			s.x++
			s.prev = int(s.img[s.y*s.step+s.x-1])
			return pts
		}
		s.lnbdX = 0
		s.lnbdY = s.y + 1
		s.x = 1
		s.prev = 0
	}
	return nil
}

// codeDeltas 复刻 icvCodeDeltas（contours.cpp:56）。
var codeDeltas = [8]struct{ X, Y int }{
	{1, 0}, {1, -1}, {0, -1}, {-1, -1}, {-1, 0}, {-1, 1}, {0, 1}, {1, 1},
}

// fetchContour 复刻 icvFetchContour（contours.cpp:511），_method=CV_CHAIN_APPROX_SIMPLE=2。
// i0 是 padded 索引，ptX/ptY 是起点（已含 offset）。
func fetchContour(img []int8, step, i0, ptX, ptY int, isHole bool) []Pt {
	const nbd int8 = 2
	// CV_INIT_3X3_DELTAS(deltas, step, 1) 再 memcpy 后半段
	var deltas [16]int
	base := [8]int{1, -step + 1, -step, -step - 1, -1, step - 1, step, step + 1}
	copy(deltas[:8], base[:])
	copy(deltas[8:], base[:])

	s := 0
	sEnd := 0
	if !isHole {
		s, sEnd = 4, 4
	}
	i1 := 0
	for {
		s = (s - 1) & 7
		i1 = i0 + deltas[s]
		if img[i1] != 0 || s == sEnd {
			break
		}
	}

	if s == sEnd { // 单像素域
		img[i0] = nbd | -128
		return []Pt{{float64(ptX), float64(ptY)}}
	}

	i3 := i0
	prevS := s ^ 4
	pts := make([]Pt, 0, 16)
	for {
		sEnd = s
		if s > 15 {
			s = 15
		}
		i4 := 0
		for s < 15 {
			s++
			i4 = i3 + deltas[s]
			if img[i4] != 0 {
				break
			}
		}
		s &= 7

		// 检查"右边界"
		if s >= 1 && s-1 < sEnd {
			img[i3] = nbd | -128
		} else if img[i3] == 1 {
			img[i3] = nbd
		}

		if s != prevS { // method=1（simple）≠0，只有方向码变化才写点
			pts = append(pts, Pt{float64(ptX), float64(ptY)})
			prevS = s
		}
		ptX += codeDeltas[s].X
		ptY += codeDeltas[s].Y

		if i4 == i0 && i3 == i1 {
			break
		}
		i3 = i4
		s = (s + 4) & 7
	}
	return pts
}
