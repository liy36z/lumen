// 几何算法：OpenCV 4.10.0 的 convexHull / minAreaRect / boxPoints /
// get_mini_boxes，以及 PaddleX DBPostProcess 用到的 contourArea / arcLength /
// fillPoly / box_score_fast / unclip / SortQuadBoxes。
//
// ── 精度笔记（逐句核对 4.10.0 源码得到，不要"顺手优化"）──────────────────
//
//  1. cv::minAreaRect 走的是 convexHull(clockwise=false, returnPoints=true) +
//     rotatingCalipers(CALIPERS_MINAREARECT)，**不是**暴力枚举最小外接矩形。
//     实测暴力枚举在 5091 个真实轮廓上有 452 个 box 不一致（.scratch/mar_probe.py），
//     所以这里必须忠实移植 rotatingCalipers。
//
//  2. convexHull 的输出顺序影响结果：rotatingCalipers 用严格 `<`/`>` 找
//     left/right/top/bottom 极值点（并列时保留首个），顺序不同极值点就不同。
//     凸包本身是「上/下两半各自 Sklansky 扫描再拼接」，最后再做一次 cyclic shift
//     试图让下标成单调序列。
//
//  3. **关键坑**：ConvexHull 内部 hullbuf 存的是「原始下标」
//     （`int(pointer[i] - data0)`），cyclic shift 的 lt/min_idx/max_idx 判据
//     也是在原始下标上比较。曾经误用「排序后位置」导致起点系统性错位
//     （25091 例中 12093 例 rect 不一致），顺序对了才归零。
//
//  4. float32 精度必须保持：minAreaRect 输出 center/size/angle 全是 float32，
//     angle 还有 `box.angle*180` 这一次 float 截断（少截断一次会差 ~7e-6 度）。
//     boxPoints 的每一步也都是 float32 运算。
//
// 对拍结论（.scratch/rc410.py，25091 例 = 真实轮廓 + 随机点集）：
// hull_diff=0 rect_diff=0 box_diff=0。
package lumen

import (
	"math"
	"sort"
)

// Pt 是 float64 点。crop.go 的透视裁剪也用它（那里按 float32 语义使用）。
type Pt struct {
	X, Y float64
}

// RotatedRect 对应 cv::RotatedRect（字段均为 float32 语义的 float64 容器）。
type RotatedRect struct {
	Cx, Cy        float64
	Width, Height float64
	Angle         float64 // 度
}

// f32 把 float64 截断成 float32 再返回 float64，用于逐句复刻 OpenCV 的
// float 中间量。Go 的 float32 转换就是 IEEE-754 round-to-nearest-even，与 C 一致。
func f32(x float64) float64 {
	return float64(float32(x))
}

func cvSign(a int) int {
	switch {
	case a > 0:
		return 1
	case a < 0:
		return -1
	}
	return 0
}

// ── convexHull ───────────────────────────────────────────────────────────────

// sklansky 是 OpenCV convhull.cpp:49 的 Sklansky_<int,int64> 移植。
//
//	ptr   —— 已按 (x, y, 原始下标) 排序的点
//	start/end —— 扫描端点（含）
//	返回   —— 栈内下标（排序后位置），长度即 C++ 的返回值
func sklansky(ptr []Pt, start, end, nsign, sign2 int) []int {
	incr := 1
	if end <= start {
		incr = -1
	}
	pprev, pcur, pnext := start, start+incr, start+2*incr
	stack := make([]int, 0, len(ptr)+8)
	stack = append(stack, 0, 0, 0) // 预留 stack[0..2]
	stacksize := 3

	if start == end || (ptr[start].X == ptr[end].X && ptr[start].Y == ptr[end].Y) {
		return []int{start}
	}
	stack[0], stack[1], stack[2] = pprev, pcur, pnext
	end += incr // afterend

	for pnext != end {
		cury := int(ptr[pcur].Y)
		nexty := int(ptr[pnext].Y)
		by := nexty - cury
		if cvSign(by) != nsign {
			ax := int(ptr[pcur].X) - int(ptr[pprev].X)
			bx := int(ptr[pnext].X) - int(ptr[pcur].X)
			ay := cury - int(ptr[pprev].Y)
			// _DotTp = int64：整数轮廓路径不做 normalize
			convexity := ay*bx - ax*by
			if cvSign(convexity) == sign2 && (ax != 0 || ay != 0) {
				pprev = pcur
				pcur = pnext
				pnext += incr
				stack = append(stack, 0)
				stack[stacksize] = pnext
				stacksize++
			} else if pprev == start {
				pcur = pnext
				stack[1] = pcur
				pnext += incr
				stack[2] = pnext
			} else {
				stack[stacksize-2] = pnext
				pcur = pprev
				pprev = stack[stacksize-4]
				stacksize--
			}
		} else {
			pnext += incr
			stack[stacksize-1] = pnext
		}
	}
	return stack[:stacksize-1]
}

// ConvexHull 复刻 cv::convexHull(points, hull, clockwise=false, returnPoints=true)，
// 返回凸包点在入参切片中的下标，顺序与 OpenCV 完全一致。
//
// 输入是 int32 轮廓（CHAIN_APPROX_SIMPLE 的输出），故走 Sklansky_<int,int64> 路径。
func ConvexHull(points []Pt) []int {
	n := len(points)
	if n == 0 {
		return nil
	}
	// std::sort(pointer, ..., CHullCmpPoints<int>())：x → y → 指针地址（= 原始下标）
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool {
		pa, pb := points[order[a]], points[order[b]]
		if pa.X != pb.X {
			return pa.X < pb.X
		}
		if pa.Y != pb.Y {
			return pa.Y < pb.Y
		}
		return order[a] < order[b]
	})
	ptr := make([]Pt, n)
	for i, ix := range order {
		ptr[i] = points[ix]
	}

	minyInd, maxyInd := 0, 0
	for i := 1; i < n; i++ {
		if ptr[minyInd].Y > ptr[i].Y {
			minyInd = i
		}
		if ptr[maxyInd].Y < ptr[i].Y {
			maxyInd = i
		}
	}

	if ptr[0].X == ptr[n-1].X && ptr[0].Y == ptr[n-1].Y {
		return []int{order[0]}
	}

	tl := sklansky(ptr, 0, maxyInd, -1, 1)
	tr := sklansky(ptr, n-1, maxyInd, -1, -1)
	// !clockwise → swap(tl_stack, tr_stack)
	tl, tr = tr, tl

	// hullbuf 存 **原始下标**（int(pointer[i] - data0)）
	hullbuf := make([]int, 0, n)
	for i := 0; i < len(tl)-1; i++ {
		hullbuf = append(hullbuf, order[tl[i]])
	}
	for i := len(tr) - 1; i > 0; i-- {
		hullbuf = append(hullbuf, order[tr[i]])
	}
	stopIdx := -1
	if len(tr) > 2 {
		stopIdx = tr[1]
	} else if len(tl) > 2 {
		stopIdx = tl[len(tl)-2]
	}

	bl := sklansky(ptr, 0, minyInd, 1, -1)
	br := sklansky(ptr, n-1, minyInd, 1, 1)
	// clockwise == false → 不 swap(bl_stack, br_stack)

	if stopIdx >= 0 {
		checkIdx := -1
		if len(bl) > 2 {
			checkIdx = bl[1]
		} else if len(bl)+len(br) > 2 {
			checkIdx = br[2-len(bl)]
		}
		if checkIdx == stopIdx || (checkIdx >= 0 &&
			ptr[checkIdx].X == ptr[stopIdx].X && ptr[checkIdx].Y == ptr[stopIdx].Y) {
			// 所有点共线时，下半 hull 是上半的镜像
			if len(bl) > 2 {
				bl = bl[:2]
			}
			if len(br) > 2 {
				br = br[:2]
			}
		}
	}
	for i := 0; i < len(bl)-1; i++ {
		hullbuf = append(hullbuf, order[bl[i]])
	}
	for i := len(br) - 1; i > 0; i-- {
		hullbuf = append(hullbuf, order[br[i]])
	}

	// 通过循环移位让下标序列尽量单调
	nout := len(hullbuf)
	if nout >= 3 {
		minIdx, maxIdx, lt := 0, 0, 0
		for i := 1; i < nout; i++ {
			idx := hullbuf[i]
			if hullbuf[i-1] < idx {
				lt++
			}
			if lt > 1 && lt <= i-2 {
				break
			}
			if idx < hullbuf[minIdx] {
				minIdx = i
			}
			if idx > hullbuf[maxIdx] {
				maxIdx = i
			}
		}
		mmdist := maxIdx - minIdx
		if mmdist < 0 {
			mmdist = -mmdist
		}
		if (mmdist == 1 || mmdist == nout-1) && (lt <= 1 || lt >= nout-2) {
			ascending := (maxIdx+1)%nout == minIdx
			i0 := maxIdx
			if ascending {
				i0 = minIdx
			}
			j := i0
			if i0 > 0 {
				tmp := make([]int, nout)
				i := 0
				for ; i < nout; i++ {
					cur := hullbuf[j]
					tmp[i] = cur
					nj := j + 1
					if nj >= nout {
						nj = 0
					}
					nxt := hullbuf[nj]
					asc := ascending
					if i < nout-1 && asc != (cur < nxt) {
						break
					}
					j = nj
				}
				if i == nout {
					hullbuf = tmp
				}
			}
		}
	}
	return hullbuf
}

// ── rotatingCalipers ────────────────────────────────────────────────────────

func rot90CW(v Pt) Pt  { return Pt{v.Y, -v.X} }
func rot90CCW(v Pt) Pt { return Pt{-v.Y, v.X} }
func rot180(v Pt) Pt   { return Pt{-v.X, -v.Y} }

// firstVecIsRight: vec1 是否在 vec2 的顺时针侧（OpenCV rc410.cpp:110）。
func firstVecIsRight(vec1, vec2 Pt) bool {
	t := rot90CW(vec1)
	return f32(f32(t.X*vec2.X)+f32(t.Y*vec2.Y)) < 0
}

// rotatingCalipers 复刻 rc410.cpp:118 的 CALIPERS_MINAREARECT 分支。
// 返回 (corner, vector1, vector2)，即 C++ 的 out[0..2]。
func rotatingCalipers(points []Pt) (Pt, Pt, Pt) {
	n := len(points)
	minarea := float64(math.MaxFloat32)
	vectS := make([]Pt, n)
	invLen := make([]float64, n)
	left, bottom, right, top := 0, 0, 0, 0
	seq := [4]int{-1, -1, -1, -1}
	orientation := 0.0
	baseA := 0.0
	baseB := 0.0

	pt0 := points[0]
	leftX, rightX := pt0.X, pt0.X
	topY, bottomY := pt0.Y, pt0.Y
	for i := 0; i < n; i++ {
		if pt0.X < leftX {
			leftX, left = pt0.X, i
		}
		if pt0.X > rightX {
			rightX, right = pt0.X, i
		}
		if pt0.Y > topY {
			topY, top = pt0.Y, i
		}
		if pt0.Y < bottomY {
			bottomY, bottom = pt0.Y, i
		}
		nxt := points[0]
		if i+1 < n {
			nxt = points[i+1]
		}
		dx := nxt.X - pt0.X
		dy := nxt.Y - pt0.Y
		vectS[i] = Pt{f32(dx), f32(dy)}
		invLen[i] = f32(1.0 / math.Sqrt(dx*dx+dy*dy))
		pt0 = nxt
	}

	// 求凸包方向
	ax, ay := vectS[n-1].X, vectS[n-1].Y
	for i := 0; i < n; i++ {
		bx, by := vectS[i].X, vectS[i].Y
		convexity := ax*by - ay*bx
		if convexity != 0 {
			if convexity > 0 {
				orientation = 1.0
			} else {
				orientation = -1.0
			}
			break
		}
		ax, ay = bx, by
	}
	baseA = orientation

	seq[0], seq[1], seq[2], seq[3] = bottom, right, top, left

	type state struct {
		L, B          int
		baseA, baseB  float64
		width, height float64
	}
	var best state
	// C++ 用 char buffer[32] 复用内存存 int 与 float；这里用结构体等价表达。
	record := func(s state) { best = s }

	for k := 0; k < n; k++ {
		var rv [4]Pt
		rv[0] = vectS[seq[0]]
		rv[1] = rot90CW(vectS[seq[1]])
		rv[2] = rot180(vectS[seq[2]])
		rv[3] = rot90CCW(vectS[seq[3]])
		mainElement := 0
		for i := 1; i < 4; i++ {
			if firstVecIsRight(rv[i], rv[mainElement]) {
				mainElement = i
			}
		}
		pindex := seq[mainElement]
		leadX := f32(vectS[pindex].X * invLen[pindex])
		leadY := f32(vectS[pindex].Y * invLen[pindex])
		switch mainElement {
		case 0:
			baseA, baseB = leadX, leadY
		case 1:
			baseA, baseB = leadY, -leadX
		case 2:
			baseA, baseB = -leadX, -leadY
		default:
			baseA, baseB = -leadY, leadX
		}
		seq[mainElement]++
		if seq[mainElement] == n {
			seq[mainElement] = 0
		}

		dx := f32(points[seq[1]].X - points[seq[3]].X)
		dy := f32(points[seq[1]].Y - points[seq[3]].Y)
		width := f32(f32(dx*baseA) + f32(dy*baseB))
		dx = f32(points[seq[2]].X - points[seq[0]].X)
		dy = f32(points[seq[2]].Y - points[seq[0]].Y)
		height := f32(f32(-dx*baseB) + f32(dy*baseA))
		area := f32(width * height)
		if area <= minarea {
			minarea = area
			record(state{L: seq[3], B: seq[0], baseA: baseA, baseB: baseB, width: width, height: height})
		}
	}

	A1, B1 := best.baseA, best.baseB
	A2, B2 := -best.baseB, best.baseA
	C1 := f32(f32(A1*points[best.L].X) + f32(points[best.L].Y*B1))
	C2 := f32(f32(A2*points[best.B].X) + f32(points[best.B].Y*B2))
	idet := f32(1.0 / f32(f32(A1*B2)-f32(A2*B1)))
	px := f32(f32(f32(C1*B2)-f32(C2*B1)) * idet)
	py := f32(f32(f32(A1*C2)-f32(A2*C1)) * idet)
	o1x, o1y := f32(A1*best.width), f32(B1*best.width)
	o2x, o2y := f32(A2*best.height), f32(B2*best.height)
	return Pt{px, py}, Pt{o1x, o1y}, Pt{o2x, o2y}
}

// ── minAreaRect / boxPoints ─────────────────────────────────────────────────

// MinAreaRect 复刻 cv::minAreaRect（4.10.0，InputArray 为 int32 轮廓）。
func MinAreaRect(points []Pt) RotatedRect {
	var box RotatedRect
	hi := ConvexHull(points)
	n := len(hi)
	switch {
	case n > 2:
		hp := make([]Pt, n)
		for i, ix := range hi {
			hp[i] = Pt{f32(points[ix].X), f32(points[ix].Y)}
		}
		out0, out1, out2 := rotatingCalipers(hp)
		box.Cx = f32(out0.X + f32(f32(out1.X+out2.X)*0.5))
		box.Cy = f32(out0.Y + f32(f32(out1.Y+out2.Y)*0.5))
		box.Width = f32(math.Sqrt(out1.X*out1.X + out1.Y*out1.Y))
		box.Height = f32(math.Sqrt(out2.X*out2.X + out2.Y*out2.Y))
		ang1 := f32(math.Atan2(out1.Y, out1.X))
		box.Angle = f32(f32(ang1*180.0) / math.Pi)
	case n == 2:
		p0, p1 := points[hi[0]], points[hi[1]]
		box.Cx = f32(f32(p0.X+p1.X) * 0.5)
		box.Cy = f32(f32(p0.Y+p1.Y) * 0.5)
		dx := p1.X - p0.X
		dy := p1.Y - p0.Y
		box.Width = f32(math.Sqrt(dx*dx + dy*dy))
		box.Height = 0
		box.Angle = f32(f32(math.Atan2(dy, dx)*180.0) / math.Pi)
	case n == 1:
		box.Cx = f32(points[hi[0]].X)
		box.Cy = f32(points[hi[0]].Y)
	}
	return box
}

// BoxPoints 复刻 cv::RotatedRect::points()（types.cpp:173，4.10.0）。
func BoxPoints(b RotatedRect) [4]Pt {
	_ = 0
	angle := b.Angle * math.Pi / 180.0
	bb := f32(f32(math.Cos(angle)) * f32(0.5))
	aa := f32(f32(math.Sin(angle)) * f32(0.5))
	var p [4]Pt
	p[0] = Pt{
		f32(f32(b.Cx-f32(aa*b.Height)) - f32(bb*b.Width)),
		f32(f32(b.Cy+f32(bb*b.Height)) - f32(aa*b.Width)),
	}
	p[1] = Pt{
		f32(f32(b.Cx+f32(aa*b.Height)) - f32(bb*b.Width)),
		f32(f32(b.Cy-f32(bb*b.Height)) - f32(aa*b.Width)),
	}
	p[2] = Pt{f32(f32(2*b.Cx) - p[0].X), f32(f32(2*b.Cy) - p[0].Y)}
	p[3] = Pt{f32(f32(2*b.Cx) - p[1].X), f32(f32(2*b.Cy) - p[1].Y)}
	return p
}

// GetMiniBoxes 复刻 paddlex DBPostProcess.get_mini_boxes：
// 返回 UL,UR,LR,LL 四点（float32 语义）与 min(w,h)。
func GetMiniBoxes(points []Pt) ([4]Pt, float64) {
	rect := MinAreaRect(points)
	bp := BoxPoints(rect)
	// Python: sorted(list(cv2.boxPoints(bb)), key=lambda x: x[0]) —— 稳定排序
	idx := []int{0, 1, 2, 3}
	sort.SliceStable(idx, func(a, b int) bool { return bp[idx[a]].X < bp[idx[b]].X })
	var sorted [4]Pt
	for i, ix := range idx {
		sorted[i] = bp[ix]
	}
	i1, i4 := 1, 0
	if sorted[1].Y > sorted[0].Y {
		i1, i4 = 0, 1
	}
	i2, i3 := 3, 2
	if sorted[3].Y > sorted[2].Y {
		i2, i3 = 2, 3
	}
	out := [4]Pt{sorted[i1], sorted[i2], sorted[i3], sorted[i4]}
	sside := rect.Width
	if rect.Height < rect.Width {
		sside = rect.Height
	}
	return out, sside
}

// ── contourArea / arcLength（OpenCV 的精确实现）─────────────────────────────

// ContourArea 复刻 cv::contourArea(contour, oriented=false)（shapedescr.cpp:308，
// 4.10.0）。输入点是 float32 语义：`(double)prev.x * p.y` 是 float→double 提升，
// 累加在 double 下完成，起点是最后一点。
func ContourArea(pts []Pt) float64 {
	n := len(pts)
	if n == 0 {
		return 0
	}
	a00 := 0.0
	prevX, prevY := pts[n-1].X, pts[n-1].Y
	for i := 0; i < n; i++ {
		px, py := pts[i].X, pts[i].Y
		a00 += prevX*py - prevY*px
		prevX, prevY = px, py
	}
	a00 *= 0.5
	return math.Abs(a00)
}

// ArcLength 复刻 cv::arcLength（shapedescr.cpp:273，4.10.0）。
// 注意 `float dx = p.x - prev.x`，`std::sqrt(dx*dx + dy*dy)` 走 **float 重载**：
// 平方和必须在 float 下算完再开方（用 double 累加平方和会差 ~1e-5）。
func ArcLength(pts []Pt, closed bool) float64 {
	n := len(pts)
	if n <= 1 {
		return 0
	}
	last := 0
	if closed {
		last = n - 1
	}
	prevX, prevY := float32(pts[last].X), float32(pts[last].Y)
	perimeter := 0.0
	for i := 0; i < n; i++ {
		px, py := float32(pts[i].X), float32(pts[i].Y)
		dx := px - prevX
		dy := py - prevY
		perimeter += float64(ff32Sqrt(float64(dx*dx + dy*dy)))
		prevX, prevY = px, py
	}
	return perimeter
}

// ff32Sqrt 是 C++ 的 float 版 std::sqrt。
func ff32Sqrt(v float64) float32 {
	return float32(math.Sqrt(v))
}

// ── fillPoly（OpenCV drawing.cpp 的精确实现）─────────────────────────────────
//
// 精度笔记：cv2.fillPoly(mask, quad, 1) 等价于 OpenCV 的
// fillPoly(img, pts, 1, color, LINE_8, shift=0) —— 它**既画轮廓又填内部**：
//  1. CollectPolyEdges 对每条边调用 Line(img, t0, t1, color, LINE_8)
//     （LineIterator, connectivity=8, leftToRight=true）；
//  2. 同时构造 16.16 定点 PolyEdge：x = (v.x<<16)+32768，dx 是**整数除法**；
//  3. FillEdgeCollection 用扫描线 + 活动链表填充，x 一律 >>16（floor）。
// 早期用「浮点斜率交点 + floor」的近似实现在真实四边形上 32/65 不一致
// （最大 score 偏差 0.088），替换为本实现后归零。

// OpenCV 绘图内核常量（drawing.cpp:47）。
const (
	xyShift = 16
	xyOne   = 1 << xyShift
	nullIdx = -1
)

// polyEdge 对应 drawing.cpp:51 的 PolyEdge；next 用下标表达指针，nullIdx 表示 NULL。
type polyEdge struct {
	y0, y1 int
	x, dx  int64
	next   int
}

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

// clipLine2l 复刻 drawing.cpp:96 的 clipLine(Size2l, Point2l&, Point2l&)。
func clipLine2l(w, h int64, x1, y1, x2, y2 *int64) bool {
	if w <= 0 || h <= 0 {
		return false
	}
	right, bottom := w-1, h-1
	c1 := b2i(*x1 < 0) + b2i(*x1 > right)*2 + b2i(*y1 < 0)*4 + b2i(*y1 > bottom)*8
	c2 := b2i(*x2 < 0) + b2i(*x2 > right)*2 + b2i(*y2 < 0)*4 + b2i(*y2 > bottom)*8
	if c1&c2 == 0 && c1|c2 != 0 {
		var a int64
		if c1&12 != 0 {
			if c1 < 8 {
				a = 0
			} else {
				a = bottom
			}
			*x1 += int64(float64(a-*y1) * float64(*x2-*x1) / float64(*y2-*y1))
			*y1 = a
			c1 = b2i(*x1 < 0) + b2i(*x1 > right)*2
		}
		if c2&12 != 0 {
			if c2 < 8 {
				a = 0
			} else {
				a = bottom
			}
			*x2 += int64(float64(a-*y2) * float64(*x2-*x1) / float64(*y2-*y1))
			*y2 = a
			c2 = b2i(*x2 < 0) + b2i(*x2 > right)*2
		}
		if c1&c2 == 0 && c1|c2 != 0 {
			if c1 != 0 {
				if c1 == 1 {
					a = 0
				} else {
					a = right
				}
				*y1 += int64(float64(a-*x1) * float64(*y2-*y1) / float64(*x2-*x1))
				*x1 = a
				c1 = 0
			}
			if c2 != 0 {
				if c2 == 1 {
					a = 0
				} else {
					a = right
				}
				*y2 += int64(float64(a-*x2) * float64(*y2-*y1) / float64(*x2-*x1))
				*x2 = a
				c2 = 0
			}
		}
	}
	return c1|c2 == 0
}

// clipLineSize 复刻 drawing.cpp:82 的 clipLine(Size, Point&, Point&)。
func clipLineSize(w, h int, x1, y1, x2, y2 *int) bool {
	p1x, p1y := int64(*x1), int64(*y1)
	p2x, p2y := int64(*x2), int64(*y2)
	inside := clipLine2l(int64(w), int64(h), &p1x, &p1y, &p2x, &p2y)
	*x1, *y1, *x2, *y2 = int(p1x), int(p1y), int(p2x), int(p2y)
	return inside
}

// drawLine8 复刻 drawing.cpp:263 的 Line(img, pt1, pt2, color, LINE_8)。
// 即 LineIterator(connectivity=8, leftToRight=true) 的逐像素写入。
func drawLine8(mask []uint8, w, h, x1, y1, x2, y2 int) {
	if uint(x1) >= uint(w) || uint(x2) >= uint(w) ||
		uint(y1) >= uint(h) || uint(y2) >= uint(h) {
		if !clipLineSize(w, h, &x1, &y1, &x2, &y2) {
			return
		}
	}
	deltaX, deltaY := 1, 1
	dx := x2 - x1
	dy := y2 - y1
	if dx < 0 {
		dx, dy = -dx, -dy
		x1, y1 = x2, y2
	}
	if dy < 0 {
		dy = -dy
		deltaY = -1
	}
	vert := dy > dx
	if vert {
		dx, dy = dy, dx
		deltaX, deltaY = deltaY, deltaX
	}
	err := dx - (dy + dy)
	plusDelta := dx + dx
	minusDelta := -(dy + dy)
	minusShift, plusShift := deltaX, 0
	minusStep, plusStep := 0, deltaY
	count := dx + 1
	if vert {
		plusStep, plusShift = plusShift, plusStep
		minusStep, minusShift = minusShift, minusStep
	}
	px, py := x1, y1
	for i := 0; i < count; i++ {
		if uint(px) < uint(w) && uint(py) < uint(h) {
			mask[py*w+px] = 1
		}
		m := 0
		if err < 0 {
			m = -1
		}
		err += minusDelta + (plusDelta & m)
		px += minusShift + (plusShift & m)
		py += minusStep + (plusStep & m)
	}
}

// fillEdgeCollection 复刻 drawing.cpp:1352 的 FillEdgeCollection。
func fillEdgeCollection(mask []uint8, w, h int, edges []polyEdge, total int) {
	if total < 2 {
		return
	}
	yMin, yMax := math.MaxInt32, math.MinInt32
	xMin, xMax := int64(math.MaxInt64), int64(math.MinInt64)
	for i := 0; i < total; i++ {
		e := &edges[i]
		x1e := e.x + int64(e.y1-e.y0)*e.dx // 边的末端 x（不一定是顶点）
		yMin = min(yMin, e.y0)
		yMax = max(yMax, e.y1)
		xMin = min(xMin, min(e.x, x1e))
		xMax = max(xMax, max(e.x, x1e))
	}
	if yMax < 0 || yMin >= h || xMax < 0 || xMin >= int64(w)<<xyShift {
		return
	}
	sort.Slice(edges[:total], func(a, b int) bool {
		if edges[a].y0 != edges[b].y0 {
			return edges[a].y0 < edges[b].y0
		}
		if edges[a].x != edges[b].x {
			return edges[a].x < edges[b].x
		}
		return edges[a].dx < edges[b].dx
	})
	// C++ 在排序后 push 一个哨兵 tmp（y0=INT_MAX, next=NULL）。
	tmpIdx := total
	edges[tmpIdx].y0 = math.MaxInt32
	edges[tmpIdx].next = nullIdx

	if yMax > h {
		yMax = h
	}
	i := 0
	e := 0
	for y := edges[e].y0; y < yMax; y++ {
		prelast := tmpIdx
		last := edges[tmpIdx].next
		draw := 0
		clipline := y < 0
		for last != nullIdx || edges[e].y0 == y {
			if last != nullIdx && edges[last].y1 == y {
				// 到达边的下端，移出活动链表
				edges[prelast].next = edges[last].next
				last = edges[last].next
				continue
			}
			keepPrelast := prelast
			if last != nullIdx && (edges[e].y0 > y || edges[last].x < edges[e].x) {
				prelast = last
				last = edges[last].next
			} else if i < total {
				edges[prelast].next = e
				edges[e].next = last
				prelast = e
				i++
				e = i
			} else {
				break
			}
			if draw != 0 {
				if !clipline {
					var x1, x2 int
					if edges[keepPrelast].x > edges[prelast].x {
						x1 = int(edges[prelast].x >> xyShift)
						x2 = int(edges[keepPrelast].x >> xyShift)
					} else {
						x1 = int(edges[keepPrelast].x >> xyShift)
						x2 = int(edges[prelast].x >> xyShift)
					}
					if x1 < w && x2 >= 0 {
						if x1 < 0 {
							x1 = 0
						}
						if x2 >= w {
							x2 = w - 1
						}
						row := mask[y*w : (y+1)*w]
						for x := x1; x <= x2; x++ {
							row[x] = 1
						}
					}
				}
				edges[keepPrelast].x += edges[keepPrelast].dx
				edges[prelast].x += edges[prelast].dx
			}
			draw ^= 1
		}
		// 活动链表按 x 冒泡排序（C++ 的收尾排序）
		keepPrelast := nullIdx
		for {
			prelast = tmpIdx
			last = edges[tmpIdx].next
			lastExchange := nullIdx
			for last != keepPrelast && last != nullIdx && edges[last].next != nullIdx {
				te := edges[last].next
				if edges[last].x > edges[te].x {
					edges[prelast].next = te
					edges[last].next = edges[te].next
					edges[te].next = last
					prelast = te
					lastExchange = prelast
				} else {
					prelast = last
					last = te
				}
			}
			if lastExchange == nullIdx {
				break
			}
			keepPrelast = lastExchange
			if keepPrelast == edges[tmpIdx].next {
				break
			}
		}
	}
}

// FillPolyMask 复刻 box_score_fast 里的 cv2.fillPoly(mask, quad.astype(int32), 1)。
// 顶点按 astype(int32) 截断（math.Trunc），随后走 OpenCV 的轮廓 + 扫描线双路径。
func FillPolyMask(w, h int, poly []Pt) []uint8 {
	mask := make([]uint8, w*h)
	if w <= 0 || h <= 0 || len(poly) < 2 {
		return mask
	}
	n := len(poly)
	pts := make([][2]int64, n)
	for i, p := range poly {
		pts[i] = [2]int64{int64(math.Trunc(p.X)), int64(math.Trunc(p.Y))}
	}
	edges := make([]polyEdge, 0, n+1)
	for i := 0; i < n; i++ {
		j := i - 1
		if j < 0 {
			j = n - 1
		}
		px0, py0 := pts[j][0]<<xyShift, pts[j][1]
		px1, py1 := pts[i][0]<<xyShift, pts[i][1]
		t0x := int((px0 + xyOne>>1) >> xyShift)
		t1x := int((px1 + xyOne>>1) >> xyShift)
		t0y, t1y := int(py0), int(py1)
		drawLine8(mask, w, h, t0x, t0y, t1x, t1y)

		c0x, c0y := px0, py0
		c1x, c1y := px1, py1
		if uint(t0x) >= uint(w) || uint(t1x) >= uint(w) ||
			uint(t0y) >= uint(h) || uint(t1y) >= uint(h) {
			cx0, cy0, cx1, cy1 := t0x, t0y, t1x, t1y
			clipLineSize(w, h, &cx0, &cy0, &cx1, &cy1)
			if cy0 != cy1 {
				c0y, c1y = int64(cy0), int64(cy1)
				c0x = int64(cx0) << xyShift
				c1x = int64(cx1) << xyShift
			}
		} else {
			c0x += xyOne >> 1
			c1x += xyOne >> 1
		}
		if py0 == py1 {
			continue
		}
		var e polyEdge
		e.dx = (c1x - c0x) / (c1y - c0y)
		if py0 < py1 {
			e.y0, e.y1 = int(py0), int(py1)
			e.x = c0x + (py0-c0y)*e.dx
		} else {
			e.y0, e.y1 = int(py1), int(py0)
			e.x = c1x + (py1-c1y)*e.dx
		}
		edges = append(edges, e)
	}
	// 预留哨兵位（与 C++ 的 edges.reserve(total+1) + push_back(tmp) 对应）
	edges = append(edges, polyEdge{})
	fillEdgeCollection(mask, w, h, edges, len(edges)-1)
	return mask
}

// BoxScoreFast 复刻 paddlex DBPostProcess.box_score_fast。
// pred 是 H*W 的 float32 概率图（按行存储），box 是四边形的 float32 语义点。
func BoxScoreFast(pred []float64, w, h int, box []Pt) float64 {
	minX, maxX := box[0].X, box[0].X
	minY, maxY := box[0].Y, box[0].Y
	for _, p := range box[1:] {
		if p.X < minX {
			minX = p.X
		}
		if p.X > maxX {
			maxX = p.X
		}
		if p.Y < minY {
			minY = p.Y
		}
		if p.Y > maxY {
			maxY = p.Y
		}
	}
	clamp := func(v, hi int) int {
		if v < 0 {
			return 0
		}
		if v > hi {
			return hi
		}
		return v
	}
	xmin := clamp(int(math.Floor(minX)), w-1)
	xmax := clamp(int(math.Ceil(maxX)), w-1)
	ymin := clamp(int(math.Floor(minY)), h-1)
	ymax := clamp(int(math.Ceil(maxY)), h-1)
	local := make([]Pt, len(box))
	for i, p := range box {
		local[i] = Pt{p.X - float64(xmin), p.Y - float64(ymin)}
	}
	mw, mh := xmax-xmin+1, ymax-ymin+1
	if mw <= 0 || mh <= 0 {
		return 0
	}
	mask := FillPolyMask(mw, mh, local)
	sum := 0.0
	cnt := 0
	for y := 0; y < mh; y++ {
		prow := pred[(ymin+y)*w+xmin : (ymin+y)*w+xmin+mw]
		mrow := mask[y*mw : (y+1)*mw]
		for x := 0; x < mw; x++ {
			if mrow[x] != 0 {
				sum += prow[x]
				cnt++
			}
		}
	}
	if cnt == 0 {
		return 0
	}
	return sum / float64(cnt)
}

// ── SortQuadBoxes ───────────────────────────────────────────────────────────

// SortQuadBoxes 复刻 paddlex 的 sort_quad_boxes：
// 先按 (左上角 y, 左上角 x) 稳定排序，再做插入式冒泡把同一行的框按 x 纠正。
func SortQuadBoxes(boxes [][4]Pt) [][4]Pt {
	out := make([][4]Pt, len(boxes))
	copy(out, boxes)
	sort.SliceStable(out, func(a, b int) bool {
		pa, pb := out[a][0], out[b][0]
		if pa.Y != pb.Y {
			return pa.Y < pb.Y
		}
		return pa.X < pb.X
	})
	n := len(out)
	for i := 0; i+1 < n; i++ {
		for j := i; j >= 0; j-- {
			dy := math.Abs(out[j+1][0].Y - out[j][0].Y)
			if dy < 10 && out[j+1][0].X < out[j][0].X {
				out[j], out[j+1] = out[j+1], out[j]
			} else {
				break
			}
		}
	}
	return out
}
