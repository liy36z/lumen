// pyclipper / Clipper 6.4.2 的 ClipperOffset 移植。
//
// PaddleX 的 DBPostProcess.unclip 只用到一个分支：
//
//	offset.AddPath(box, JT_ROUND, ET_CLOSEDPOLYGON)
//	offset.Execute(distance)          // distance = area * ratio / arcLength > 0
//
// 本文件逐句移植 .scratch/ocvsrc/clipper642.cpp 的
//
//	AddPath(3811) / FixOrientations(3861) / DoOffset(3958) / OffsetPoint(4131)
//	/ DoRound(4196) / GetUnitNormal(3769) / Round(136) / Area(391)
//	/ Clipper::FixupOutPolygon(3143)
//
// 并在 .scratch/clipper_parity.py 上与 pyclipper 大样本对拍到 0 差异。
//
// 关键坑：
//  1. pyclipper 把 Python float 用 C 强转成整数 → 必须 math.Trunc（不是 round）。
//  2. Execute 收尾会跑 clpr.Execute(ctUnion, ...)，其 FixupOutPolygon 删掉
//     共线/重复顶点；Clipper 默认 m_PreserveCollinear=false，所以三点共线就删。
//     漏掉这一步会多出 4 个共线点（实测 20 vs 16）。
package lumen

import "math"

const (
	defArcTolerance = 0.25
	twoPi           = 2 * math.Pi
)

type ipoint struct{ X, Y int }

// clRound 复刻 clipper642.cpp:136 的 Round(double)。
func clRound(v float64) int {
	if v < 0 {
		return int(math.Trunc(v - 0.5))
	}
	return int(math.Trunc(v + 0.5))
}

// clArea 复刻 clipper642.cpp:391 的 Area(const Path&)。
func clArea(poly []ipoint) float64 {
	size := len(poly)
	if size < 3 {
		return 0
	}
	a := 0.0
	j := size - 1
	for i := 0; i < size; i++ {
		a += (float64(poly[j].X) + float64(poly[i].X)) * (float64(poly[j].Y) - float64(poly[i].Y))
		j = i
	}
	return -a * 0.5
}

// unitNormal 复刻 clipper642.cpp:3769 的 GetUnitNormal。
func unitNormal(p1, p2 ipoint) (float64, float64) {
	if p2.X == p1.X && p2.Y == p1.Y {
		return 0, 0
	}
	dx := float64(p2.X - p1.X)
	dy := float64(p2.Y - p1.Y)
	f := 1.0 / math.Sqrt(dx*dx+dy*dy)
	dx *= f
	dy *= f
	return dy, -dx
}

// slopesEqual 复刻 clipper642.cpp:554 的 SlopesEqual(p1,p2,p3)（int64 全范围版）。
func slopesEqual(p1, p2, p3 ipoint) bool {
	return (p1.Y-p2.Y)*(p2.X-p3.X) == (p1.X-p2.X)*(p2.Y-p3.Y)
}

// fixupOutPolygon 复刻 clipper642.cpp:3143 的 Clipper::FixupOutPolygon。
func fixupOutPolygon(pts []ipoint) []ipoint {
	n := len(pts)
	if n == 0 {
		return nil
	}
	nxt := make([]int, n)
	prv := make([]int, n)
	for i := range nxt {
		nxt[i] = (i + 1) % n
		prv[i] = (i - 1 + n) % n
	}
	pp := 0
	lastOK := -1
	guard := 0
	for {
		guard++
		if guard > 8*n+64 {
			break
		}
		if prv[pp] == pp || prv[pp] == nxt[pp] {
			return nil
		}
		p, pn, pv := pts[pp], pts[nxt[pp]], pts[prv[pp]]
		if p == pn || p == pv || slopesEqual(pv, p, pn) {
			lastOK = -1
			a, b := prv[pp], nxt[pp]
			nxt[a] = b
			prv[b] = a
			pp = a
		} else if pp == lastOK {
			break
		} else {
			if lastOK < 0 {
				lastOK = pp
			}
			pp = nxt[pp]
		}
	}
	out := make([]ipoint, 0, n)
	cur := pp
	for {
		out = append(out, pts[cur])
		cur = nxt[cur]
		if cur == pp || len(out) > n {
			break
		}
	}
	return out
}

// offsetClosedPolygon 复刻 ClipperOffset 对一条 etClosedPolygon 路径做 jtRound 偏移。
// 输入是 float 点列（会被截断成整数），返回偏移后的整数点列。
func offsetClosedPolygon(pts []Pt, delta float64) []ipoint {
	// pyclipper 的 IntPoint(p[0], p[1]) 是 C 风格强转（向零截断）
	path := make([]ipoint, len(pts))
	for i, p := range pts {
		path[i] = ipoint{int(math.Trunc(p.X)), int(math.Trunc(p.Y))}
	}
	if len(path) == 0 {
		return nil
	}
	// AddPath：去掉尾部与首点重复的段，再去掉相邻重复点
	highI := len(path) - 1
	for highI > 0 && path[0] == path[highI] {
		highI--
	}
	contour := make([]ipoint, 0, len(path))
	contour = append(contour, path[0])
	for i := 1; i <= highI; i++ {
		if contour[len(contour)-1] != path[i] {
			contour = append(contour, path[i])
		}
	}
	if len(contour) < 3 {
		return nil // etClosedPolygon 且顶点数 < 3 → AddPath 丢弃
	}
	src := contour
	// FixOrientations：面积 < 0 时反转整条路径
	if clArea(src) < 0 {
		rev := make([]ipoint, len(src))
		for i := range src {
			rev[i] = src[len(src)-1-i]
		}
		src = rev
	}
	if delta == 0 {
		return nil
	}

	n := len(src)
	nrmX := make([]float64, n)
	nrmY := make([]float64, n)
	for j := 0; j < n-1; j++ {
		nrmX[j], nrmY[j] = unitNormal(src[j], src[j+1])
	}
	nrmX[n-1], nrmY[n-1] = unitNormal(src[n-1], src[0])

	// DoOffset：步长与每次旋转的 sin/cos
	absDelta := math.Abs(delta)
	y := defArcTolerance
	if defArcTolerance > absDelta*defArcTolerance {
		y = absDelta * defArcTolerance
	}
	steps := math.Pi / math.Acos(1-y/absDelta)
	if steps > absDelta*math.Pi {
		steps = absDelta * math.Pi
	}
	mSin := math.Sin(twoPi / steps)
	mCos := math.Cos(twoPi / steps)
	stepsPerRad := steps / twoPi
	if delta < 0 {
		mSin = -mSin
	}

	dest := make([]ipoint, 0, n*4)
	pt := func(j int, nx, ny float64) ipoint {
		return ipoint{clRound(float64(src[j].X) + nx*delta), clRound(float64(src[j].Y) + ny*delta)}
	}
	k := n - 1
	for j := 0; j < n; j++ {
		sinA := nrmX[k]*nrmY[j] - nrmX[j]*nrmY[k]
		if math.Abs(sinA*delta) < 1.0 {
			cosA := nrmX[k]*nrmX[j] + nrmY[j]*nrmY[k]
			if cosA > 0 {
				dest = append(dest, pt(j, nrmX[k], nrmY[k]))
				k = j
				continue
			}
		} else {
			if sinA > 1.0 {
				sinA = 1.0
			} else if sinA < -1.0 {
				sinA = -1.0
			}
		}
		if sinA*delta < 0 {
			dest = append(dest, pt(j, nrmX[k], nrmY[k]))
			dest = append(dest, src[j])
			dest = append(dest, pt(j, nrmX[j], nrmY[j]))
		} else {
			// jtRound → DoRound
			a := math.Atan2(sinA, nrmX[k]*nrmX[j]+nrmY[k]*nrmY[j])
			rsteps := clRound(stepsPerRad * math.Abs(a))
			if rsteps < 1 {
				rsteps = 1
			}
			X, Y := nrmX[k], nrmY[k]
			for i := 0; i < rsteps; i++ {
				dest = append(dest, pt(j, X, Y))
				x2 := X
				X = X*mCos - mSin*Y
				Y = x2*mSin + Y*mCos
			}
			dest = append(dest, pt(j, nrmX[j], nrmY[j]))
		}
		k = j
	}
	return fixupOutPolygon(dest)
}

// Unclip 复刻 PaddleX DBPostProcess.unclip：
//
//	area = contourArea(box); length = arcLength(box, True)
//	expanded = ClipperOffset().AddPath(box, JT_ROUND, ET_CLOSEDPOLYGON).Execute(area*ratio/length)
//
// 入参 box 是 get_mini_boxes 的 float32 结果，返回展开后的整数点列。
func Unclip(box []Pt, ratio float64) []Pt {
	area := ContourArea(box)
	length := ArcLength(box, true)
	if length == 0 {
		return nil
	}
	expanded := offsetClosedPolygon(box, area*ratio/length)
	out := make([]Pt, len(expanded))
	for i, p := range expanded {
		out[i] = Pt{X: float64(p.X), Y: float64(p.Y)}
	}
	return out
}
