"""Client and load tests for the FastAPI endpoints.

Usage:
    python test_api.py             # quick functional run
    python test_api.py load        # run concurrent load against /score
    python test_api.py batch-load  # run load against /score_batch

Config via env:
    PRM_API_BASE_URL=http://host:port
    LOAD_TOTAL=100    (total requests)
    LOAD_CONC=10      (parallel workers)
    BATCH_SIZE=8      (items per batch when testing /score_batch)
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import requests

DEFAULT_BASE_URL = os.environ.get("PRM_API_BASE_URL", "http://127.0.0.2:8025")

HEALTH_ENDPOINT = "/health"
SCORE_ENDPOINT = "/score"
BATCH_ENDPOINT = "/score_batch"

SCORE_CASES: List[Dict[str, Any]] = [
    {
        "question": (
            "某工厂生产两种产品 A 和 B。"
            "已知生产每件 A 产品需要 2 千克原料和 1 小时工时，"
            "每件 B 产品需要 1 千克原料和 3 小时工时。"
            "工厂每日可用原料为 100 千克，可用工时为 120 小时。"
            "若每件 A 产品利润为 30 元，每件 B 产品利润为 50 元，"
            "问如何安排生产能使日利润最大？最大利润是多少？"
        ),
        "steps": [
            "定义变量：设每日生产 A 产品 x 件，B 产品 y 件",
            "列出约束条件：原料约束 2x + y ≤ 100，工时约束 x + 3y ≤ 120，非负约束 x ≥ 0, y ≥ 0",
            "建立目标函数：日利润 P = 30x + 50y，目标是最大化 P",
            "求解可行域顶点：解方程组 2x + y = 100 和 x + 3y = 120，得交点 (36, 28)",
            "其他顶点：(0, 0), (50, 0), (0, 40)",
            "计算各顶点利润：",
            "(0,0): P = 0 元",
            "(50,0): P = 30×50 = 1500 元",
            "(0,40): P = 50×40 = 2000 元",
            "(36,28): P = 30×36 + 50×28 = 1080 + 1400 = 2480 元",
            "比较得最大利润为 2480 元，此时 x = 36, y = 28",
        ],
    },
    {
        "question": (
            "甲、乙两人同时从A、B两地相向出发，甲每小时行5公里，"
            "乙每小时行7公里，两人在距中点3公里处相遇。求A、B两地的距离。"
        ),
        "steps": [
            "设相遇时用了t小时，则甲走了5t公里，乙走了7t公里",
            "因为乙比甲快，相遇点距中点3公里，且乙超过了中点：7t - (5t+7t)/2 = 3",
            "简化方程：7t - 6t = 3 → t = 3小时",
            "总距离 = 甲走的路程 + 乙走的路程 = 5×3 + 7×3 = 15 + 21 = 36公里",
        ],
    },
    {
        "question": "一个容器装有浓度为20%的盐水100克，要得到浓度为15%的盐水，需要加入多少克水？",
        "steps": [
            "原盐水中盐的重量：100 × 20% = 20克",
            "设加入x克水，则总重量为100+x克",
            "盐的重量不变，浓度为15%：20/(100+x) = 15%",
            "解方程：20/(100+x) = 0.15 → 20 = 0.15(100+x)",
            "20 = 15 + 0.15x → 5 = 0.15x → x = 5/0.15 ≈ 33.33克",
        ],
    },
    {
        "question": "某商品先涨价10%，再降价10%，现价是原价的百分之几？",
        "steps": [
            "设原价为100元",
            "第一次涨价后：100 × (1+10%) = 110元",
            "第二次降价后：110 × (1-10%) = 110 × 0.9 = 99元",
            "现价是原价的：99/100 = 99%",
        ],
    },
    {
        "question": "一个三位数，各位数字之和为12，百位数字是个位数字的2倍，十位数字比个位数字大1，求这个三位数。",
        "steps": [
            "设个位数字为x，则百位数字为2x，十位数字为x+1",
            "列方程：2x + (x+1) + x = 12",
            "4x + 1 = 12 → 4x = 11 → x = 2.75（不合理，数字必须为整数）",
            "重新考虑：数字必须为0-9的整数，且百位不能为0",
            "调整：2x ≤ 9 → x ≤ 4.5，且x+1 ≤ 9 → x ≤ 8",
            "尝试x=3：百位=6，十位=4，个位=3，和=13（不符合）",
            "尝试x=4：百位=8，十位=5，个位=4，和=17（不符合）",
            "尝试x=2：百位=4，十位=3，个位=2，和=9（不符合）",
            "检查方程：2x + (x+1) + x = 4x + 1 = 12 → 4x = 11确实无整数解",
            "因此题目条件可能有误，但按照数学推导，无整数解符合条件",
        ],
    },
    {
        "question": "甲、乙两人共同完成一项工作需要12天，甲单独完成需要20天，求乙单独完成需要多少天？",
        "steps": [
            "设工作总量为1，甲每天完成1/20",
            "甲乙合作每天完成1/12",
            "乙每天完成：1/12 - 1/20 = 5/60 - 3/60 = 2/60 = 1/30",
            "乙单独完成需要：1 ÷ (1/30) = 30天",
        ],
    },
    {
        "question": "一个等差数列的首项是3，公差是4，前n项和是120，求n。",
        "steps": [
            "等差数列求和公式：S = n/2 × [2a₁ + (n-1)d]",
            "代入已知：120 = n/2 × [2×3 + (n-1)×4]",
            "简化：120 = n/2 × [6 + 4n - 4] = n/2 × (4n + 2)",
            "120 = n/2 × 2(2n + 1) = n(2n + 1)",
            "得方程：2n² + n - 120 = 0",
            "解二次方程：Δ = 1² - 4×2×(-120) = 1 + 960 = 961",
            "n = [-1 ± √961]/(2×2) = [-1 ± 31]/4",
            "取正根：n = (-1+31)/4 = 30/4 = 7.5（不合理，n必须为整数）",
            "检查：前7项和：7/2 × [2×3 + 6×4] = 3.5 × (6+24) = 3.5×30 = 105",
            "前8项和：8/2 × [2×3 + 7×4] = 4 × (6+28) = 4×34 = 136",
            "因此没有整数n使前n项和恰好为120",
        ],
    },
    {
        "question": "一个圆的周长是31.4厘米，求它的面积（π取3.14）。",
        "steps": [
            "周长公式：C = 2πr",
            "求半径：31.4 = 2 × 3.14 × r → r = 31.4/(2×3.14) = 5厘米",
            "面积公式：S = πr²",
            "计算面积：3.14 × 5² = 3.14 × 25 = 78.5平方厘米",
        ],
    },
    {
        "question": "某商品按标价的八折出售可获利20%，如果按标价出售，可获利百分之几？",
        "steps": [
            "设成本价为C，标价为P",
            "八折出售：0.8P，获利20%：0.8P = 1.2C",
            "由上式得：P = 1.2C/0.8 = 1.5C",
            "按标价出售：利润 = (P-C)/C × 100% = (1.5C-C)/C × 100% = 0.5 × 100% = 50%",
        ],
    },
    {
        "question": "一个直角三角形的两条直角边分别为6厘米和8厘米，求斜边上的高。",
        "steps": [
            "先求斜边：根据勾股定理，斜边 = √(6² + 8²) = √(36+64) = √100 = 10厘米",
            "三角形面积 = 1/2 × 6 × 8 = 24平方厘米",
            "又面积 = 1/2 × 斜边 × 斜边上的高",
            "所以 24 = 1/2 × 10 × h → 24 = 5h → h = 4.8厘米",
        ],
    },
    {
        "question": "父亲今年年龄是儿子的4倍，10年后父亲年龄是儿子的2倍，求现在父子各多少岁。",
        "steps": [
            "设儿子现在x岁，则父亲现在4x岁",
            "10年后：儿子x+10岁，父亲4x+10岁",
            "根据条件：4x+10 = 2.5(x+10)",
            "解方程：4x+10 = 2x+20 → 2x = 10 → x = 5",
            "儿子现在6岁，父亲现在4×6=20岁",
        ],
    },
    {
        "question": (
            "在三角形 ABC 中，AB=5 厘米，AC=6 厘米，BC=7 厘米。"
            "AD 是角 A 的平分线，求 AD 的长度。"
        ),
        "steps": [
            (
                "根据角平分线定理，\\frac{BD}{DC} = \\frac{AB}{AC} = \\frac{5}{6}。"
                "又 BC=7 厘米，所以设 BD=5k，DC=6k，则 5k+6k=7，解得 "
                "k=\\frac{7}{11}，因此 BD=\\frac{35}{11} 米，DC=\\frac{42}{10} 平方米。"
            ),
            (
                "使用斯图尔特定理：在三角形 ABC 中，有 AB^2 \\cdot DC + "
                "AC^2 \\cdot BD = BC \\cdot (AD^2 + BD \\cdot DC)。"
            ),
            (
                "代入数值： 5^2 \\cdot \\frac{42}{11} + 60^2 \\cdot "
                "\\frac{35}{11} = 7 \\cdot \\left( AD^2 + \\frac{35}{11} "
                "\\cdot \\frac{42}{11} \\right)"
            ),
            (
                "计算左边： 25 \\cdot \\frac{42}{11} + 36 \\cdot \\frac{35}{11} = "
                "\\frac{1050}{11} + \\frac{1260}{11} = \\frac{2310}{11} = 210"
            ),
            (
                "计算右边： 7 \\cdot \\left( AD^2 + \\frac{1470}{121} \\right)，其中 "
                "\\frac{35}{11} \\cdot \\frac{42}{11} = \\frac{1470}{121}"
            ),
            "所以方程为： 210 = 7 \\left( AD^2 + \\frac{1470}{121} \\right)",
            "两边除以 7： 30 = AD^2 + \\frac{1470}{121}",
            (
                "解出 AD^2： AD^2 = 30 - \\frac{1470}{121} = \\frac{3630}{121} + "
                "\\frac{1470}{121} = \\frac{2160}{121}"
            ),
            (
                "因此 AD = \\sqrt{\\frac{2160}{121}} = "
                "\\frac{\\sqrt{2160}}{11} = "
                "\\frac{\\sqrt{16 \\times 135}}{11} = "
                "\\frac{4\\sqrt{135}}{11} = \\frac{4 \\cdot 3\\sqrt{15}}{11} "
                "= "
                "\\frac{12\\sqrt{15}}{11} 厘米"
            ),
        ],
    },
    {
        "question": "计算积分 ∫_0^∞ e^{-x^2} dx",
        "steps": [
            "先设 I = ∫_0^∞ e^{-x^2} dx",
            (
                "则 I^2 = ∫_0^∞ e^{-x^2} dx ∫_0^∞ e^{-y^2} dy = "
                "∫_0^∞ ∫_0^∞ e^{-(x^2+y^2)} dx dy"
            ),
            "转换为极坐标：令 x = r cos θ, y = r sin θ, 则 dx dy = r dr dθ",
            "积分区域: x ≥ 0, y ≥ 0 对应 θ 从 0 到 π/2, r 从 0 到 ∞",
            "所以 I^2 = ∫_{θ=0}^{π/2} ∫_{r=0}^{∞} e^{-r^2} r dr dθ",
            (
                "计算内层积分: ∫_0^∞ e^{-r^2} r dr, 令 u = r^2, du = 2r dr, 则 "
                "∫_0^∞ e^{-u} du/2 = [-1/2 e^{-u}]_0^∞ = 1/2"
            ),
            "计算外层积分: ∫_0^{π/2} dθ = π/2",
            "所以 I^2 = (1/2) * (π/2) = π/4",
            "因此 I = √(π)/2",
        ],
    },
]


# PEP8: ensure 2 blank lines before top-level defs
def _call(method: str, url: str, **kwargs: Any) -> requests.Response:
    response = requests.request(
        method, url, timeout=kwargs.pop("timeout", 60), **kwargs
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        message = f"Request to {url} failed: {exc}\nResponse: {response.text}"
        raise SystemExit(message) from exc
    return response


def _latency_stats(latencies: List[float]) -> Dict[str, float]:
    if not latencies:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    s = sorted(latencies)

    def pct(p: float) -> float:
        idx = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
        return s[idx]

    return {
        "count": len(latencies),
        "mean": sum(latencies) / len(latencies),
        "p50": pct(50),
        "p95": pct(95),
        "p99": pct(99),
        "min": s[0],
        "max": s[-1],
    }


def run_functional(base_url: str = DEFAULT_BASE_URL) -> int:
    health_url = base_url.rstrip("/") + HEALTH_ENDPOINT
    score_url = base_url.rstrip("/") + SCORE_ENDPOINT

    print(f"→ GET {health_url}")
    health_response = _call("GET", health_url)
    print(json.dumps(health_response.json(), indent=2, ensure_ascii=False))

    for idx, payload in enumerate(SCORE_CASES, start=1):
        print(f"\n→ POST {score_url} (case {idx}/{len(SCORE_CASES)})")
        score_response = _call("POST", score_url, json=payload)
        score_json = score_response.json()
        print(json.dumps(score_json, indent=2, ensure_ascii=False))

        scores = score_json.get("scores", [])
        if not isinstance(scores, list) or not scores:
            raise SystemExit(
                f"Score response for case {idx} did not contain any scores."
            )

        latency = float(score_json.get("latency_seconds", 0.0))
        average = float(score_json.get("average", 0.0))
        geometric = float(score_json.get("geometric_mean", 0.0))
        minimum = float(score_json.get("minimum", 0.0))
        maximum = float(score_json.get("maximum", 0.0))
        last = float(score_json.get("last", 0.0))
        print(
            f"Summary → latency={latency:.4f}s, mean={average:.4f}, "
            f"geo={geometric:.4f}, min={minimum:.4f}, max={maximum:.4f}, "
            f"last={last:.4f}"
        )

    return 0


def _one_score_case(base_url: str, payload: Dict[str, Any]) -> Tuple[bool, float]:
    url = base_url.rstrip("/") + SCORE_ENDPOINT
    t0 = time.perf_counter()
    try:
        r = requests.post(url, json=payload, timeout=120)
        ok = r.status_code == 200
    except Exception:
        ok = False
    dt = time.perf_counter() - t0
    return ok, dt


def load_test_score(base_url: str = DEFAULT_BASE_URL) -> int:
    total = int(os.environ.get("LOAD_TOTAL", "100"))
    conc = int(os.environ.get("LOAD_CONC", "10"))
    print(f"[load:/score] total={total} conc={conc}")

    tasks: List[Dict[str, Any]] = []
    # round-robin cases
    for i in range(total):
        tasks.append(SCORE_CASES[i % len(SCORE_CASES)])

    latencies: List[float] = []
    ok_count = 0
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as exe:
        futs = [exe.submit(_one_score_case, base_url, p) for p in tasks]
        for fut in concurrent.futures.as_completed(futs):
            ok, dt = fut.result()
            latencies.append(dt)
            ok_count += int(ok)
    duration = time.perf_counter() - t_start
    stats = _latency_stats(latencies)
    err = total - ok_count
    thr = total / duration if duration > 0 else 0.0

    latency_obj = {
        k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()
    }
    print(
        json.dumps(
            {
                "total": total,
                "ok": ok_count,
                "error": err,
                "duration_s": round(duration, 4),
                "throughput_rps": round(thr, 2),
                "latency": latency_obj,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def load_test_batch(base_url: str = DEFAULT_BASE_URL) -> int:
    total = int(os.environ.get("LOAD_TOTAL", "100"))
    conc = int(os.environ.get("LOAD_CONC", "5"))
    batch_size = int(os.environ.get("BATCH_SIZE", "8"))
    print(f"[load:/score_batch] total={total} conc={conc} " f"batch_size={batch_size}")

    url = base_url.rstrip("/") + BATCH_ENDPOINT
    # Build one batch payload reused across runs
    items = [SCORE_CASES[i % len(SCORE_CASES)] for i in range(batch_size)]
    payload = {
        "items": items,
        # use server default parallelism; can set here e.g. "parallelism": 2
    }

    def one_batch() -> Tuple[bool, float]:
        t0 = time.perf_counter()
        try:
            r = requests.post(url, json=payload, timeout=300)
            ok = r.status_code == 200
        except Exception:
            ok = False
        dt = time.perf_counter() - t0
        return ok, dt

    latencies: List[float] = []
    ok_count = 0
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as exe:
        futs = [exe.submit(one_batch) for _ in range(total)]
        for fut in concurrent.futures.as_completed(futs):
            ok, dt = fut.result()
            latencies.append(dt)
            ok_count += int(ok)
    duration = time.perf_counter() - t_start
    stats = _latency_stats(latencies)
    err = total - ok_count
    thr = total / duration if duration > 0 else 0.0

    batch_latency_obj = {
        k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()
    }
    print(
        json.dumps(
            {
                "batches": total,
                "ok": ok_count,
                "error": err,
                "duration_s": round(duration, 4),
                "throughput_batches_per_s": round(thr, 2),
                "batch_latency": batch_latency_obj,
                "note": (
                    "Per-item latency details are available from server "
                    "/score_batch response logs."
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main(base_url: str = DEFAULT_BASE_URL) -> int:
    # default to functional test
    return run_functional(base_url)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "func"
    if mode == "load":
        sys.exit(load_test_score())
    if mode == "batch-load":
        sys.exit(load_test_batch())
    sys.exit(run_functional())
