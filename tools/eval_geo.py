# -*- coding: utf-8 -*-
"""dms_geo 离线评测：汇总主程序输出的逐帧 CSV，给出可量化指标。

用法（项目根目录）：
    python3 tools/eval_geo.py outputs/test1_geo.csv outputs/test2_geo.csv
    python3 tools/eval_geo.py "outputs/*_geo.csv"
    python3 tools/eval_geo.py outputs/*_geo.csv --labels labels.csv --out outputs/eval_report.md

指标分两类：
  1. 始终输出：时长、帧数、有效/闭眼/哈欠占比、分心告警时长、最高等级、最大 PERCLOS；
  2. 提供 --labels 时输出事件精确率/召回率/F1。

labels.csv 格式（每行一个真值区间）：
    csv,event,start_sec,end_sec
    test1_geo.csv,closed,18.0,23.0
    test1_geo.csv,yawn,25.0,27.5
    test1_geo.csv,distracted,40.0,44.0

event 支持 closed / yawn / distracted；csv 可写文件名或去掉 _geo.csv 的文件名。
预测区间：closed = closed_sec 达到阈值（默认 0.5s，过滤眨眼），
          yawn = state 为 YAWN，distracted = dist_alert 为 1。
区间有重叠即算命中（一对一匹配），匹配容差可用 --match-tol 调整。
"""

import argparse
import csv
import glob
import os
import statistics
import sys

REQUIRED_COLUMNS = {
    "time_sec", "state", "ear", "mar", "closed_sec", "perclos",
    "level", "conclusion", "dist_ratio", "dist_sec", "dist_dir", "dist_alert",
}
EVENTS = ("closed", "yawn", "distracted")
INVALID_STATES = {"INVALID", "CALIB"}


def to_float(value, field, row_no, path):
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("%s 第 %d 行：%s 不是数值（%r）" % (path, row_no, field, value))


def to_int(value, field, row_no, path):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        raise ValueError("%s 第 %d 行：%s 不是整数（%r）" % (path, row_no, field, value))


def resolve_inputs(patterns):
    """展开通配符和目录；不传参数时默认查 outputs/*_geo.csv。"""
    if not patterns:
        patterns = [os.path.join("outputs", "*_geo.csv")]
    files = []
    for pattern in patterns:
        if os.path.isdir(pattern):
            hits = sorted(glob.glob(os.path.join(pattern, "*_geo.csv")))
        elif any(ch in pattern for ch in "*?[]"):
            hits = sorted(glob.glob(pattern))
        else:
            hits = [pattern]
        for path in hits:
            if path not in files:
                files.append(path)
    return files


def load_frames(path):
    """读取一帧 CSV；只接受当前 dms_geo 的表头，拒绝旧版 CSV 防止误算。"""
    with open(path, "r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if not reader.fieldnames:
            raise ValueError("%s 是空文件" % path)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(
                "%s 不是当前主程序输出，缺少列：%s\n"
                "  请用 build/dms_geo 重新生成 CSV（旧 Python 原型/旧实验 CSV 的列不同）。"
                % (path, ", ".join(sorted(missing))))
        rows = []
        for row_no, raw in enumerate(reader, start=2):
            if not any((v or "").strip() for v in raw.values()):
                continue
            rows.append({
                "time_sec": to_float(raw["time_sec"], "time_sec", row_no, path),
                "state": (raw["state"] or "").strip().upper(),
                "ear": to_float(raw["ear"], "ear", row_no, path),
                "mar": to_float(raw["mar"], "mar", row_no, path),
                "closed_sec": to_float(raw["closed_sec"], "closed_sec", row_no, path),
                "perclos": to_float(raw["perclos"], "perclos", row_no, path),
                "level": to_int(raw["level"], "level", row_no, path),
                "conclusion": (raw["conclusion"] or "").strip(),
                "dist_ratio": to_float(raw["dist_ratio"], "dist_ratio", row_no, path),
                "dist_sec": to_float(raw["dist_sec"], "dist_sec", row_no, path),
                "dist_alert": to_int(raw["dist_alert"], "dist_alert", row_no, path),
                "invalid_reason": to_int(raw.get("invalid_reason", "0") or "0",
                                         "invalid_reason", row_no, path),
            })
    if not rows:
        raise ValueError("%s 没有数据行" % path)
    return rows


def median_dt(rows):
    if len(rows) < 2:
        return 0.04
    diffs = [b["time_sec"] - a["time_sec"]
             for a, b in zip(rows[:-1], rows[1:])
             if b["time_sec"] > a["time_sec"]]
    return statistics.median(diffs) if diffs else 0.04


def extract_runs(rows, predicate, merge_gap=0.25):
    """把逐帧布尔值压成时间区间，并把短于 merge_gap 的断点接起来。"""
    dt = median_dt(rows)
    runs = []
    start = prev = None
    for row in rows:
        t = row["time_sec"]
        if predicate(row):
            if start is None:
                start = t
            elif t - prev > merge_gap:
                runs.append([start, prev + dt])
                start = t
            prev = t
        elif start is not None and t - prev > merge_gap:
            runs.append([start, prev + dt])
            start = prev = None
    if start is not None:
        runs.append([start, prev + dt])
    return runs


def predict_events(rows, closed_sec, merge_gap):
    valid = lambda r: r["state"] not in INVALID_STATES
    return {
        "closed": extract_runs(
            rows, lambda r: valid(r) and r["closed_sec"] >= closed_sec, merge_gap),
        "yawn": extract_runs(
            rows, lambda r: r["state"] == "YAWN", merge_gap),
        "distracted": extract_runs(
            rows, lambda r: valid(r) and r["dist_alert"] == 1, merge_gap),
    }


def summarize(path, rows, closed_sec, merge_gap):
    n = len(rows)
    dt = median_dt(rows)
    duration = rows[-1]["time_sec"] - rows[0]["time_sec"] + dt
    valid_n = sum(1 for r in rows if r["state"] not in INVALID_STATES)
    closed_n = sum(1 for r in rows if r["state"] == "CLOSED")
    yawn_n = sum(1 for r in rows if r["state"] == "YAWN")
    calib_n = sum(1 for r in rows if r["state"] == "CALIB")
    dist_sec = sum(dt for r in rows if r["state"] not in INVALID_STATES
                   and r["dist_alert"] == 1)
    events = predict_events(rows, closed_sec, merge_gap)
    inv = {}
    for r in rows:
        reason = r["invalid_reason"]
        if 1 <= reason <= 5:
            inv[reason] = inv.get(reason, 0) + 1
    return {
        "path": path,
        "name": os.path.basename(path),
        "frames": n,
        "duration": duration,
        "valid_pct": 100.0 * valid_n / n,
        "closed_pct": 100.0 * closed_n / n,
        "yawn_pct": 100.0 * yawn_n / n,
        "calib_pct": 100.0 * calib_n / n,
        "dist_sec": dist_sec,
        "max_level": max(r["level"] for r in rows),
        "max_perclos": max(r["perclos"] for r in rows) * 100.0,
        "conclusion": rows[-1]["conclusion"],
        "events": events,
        "invalid_reasons": inv,
    }


def canonical_key(path):
    """统一成不带目录、不带 .csv 和 _geo 后缀的名字，避免同一标注重复计数。"""
    base = os.path.basename(path.replace("\\", "/"))
    stem = os.path.splitext(base)[0]
    if stem.endswith("_geo"):
        stem = stem[:-len("_geo")]
    return stem


def load_labels(path):
    """读取真值区间，按规范化后的 CSV 名分组。"""
    labels = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        need = {"csv", "event", "start_sec", "end_sec"}
        if not reader.fieldnames or not need.issubset(reader.fieldnames):
            raise ValueError("%s 表头必须是 csv,event,start_sec,end_sec" % path)
        for row_no, raw in enumerate(reader, start=2):
            if not any((v or "").strip() for v in raw.values()):
                continue
            csv_name = (raw["csv"] or "").strip()
            event = (raw["event"] or "").strip().lower()
            if event not in EVENTS:
                raise ValueError("%s 第 %d 行：event 必须是 %s" %
                                 (path, row_no, "/".join(EVENTS)))
            start = to_float(raw["start_sec"], "start_sec", row_no, path)
            end = to_float(raw["end_sec"], "end_sec", row_no, path)
            if start < 0 or end <= start:
                raise ValueError("%s 第 %d 行：需要 0 <= start_sec < end_sec" %
                                 (path, row_no))
            key = canonical_key(csv_name)
            labels.setdefault(key, {}).setdefault(event, []).append((start, end))
    return labels


def match_group(gt, pred, tol):
    """一对一按时间最近匹配；区间在容差内重叠即算 TP。"""
    pred_left = list(pred)
    tp = 0
    for gs, ge in gt:
        best = None
        best_dist = None
        for i, (ps, pe) in enumerate(pred_left):
            # 允许容差：预测区间向外扩 tol 后与真值有重叠
            if min(pe + tol, ge) > max(ps - tol, gs):
                dist = abs((ps + pe) / 2.0 - (gs + ge) / 2.0)
                if best_dist is None or dist < best_dist:
                    best = i
                    best_dist = dist
        if best is not None:
            tp += 1
            pred_left.pop(best)
    fp = len(pred_left)
    fn = len(gt) - tp
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def render(summaries, label_path, labels, tol):
    lines = []
    lines.append("| 文件 | 时长s | 帧数 | 有效% | 闭眼% | 哈欠% | 分心告警s | 最高等级 | 最大PERCLOS | 结论 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for s in summaries:
        lines.append(
            "| %s | %.1f | %d | %.1f | %.1f | %.1f | %.1f | L%d | %.1f%% | %s |" %
            (s["name"], s["duration"], s["frames"], s["valid_pct"],
             s["closed_pct"], s["yawn_pct"], s["dist_sec"], s["max_level"],
             s["max_perclos"], s["conclusion"]))
    total_frames = sum(s["frames"] for s in summaries)
    total_sec = sum(s["duration"] for s in summaries)
    lines.append("")
    lines.append("汇总：%d 段，%.1f 秒，%d 帧；分心告警共 %.1f 秒。"
                 % (len(summaries), total_sec, total_frames,
                    sum(s["dist_sec"] for s in summaries)))
    lines.append("")

    if not label_path:
        lines.append("未提供 --labels：本次只输出运行统计；要算事件精确率/召回率/F1，请按脚本开头的格式补 labels.csv。")
        return lines

    # 把每个输入文件对应的真值区间取出来
    matched_files = {}
    for s in summaries:
        gt = {}
        spans = labels.get(canonical_key(s["path"]), {})
        for event, items in spans.items():
            gt.setdefault(event, []).extend(items)
        matched_files[s["path"]] = gt
    if not any(matched_files.values()):
        raise ValueError("%s 里没有匹配到任何输入 CSV（检查 csv 列的文件名）" % label_path)

    lines.append("| 事件 | 标注数 | 预测数 | TP | FP | FN | 精确率 | 召回率 | F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    total_tp = total_fp = total_fn = 0
    for event in EVENTS:
        gt_all, pred_all = [], []
        for s in summaries:
            gt_all.extend(matched_files[s["path"]].get(event, []))
            pred_all.extend(s["events"][event])
        tp, fp, fn = match_group(gt_all, pred_all, tol)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        p, r, f1 = prf(tp, fp, fn)
        lines.append("| %s | %d | %d | %d | %d | %d | %.2f | %.2f | %.2f |" %
                     (event, len(gt_all), len(pred_all), tp, fp, fn, p, r, f1))
    p, r, f1 = prf(total_tp, total_fp, total_fn)
    lines.append("| 合计(micro) | %d | %d | %d | %d | %d | %.2f | %.2f | %.2f |" %
                 (total_tp + total_fn, total_tp + total_fp, total_tp, total_fp,
                  total_fn, p, r, f1))
    lines.append("")
    lines.append("匹配口径：同文件同事件、区间重叠（容差 %.2fs）即命中，一对一配对。" % tol)
    return lines


def main():
    ap = argparse.ArgumentParser(description="汇总 dms_geo 逐帧 CSV 的离线评测指标")
    ap.add_argument("csv", nargs="*", help="CSV 路径、目录或通配符；默认 outputs/*_geo.csv")
    ap.add_argument("--labels", help="可选真值区间 CSV：csv,event,start_sec,end_sec")
    ap.add_argument("--out", help="把报告同时写成 Markdown 文件")
    ap.add_argument("--closed-sec", type=float, default=0.5,
                    help="预测闭眼事件所需 closed_sec（默认 0.5s）")
    ap.add_argument("--merge-gap", type=float, default=0.25,
                    help="相邻帧断点小于该值就合并为同一事件（默认 0.25s）")
    ap.add_argument("--match-tol", type=float, default=0.25,
                    help="真值/预测区间匹配容差（默认 0.25s）")
    args = ap.parse_args()

    files = resolve_inputs(args.csv)
    if not files:
        ap.error("找不到 CSV。先跑 build/dms_geo 生成 outputs/<视频名>_geo.csv，或显式传入路径。")

    summaries = []
    try:
        for path in files:
            rows = load_frames(path)
            summaries.append(summarize(path, rows, args.closed_sec, args.merge_gap))
        labels = load_labels(args.labels) if args.labels else None
        lines = render(summaries, args.labels, labels, args.match_tol)
    except (OSError, ValueError) as exc:
        print("[错误] %s" % exc, file=sys.stderr)
        return 2

    text = "\n".join(lines)
    print(text)
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(text + "\n")
        print("\n报告写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())