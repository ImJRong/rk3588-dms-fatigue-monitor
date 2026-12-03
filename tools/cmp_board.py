import csv, sys
def load(p):
    rows=[]
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows

pairs = [("PC闭眼", "D:/driver-dms/outputs/perclos_seq_test.csv",
                    "D:/driver-dms/outputs/board/board_seq.csv"),
         ("PC哈欠", "D:/driver-dms/outputs/perclos_yawn_test.csv",
                    "D:/driver-dms/outputs/board/board_yawn.csv")]

for name, pc_p, bd_p in pairs:
    pc = load(pc_p); bd = load(bd_p)
    n = min(len(pc), len(bd))
    same = 0; diff_examples=[]
    for i in range(n):
        a = pc[i]["state"]; b = bd[i]["state"]
        if a==b: same+=1
        elif len(diff_examples)<6: diff_examples.append((i, a, b))
    print("=== %s ===" % name)
    print("  帧数 PC %d / 板 %d    状态一致 %d/%d = %.2f%%" % (len(pc), len(bd), same, n, 100.0*same/n))
    print("  首个不一致: %s" % (diff_examples if diff_examples else "无"))
    # 关键指标对比
    def stat(rows, key):
        return [float(r[key]) for r in rows if r[key] not in ("", "none")]
    print("  PC 最终 perclos %s  板 %.4f" % (pc[-1]["perclos"], float(bd[-1]["perclos"])))
    print("  PC 报警帧 %d  板 %d" % (sum(1 for r in pc if r["alarm"]=="1"), sum(1 for r in bd if r["alarm"]=="1")))
    print("  PC 哈欠次数 %s  板 %s" % (pc[-1]["yawns"], bd[-1]["yawns"]))
    # 找第一个报警帧
    fa_pc = next((float(r["time_sec"]) for r in pc if r["alarm"]=="1"), None)
    fa_bd = next((float(r["time_sec"]) for r in bd if r["alarm"]=="1"), None)
    print("  首次报警 PC %s 秒  板 %s 秒" % (fa_pc, fa_bd))
