"""Stage 5 read-only source checks and Markdown tables. Run with Python, pandas and NumPy."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
V1 = "formal-v1-confirmed-01"
RUN = "enhancement-v1-formal-20261124-01"
RESULT = "9a61eec7cd75700ffc4d5f932a1e0578eaded65f"
CODE = "504eeeeae1a9d357eabf4b726c0d459b182189df"
AUDIT = ROOT / "execution" / V1 / "audit"
OLD = ROOT / "analysis" / V1
EXT = ROOT / "analysis/extension-v1"
ENH = EXT / "enhancement"
S4 = ENH / "runs" / RUN
BACK = ROOT / "env/s4-20261124/outputs"
QDIR = BACK / "course_enhancement_v1_quality" / RUN
DATA = {"dtd": "DTD", "oxford_flowers": "Flowers102"}
METHOD = {"clip": "Zero-shot CLIP", "maple": "MaPLe", "tcpt": "MaPLe+TCPT", "promptsrc": "PromptSRC"}
TYPE = {"gaussian_noise": "Noise", "gaussian_blur": "Blur", "gamma_darkening": "Gamma"}
KEY = ["dataset", "method", "corruption", "level"]
COND = ["dataset", "corruption", "level"]
SPLIT = COND + ["group"]
METRICS = {"base_accuracy": "base_accuracy_pct", "new_accuracy": "new_accuracy_pct", "h": "h_pct",
           "new_nll": "new_nll", **{f"new_ece_{n}": f"new_ece_{n}_pct" for n in (10, 15, 20)}}
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def indexed(frame, keys, n):
    assert len(frame) == n, (keys, len(frame), n)
    result = frame.set_index(keys).sort_index()
    assert result.index.is_unique, keys
    return result

def same(a, b):
    if isinstance(a, (pd.Series, pd.DataFrame)) and isinstance(b, (pd.Series, pd.DataFrame)):
        assert a.index.equals(b.index), "Different comparison keys"
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, equal_nan=True)

def check_seed_table(raw, summary, keys, cols):
    group = raw.groupby(keys)
    same(summary.effective_seed_count, group.size())
    for col in cols:
        same(summary[col + "_mean"], group[col].mean())
        same(summary[col + "_std"], group[col].std(ddof=1))

def load_verified():
    record = read(S4 / "RUN_RECORD.json")
    assert record["passed"] and record["commit"] == CODE and record["run_id"] == RUN
    assert read(S4 / "RESOURCE_USAGE.json")["runtime_commit"] == CODE
    assert digest(ENH / "formal_inputs_v1.json") == record["formal_inputs_sha256"]
    assert digest(ENH / "enhancement_protocol_v1.json") == record["protocol_sha256"]
    for path in [S4, ENH / "ENHANCEMENT_PROTOCOL_V1.md", ENH / "formal_inputs_v1.json",
                 ENH / "enhancement_protocol_v1.json", ENH / "FORMAL_RUNNING.md"]:
        subprocess.run(["git", "diff", "--quiet", RESULT, "--", path.relative_to(ROOT).as_posix()],
                       cwd=ROOT, check=True)
    assert read(AUDIT / "acceptance.json")["passed"] and read(OLD / "ANALYSIS_VALIDATION.json")["passed"]
    snap = read(OLD / "formal_source_hashes_after.json")
    for name in ["FORMAL_COMPLETION_REPORT.md", "INDEPENDENT_RECOMPUTATION_REPORT.md",
                 "verification_report.json", "resource_usage.json", "tables/base_new_h_metrics_per_seed.csv",
                 "tables/clean_corrupted_metrics_summary.csv"]:
        path = AUDIT / name
        assert digest(path) == snap[path.relative_to(ROOT).as_posix()]
    qm = read(QDIR / "quality_manifest.json")
    assert digest(QDIR / "quality_manifest.json") == record["quality_manifest_sha256"]
    assert digest(QDIR / "image_quality.csv") == qm["quality_sha256"]
    assert qm["commit"] == CODE and qm["n"] == record["quality_records"] == 24930
    v1 = pd.read_csv(AUDIT / "tables/base_new_h_metrics_per_seed.csv")
    indexed(v1, KEY + ["seed"], 312)
    v1sum = indexed(pd.read_csv(AUDIT / "tables/clean_corrupted_metrics_summary.csv"), KEY, 104)
    for col in METRICS:
        same(v1.groupby(KEY)[col].mean(), v1sum[col + "_mean"])
        same(v1.groupby(KEY)[col].std(), v1sum[col + "_std"])
    # A single deterministic prediction under the three historical aliases.
    clip = v1[v1.method.eq("clip")]
    assert clip.groupby(KEY)[list(METRICS)].nunique().eq(1).all().all()
    v1 = v1[v1.method.ne("clip") | v1.seed.eq(1)]
    same(v1.h, 2*v1.base_accuracy*v1.new_accuracy / (v1.base_accuracy + v1.new_accuracy))
    p = pd.read_csv(S4 / "paired_per_seed.csv")
    pidx = indexed(p, KEY + ["seed"], 120)
    shared = indexed(v1[v1.corruption.isin(TYPE) & v1.level.isin([2, 3])], KEY + ["seed"], 120)
    for old, new in METRICS.items():
        same(pidx["corrupted_" + new], shared[old])
        delta = old if old == "new_nll" else old + "_pp"
        same(pidx["delta_" + delta], pidx["enhanced_" + new] - pidx["corrupted_" + new])
    same(p.enhanced_h_pct, 2*p.enhanced_base_accuracy_pct*p.enhanced_new_accuracy_pct /
         (p.enhanced_base_accuracy_pct+p.enhanced_new_accuracy_pct))
    ps = indexed(pd.read_csv(S4 / "paired_summary.csv"), KEY, 48)
    check_seed_table(p, ps, KEY, p.columns.difference(KEY + ["seed"]))
    tr = pd.read_csv(S4 / "transitions_per_seed.csv")
    indexed(tr, KEY + ["seed", "group"], 240)
    ts = indexed(pd.read_csv(S4 / "transitions_summary.csv"), KEY + ["group"], 96)
    check_seed_table(tr, ts, KEY + ["group"], tr.columns.difference(KEY + ["seed", "group"]))
    oldtr = pd.read_csv(EXT / "error_transitions/transition_per_seed.csv")
    oldtr = oldtr[oldtr.used_in_summary & oldtr.corruption.isin(TYPE) & oldtr.level.isin([2, 3])]
    oldtr = indexed(oldtr, KEY + ["seed", "group"], 240)
    for step, frame in [("old", oldtr.reset_index()), ("new", tr)]:
        count = frame[["cc_count","cw_count","wc_count","ww_count"]].sum(axis=1)
        same(count, frame.n)
        same(frame.cw_pct, 100*frame.cw_count/frame.n)
        same(frame.wc_pct, 100*frame.wc_count/frame.n)
        same(frame.top1_changed_pct, frame.correctness_changed_pct + 100*frame.ww_top1_changed_count/frame.n)
        for group in ("base", "new"):
            f = frame[frame.group.eq(group)].set_index(KEY + ["seed"]).sort_index()
            after = 100*(f.cc_count+f.wc_count)/f.n
            before = 100*(f.cc_count+f.cw_count)/f.n
            if step == "old":
                same(after, shared[group + "_accuracy"])
                same(before-after, shared[group + "_accuracy_drop_pp"])
            else:
                same(after, pidx["enhanced_" + group + "_accuracy_pct"])
                same(after-before, pidx["delta_" + group + "_accuracy_pp"])
    assert tr.n.sum() == record["prediction_rows"] == 249300
    assert len(tr) == record["exports"] == 240
    q = pd.read_csv(QDIR / "image_quality.csv")
    indexed(q, SPLIT + ["image_id"], 24930)
    unique_images = q.groupby(["dataset","group","image_id"])
    assert len(unique_images) == 4155 and unique_images.size().eq(6).all()
    assert set(zip(q.corruption,q.level)) == {(k,l) for k in TYPE for l in (2,3)}
    qs = indexed(pd.read_csv(S4 / "image_quality_summary.csv"), SPLIT, 24)
    cs = indexed(pd.read_csv(S4 / "condition_summary.csv"), COND, 12)
    g = q.groupby(SPLIT)
    same(qs.n, g.size())
    same(cs.quality_n, q.groupby(COND).size())
    for metric in ("psnr_db", "ssim"):
        same(q["delta_"+metric], q["enhanced_"+metric]-q["corrupted_"+metric])
        for state in ("corrupted","enhanced","delta"):
            field = f"{state}_{metric}"
            same(qs[field+"_finite_n"], g[field].count())
            assert np.isfinite(q[field]).all()
            same(qs[field+"_mean"], g[field].mean())
            same(cs[field], q.groupby(COND)[field].mean())
    for metric in [c for c in p.columns if c.startswith("delta_")]:
        same(cs[metric], ps.groupby(COND)[metric+"_mean"].mean())
    same(cs.methods, ps.groupby(COND).size())
    for direction, predicate in [("positive", ps.delta_h_pp_mean > 1e-10),
                                 ("negative", ps.delta_h_pp_mean < -1e-10),
                                 ("zero", ps.delta_h_pp_mean.abs() <= 1e-10)]:
        same(cs["h_"+direction+"_methods"], predicate.groupby(COND).sum())
    return v1, p, ps, cs, q, tr, oldtr.reset_index()

def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [headers, ["---"] * len(headers), *rows]) + "\n"

def spread(values, digits=2, signed=False):
    if signed and 0 < abs(values.mean()) < 0.5*10**-digits:
        digits += 1
    form = ("+" if signed else "") + "." + str(digits) + "f"
    val = format(values.mean(), form)
    return val if len(values)==1 else val + " ± " + format(values.std(ddof=1), f".{digits}f")

def three_states(tr, oldtr):
    """Join all three Top-1 states on the same observations and check both pairwise margins."""
    historic = ROOT / "outputs/course_robustness_v1" / V1 / "predictions"
    enhanced = BACK / "course_enhancement_v1_formal" / RUN / "predictions"
    keys = KEY + ["seed", "group"]
    earlier = oldtr.set_index(keys)
    triples = []
    for r in tr.itertuples(index=False):
        rel = Path(r.dataset) / r.method / f"seed{r.seed}" / r.group
        condition = f"{r.corruption}_L{r.level}"
        paths = [historic/rel/"clean_L0", historic/rel/condition, enhanced/rel/condition/"enhanced"]
        states = []
        for path in paths:
            with np.load(path/"predictions.npz", allow_pickle=False) as archive:
                identity = [archive[k] for k in ("image_ids","labels","classnames")]
                if states:
                    for left, right in zip(identity, baseline):
                        np.testing.assert_array_equal(left, right)
                else:
                    baseline = identity
                    assert len(np.unique(identity[0])) == len(identity[0]) == r.n
                logits = archive["logits"]
                assert logits.shape == (r.n,len(identity[2])) and np.isfinite(logits).all()
                states.append(logits.argmax(axis=1) == identity[1])
        c, d, e = states
        old = earlier.loc[tuple(getattr(r,k) for k in keys)]
        for x, y, audit in [(c,d,old),(d,e,r)]:
            for mask, field in [(x&y,"cc_count"),(x&~y,"cw_count"),(~x&y,"wc_count"),(~x&~y,"ww_count")]:
                assert mask.sum() == getattr(audit,field)
        triples.append(dict(group=r.group, corruption=r.corruption, lost=int((c&~d).sum()),
                            restored=int((c&~d&e).sum()), new_correct=int((~c&~d&e).sum()),
                            stable_lost=int((c&d&~e).sum()), reversal=int((~c&d&~e).sum())))
    return pd.DataFrame(triples)

def build_tables(v1, p, ps, cs, q, tr, oldtr):
    text = ["# 核心统计表", "Accuracy、H、ECE 的绝对值用 %，差值用百分点（pp）。H 在各 seed 内计算。学习方法报告 seed 1/2/3 的均值 ± 样本标准差；Zero-shot CLIP 仅报告一份确定性结果。表中先用原精度计算，再舍入。", "## 1　Clean 泛化"]
    clean = v1[v1.corruption.eq("clean")]
    rows = []
    for d, ds in DATA.items():
        ref = clean[clean.dataset.eq(d) & clean.method.eq("clip")].iloc[0]
        for m, method in METHOD.items():
            f = clean[clean.dataset.eq(d) & clean.method.eq(m)]
            rows.append([ds,method,*[spread(f[k]) for k in ("base_accuracy","new_accuracy","h")],
                         f"{round(f.base_accuracy.mean()-ref.base_accuracy, 10):+.2f}", f"{round(f.new_accuracy.mean()-ref.new_accuracy, 10):+.2f}"])
    text += [table(["数据集","方法","Base (%)","New (%)","H (%)","ΔBase vs CLIP (pp)","ΔNew vs CLIP (pp)"],rows),
             "## 2　V1.0 退化鲁棒性", "各 seed 内先等权平均 L1/L2/L3。每格依次为退化 H（%，含训练 seed SD）、H 损失（Clean − Corrupted，pp，均值）。最后一列等权覆盖四类退化共 12 个条件。"]
    rows = []
    for d, ds in DATA.items():
        for m, method in METHOD.items():
            f = v1[v1.dataset.eq(d) & v1.method.eq(m) & v1.level.gt(0)]
            row = [ds,method]
            for k in [*TYPE,"jpeg_compression","all"]:
                by = (f if k=="all" else f[f.corruption.eq(k)]).groupby("seed")[["h","h_drop_pp"]].mean()
                row.append(f"{spread(by.h)} / {by.h_drop_pp.mean():.2f}")
            rows.append(row)
    text += [table(["数据集","方法","Noise","Blur","Gamma","JPEG","全部 12 条件"],rows),
             "## 3　增强干预的总体变化","识别项对 48 个数据集 × 方法 × 退化 × 等级单元等权。质量项对 24,930 个图像条件等权。"]
    rows = []
    for old, new in METRICS.items():
        delta = old if old=="new_nll" else old+"_pp"
        vals = [ps[k+"_mean"].mean() for k in ["corrupted_"+new,"enhanced_"+new,"delta_"+delta]]
        label = {"base_accuracy":"Base Accuracy (%)","new_accuracy":"New Accuracy (%)","h":"H (%)",
                 "new_nll":"New NLL (nats/图)"}.get(old,old.replace("new_ece_","New ECE")+" (%)")
        rows.append([label,f"{vals[0]:.4f}",f"{vals[1]:.4f}",f"{vals[2]:+.4f}"])
    for k, unit in [("psnr_db","PSNR (dB)"),("ssim","SSIM")]:
        rows.append([unit, *[f"{q[s+'_'+k].mean():.4f}" for s in ("corrupted","enhanced")],f"{q['delta_'+k].mean():+.4f}"])
    text += [table(["指标","Corrupted","Enhanced","Enhanced − Corrupted"],rows),"## 4　每个增强条件的识别、校准与质量","识别和校准为四方法等权均值。PSNR/SSIM 先逐图配对，再按各条件的实际图像数平均。H↑ 统计四种方法中 ΔH 为正的数量。"]
    rows=[]
    for d,ds in DATA.items():
        for k,label in TYPE.items():
            for l in (2,3):
                z=cs.loc[d,k,l]
                rows.append([ds,label,f"L{l}",*[f"{z[c]:+.2f}" for c in ("delta_base_accuracy_pp","delta_new_accuracy_pp","delta_h_pp")],
                             f"{int(z.h_positive_methods)}/4",f"{z.delta_new_ece_15_pp:+.2f}",f"{z.delta_new_nll:+.4f}",
                             f"{int(z.quality_n):,}",f"{z.delta_psnr_db:+.2f}",f"{z.delta_ssim:+.4f}"])
    text += [table(["数据集","退化","等级","ΔBase (pp)","ΔNew (pp)","ΔH (pp)","H↑","ΔNew ECE15 (pp)","ΔNew NLL (nats/图)","图像条件数","ΔPSNR (dB)","ΔSSIM"],rows),
             "## 5　同一批六个条件的错误转移","两段使用相同的模型、有效 seed、图像与条件。计数单位为一次配对预测，同一图像会因模型、seed 和退化条件重复出现。CW 为前一状态正确、后一状态错误；WC 为反向纠正。最后两列分别为正确性改变比例和 Top-1 类别改变比例。各行以该行的 N 为分母，和表 3 的等权方法宏平均采用不同权重。"]
    rows=[]
    for step, source in [("Clean → Corrupted",oldtr),("Corrupted → Enhanced",tr)]:
        for split in ("base","new"):
            g=source[source.group.eq(split)].sum(numeric_only=True)
            change=g.cw_count+g.wc_count
            rows.append([step,split.title(),*[f"{int(g[c]):,}" for c in ("n","cc_count","cw_count","wc_count","ww_count","ww_top1_changed_count")],
                         f"{100*change/g.n:.2f}",f"{100*(change+g.ww_top1_changed_count)/g.n:.2f}"])
    text += [table(["比较","候选集","N","CC","CW","WC","WW","WW 中换错类","状态改变 (%)","Top-1 改变 (%)"],rows),
             "## 6　逐方法增强效果", "每项由同 seed 的 Enhanced − Corrupted 差值计算；ΔH 与 ΔECE15 用 pp，ΔNLL 用 nats/图。绝对 H 为 %。"]
    rows=[]
    for d,ds in DATA.items():
        for k,lab in TYPE.items():
            for l in (2,3):
                for m,method in METHOD.items():
                    f=p[p.dataset.eq(d)&p.method.eq(m)&p.corruption.eq(k)&p.level.eq(l)]
                    rows.append([ds,lab,f"L{l}",method,spread(f.corrupted_h_pct),spread(f.enhanced_h_pct),
                                 spread(f.delta_h_pp,signed=True),spread(f.delta_new_ece_15_pp,signed=True),spread(f.delta_new_nll,4,True)])
    text += [table(["数据集","退化","等级","方法","Corrupted H","Enhanced H","ΔH","ΔECE15","ΔNLL"],rows)]
    triple = three_states(tr,oldtr)
    rows=[]
    for grp in ("base","new"):
        for k in [*TYPE,"all"]:
            f=triple[triple.group.eq(grp)]
            totals=(f if k=="all" else f[f.corruption.eq(k)]).sum(numeric_only=True)
            rows.append([grp.title(),TYPE.get(k,"六条件合计"),*[f"{int(totals[field]):,}" for field in ("lost","restored")],
                         f"{100*totals.restored/totals.lost:.2f}",*[f"{int(totals[field]):,}" for field in ("new_correct","stable_lost","reversal")]])
    text += ["## 7　三阶段逐样本追踪", "状态顺序为 Clean、Corrupted、Enhanced。先从三个已保存的 NPZ 核验 image_id、标签与类序，再逐行取 Top-1。各行合并两个数据集、有效模型 seed 和该退化的 L2/L3。CWC 是退化导致错误后由增强恢复；WWC 是原来就错而最终答对。CWC + WWC 对应表 5 的第二段 WC。列分母“初次失误”是 Clean 正确且 Corrupted 错误的预测记录数。",
             table(["候选集","退化","初次失误 CW","恢复 CWC","恢复 / 初次失误 (%)","新纠正 WWC","引入错误 CCW","再失误 WCW"],rows),
             "## 8　退化损失与增强恢复的幅度", "两个数据集、四方法和每种退化的两级等权。恢复比例以宏平均的增强增量除以同范围 Clean − Corrupted 的宏平均损失，用于描述原 H 差距缩小多少。"]
    clean_h = clean.groupby(["dataset","method"]).h.mean().mean()
    rows = []
    for k in [*TYPE,"all"]:
        f = ps if k=="all" else ps.xs(k,level="corruption")
        loss = clean_h - f.corrupted_h_pct_mean.mean()
        gain = f.delta_h_pp_mean.mean()
        rows.append([TYPE.get(k,"六条件合计"),f"{clean_h:.2f}",f"{f.corrupted_h_pct_mean.mean():.2f}",
                     f"{f.enhanced_h_pct_mean.mean():.2f}",f"{loss:.2f}",f"{gain:+.2f}",f"{100*gain/loss:+.2f}"])
    corr = cs[["delta_psnr_db","delta_ssim","delta_h_pp"]].rank().corr().delta_h_pp
    text += [table(["退化","Clean H (%)","Corrupted H (%)","Enhanced H (%)","原损失 (pp)","增强增量 (pp)","增量 / 原损失 (%)"],rows),
             f"12 个数据集 × 退化 × 等级条件的描述性 Spearman 秩相关：ΔPSNR 与 ΔH 的 ρ = {corr.delta_psnr_db:.3f}，ΔSSIM 与 ΔH 的 ρ = {corr.delta_ssim:.3f}。同一数据集复用了图像，三种算子各绑定一种退化；此处只比较条件排序。",
             "精确值、逐 seed 记录及验收来源见[分析核查记录](ANALYSIS_NOTES.md)。"]
    (OUT/"SUMMARY_TABLES.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")

if __name__ == "__main__":
    build_tables(*load_verified())
    print("Verified historical joins, seed summaries, transition identities and image-level quality. Wrote SUMMARY_TABLES.md.")

