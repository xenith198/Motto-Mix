"""Explain the actual source-side search. Never re-score a rendered clip."""
from decision import TEMPO_LIMIT
from planner import ChangeTrack

REASONS = {
    "opening": "鼓点先入后，未能确认换气空隙和新唱句的起点",
    "instrumental": "两段器乐在旋律交接的小节缺少共同音高或存在和声冲突",
    "pickup": "后曲切入点附近可能截断唱句",
    "voices": "两段人声可能抢拍、交错或重叠",
    "held": "切点会截断持续长音",
    "short": "保留尾句后，重叠长度不足 16 拍",
    "release": "尾句下方缺少足够清晰、无人声的后曲伴奏",
    "quiet": "重叠处的音量太低",
    "pitch": "两段伴奏的音高分布差异过大",
    "key": "局部调性距离较远，也未找到安全的节奏混音方式",
    "clash": "检测到和弦或突出单音冲突",
    "uncertain": "和声匹配证据不足，节奏混音也不适用",
    "weak": "乐句边界、音高和人声留白的综合匹配度不足",
    "abrupt": "短段内的鼓点和高频变化过于突然",
    "groove": "接管后的节奏强度与前曲差异过大",
    "outro": "尾奏的低频、人声或声像不适合让出重拍",
}
MODES = {"quiet_intro": "轻前奏混音", "percussion_intro": "鼓点先入",
         "drum_carry": "鼓点延续", "vocal": "人声保护", "vocal_sweep": "人声扫频", "balanced": "均衡混音",
         "sweep": "分频扫频", "rhythm_bridge": "节奏混音", "outro_bridge": "尾奏混音",
         "resonance": "器乐余音"}


def clock(seconds):
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes}:{tenths/10:04.1f}"


def tempo_percent(ratio):
    gap = (ratio - 1) * 100
    if ratio > TEMPO_LIMIT and round(gap, 2) <= 12:
        return f"{gap:.4f}%"
    return f"{gap:.2f}%"


def style_limits(d):
    issues = []
    if d["ratio"] > TEMPO_LIMIT:
        issues.append(f"速度差 {tempo_percent(d['ratio'])} 超过 12%（以较慢的一首为基准）")
    if d["gap"] > 7:
        issues.append(f"平均频段差 {d['gap']:.2f} dB 超过 7 dB")
    if d["rhythm"] < .72:
        issues.append(f"节奏重音相似度 {d['rhythm']:.3f} 低于 0.72")
    if d["texture"]:
        issues.append(f"持续低频相差 {abs(d['low']):.1f} dB，高频亮度相差 {abs(d['high']):.1f} dB。"
                      "低频与高频在同一侧都更强，分别达到 5 dB 和 4 dB 的拦截标准")
    return issues


def pickup_evidence(d, breeze):
    starts = d.get("starts", {})
    if not starts or starts.get("clear", 0) == sum(starts.values()):
        return []
    lines = ["", "后曲起唱检查",
             f"按切入时间去重后检查了 {sum(starts.values())} 处，"
             f"其中 {starts.get('pickup', 0)} 处有截断唱句的风险。"]
    for key, why in (("finished", "切入前已留出一拍空隙"),
                     ("residual", "弱信号与伴奏相关，可能是伴奏残留"),
                     ("faint", "前景微弱，未检出连续音高")):
        if starts.get(key):
            lines.append(f"{starts[key]} 处{why}，继续检查人声重叠和和声等条件。")
    if "pickup_example" in d:
        t, before, after = d["pickup_example"]
        lines.append(f"例如后曲 {clock(t)} 被排除。以同拍原曲为基准，估计人声在前一拍为 "
                     f"{before:+.1f} dB，切入这拍为 {after:+.1f} dB。")
    lines.append("Breeze 分离的人声中可能混有伴奏。模型会结合伴奏相关性、相对音量和音高连续性判断。"
                 if breeze else "立体声分析可能把居中的乐器算入人声。模型会结合相对音量和音高连续性判断。")
    return lines


def explain(d, outcome, seconds_a, seconds_b, *, breeze=False):
    """Return a short reason and a separate, exportable report."""
    failed = isinstance(outcome, ChangeTrack)
    reason = outcome.reason if failed else ""
    bpm = d.get("bpm", [None, None])
    grid = ["未稳定识别" if speed is None else f"{speed:.2f} BPM" for speed in bpm]
    if d.get("half_time"):
        side = d["half_time_side"] - 2
        grid[side] = f"{bpm[side]:.3f} BPM"
    evidence = ["分析范围",
                f"前曲  {clock(seconds_a/2)} 至 {clock(seconds_a)}    {grid[0]}",
                f"后曲  0:00.0 至 {clock(seconds_b/2)}    {grid[1]}"]
    if d.get("local_window") is not None:
        start, stop = d["local_window"]
        evidence[-1] = f"后曲  0:00.0 至 {clock(seconds_b/2)}    整段拍点不稳定"
        evidence.append(f"后曲局部复核  {clock(start)} 至 {clock(stop)}    {grid[1]}")
        evidence.append("只在这段连续稳定的节拍内寻找后曲入口。以下拍速和编曲比较也使用这一段。")
    elif d.get("checked_local"):
        evidence.append("后曲分段复核后，仍未找到至少 48 秒且拍速与拍点位置一致的连续片段。")
    if "initial_bpm" in d:
        a, b = d["initial_bpm"]
        evidence.append(f"初测为 {a:.2f} 和 {b:.2f} BPM。拍速差接近 12%，"
                        "已按 0.01 BPM 的间隔分别复核原曲拍点，以上为复核结果。")
    if "original_bpm" in d:
        index = d["half_time_side"] - 2
        name = ("前曲", "后曲")[index]
        speed = d["original_bpm"][index]
        if d["half_time"]:
            evidence.append(f"{name}初测为 {speed:.2f} BPM。原曲重音也支持按 {speed/2:.3f} BPM 计拍，"
                            "已重新定位拍点和小节。计拍方式改变不会把播放速度减半。")
        else:
            evidence.append(f"{name}按 {speed/2:.3f} BPM 计拍时缺少稳定的节拍依据，保留原测速度。")
    if "ratio" in d:
        evidence.extend([f"拍速差  {tempo_percent(d['ratio'])}    重音相似度  {d['rhythm']:.3f}",
                         f"平均频段差  {d['gap']:.2f} dB"])
    if "entries" in d:
        evidence.extend(["", "候选筛选", f"后曲可用入口  {d['entries']} 处"])
        if d["entries"]:
            evidence.append(f"前曲初选出口  {d['exits']} 处")
            if d.get("releases"):
                evidence.append(f"另检查了 {d['releases']} 处保留前曲尾句的出口。")
            if "alignment" in d:
                pairs = d["entries"] * (d["exits"] + d["releases"])
                evidence.append(f"共配对 {pairs} 次，每对可尝试不同重叠长度。")
                if d["alignment"]:
                    evidence.append(f"{d['alignment']} 对在重拍对齐后不满足收句或节奏停顿条件。")
            if d["intense"]:
                evidence.append(f"有 {d['intense']} 对出入口因强度和编曲落差过大被提前排除。")
            if d.get("no_length"):
                evidence.append(f"{d['no_length']} 对没有符合乐句边界和可用拍数的重叠长度。")
            if d.get("instrumental"):
                evidence.append(f"另在前曲器乐段检查了 {d['instrumental']} 个鼓点延续方案，已计入下方总数。")
            if d.get("quiet_intro"):
                evidence.append(f"另有 {d['quiet_intro']} 个轻前奏混音方案通过，已计入下方总数。"
                                "常规方案按旋律同时播放检查，轻前奏混音单独比较鼓点交接前后的乐句。")
            if d.get("percussion"):
                evidence.append(f"另检查了 {d['percussion']} 个鼓点先入方案，已计入下方总数。"
                                "下方起唱检查统计的是常规方案，鼓点先入会单独检查人声恢复的位置。")
            evidence.append(f"实际检查  {d['tested']} 个片段方案，{d['eligible']} 个通过")
            if d["rejected"]:
                evidence.append("每个方案只统计首先触发的原因，重叠长度不同会分别计数。")
                evidence.extend(f"{n} 个    {REASONS[k]}" for k, n in d["rejected"].most_common())
    evidence.extend(pickup_evidence(d, breeze))
    if not failed:
        c = outcome
        summary = "已找到合适的混音位置"
        detail = [f"混音方式  {MODES.get(c.strategy, c.strategy)}",
                  f"前曲从 {clock(c.a_start)} 开始混入后曲的 {clock(c.b_start)}",
                  f"播放时间到 {clock(c.switch)} 时由后曲接管"]
        if c.beats:
            detail.append(f"计划重叠 {c.beats} 拍")
        if c.strategy == "quiet_intro":
            pickup = c.b_start + (c.beats - 1) * 60 / c.bpm_b
            detail.append(f"最后 8 拍用前曲鼓点衬托后曲前奏，在后曲 {clock(pickup)} 前恢复原声，"
                          "保留提前一拍的起唱。下方调性比较取自交接前后的两个乐句。")
        if c.strategy == "percussion_intro":
            downbeat = c.b_start + c.beats * 60 / c.bpm_b
            detail.append(f"先从后曲伴奏中提取打击声，保留前曲尾句。"
                          f"后曲在 {clock(downbeat)} 前的半拍内人声较弱，"
                          "在这段空隙恢复原声，接入下一句。")
        if c.strategy == "drum_carry":
            detail.append("前 4 拍交接旋律，后 4 拍提取前曲的打击声。前 4 拍的原曲和伴奏中都检测到共同的突出音高。")
        if c.tonality:
            t = c.tonality
            detail.extend([f"局部调性  {t.key_a or '未确定'} → {t.key_b or '未确定'}",
                           f"可辨和弦覆盖 {t.compared_beats} 拍，其中冲突 {t.conflicting_beats} 拍。"
                           "未确定的和弦不计作匹配。"])
        tip = "如果分析完成时已经播放过切入点，可以使用跳转试听。"
    elif reason == "unreliable_beats":
        missing = "和".join(label for label, value in zip(("前曲", "后曲"), bpm) if value is None)
        summary = (missing + "未找到稳定拍点") if missing else "前曲尾段无法确认稳定的节拍"
        detail = ["模型无法可靠对齐小节。自由速度、长停顿或较弱的鼓点都可能影响识别。"]
        if missing == "前曲和后曲":
            detail.append("原速器乐混音也未找到合适的余音和起音组合。")
        tip = "优先更换拍点不稳定的一首，选择有清晰节奏的录音。"
    elif reason == "style_mismatch" and "ratio" in d:
        summary = "风格或节奏差距过大"
        detail = style_limits(d) + ["筛选在节奏和编曲比较时结束，尚未检查重叠段的和声或人声。"]
        tip = "选择拍速接近、鼓点和编曲厚度相近的歌曲。只看 BPM 无法保证适配。"
    elif reason == "no_candidate" and "entries" in d:
        if not d["entries"]:
            summary = "后曲前半段没有合适的入口"
            tip = "可换一首有清晰前奏、重拍或主唱起句的后曲。"
        elif not d["exits"] and not d.get("releases") and not d.get("instrumental"):
            summary = "前曲后半段没有清晰的收句或节奏停顿"
            tip = "可换一首有完整尾句或器乐间奏的前曲。"
        elif not d["tested"]:
            if d["intense"] and not d.get("no_length"):
                summary = "重拍对齐后，剩余出入口的强度和编曲落差都过大"
            elif d.get("alignment") and not d.get("no_length"):
                summary = "重拍对齐后，前曲没有合适的收句或节奏停顿"
            else:
                summary = "出入口无法组成合适的重叠段"
            tip = "尝试交换两首歌的顺序，或换一首有更长前奏、节奏强度相近的后曲。"
        else:
            key = d["rejected"].most_common(1)[0][0]
            summary = REASONS[key]
            if key in ("voices", "held", "pickup", "opening", "release", "short"):
                tip = "可选起唱前有器乐留白的后曲。若怀疑伴奏被计入人声，" + (
                    "可关闭 Breeze，用立体声分析对照。" if breeze else "可开启 Breeze 对照。"
                )
            elif key in ("pitch", "key", "clash", "uncertain", "instrumental"):
                tip = "换一首和声接近或旋律较少的后曲。局部调性可能与整首歌的标注不同。"
            else:
                tip = "尝试交换顺序，或选择节奏强度接近、乐句更完整的歌曲。"
        detail = ["没有候选方案通过全部检查。下方列出各阶段的实际筛选结果。"]
        if not d["tested"]:
            detail[0] = "筛选在组合重叠段前结束，尚未检查片段内的人声重叠和局部和声。"
        else:
            first_count = max(d["rejected"].values())
            tied = [k for k, count in d["rejected"].items() if count == first_count]
            if len(tied) > 1:
                detail = [f"另有同样多的方案因以下原因被排除（各 {first_count} 个）。",
                          *(REASONS[k] for k in tied[1:])]
            else:
                detail[0] = "以上是出现次数最多的排除原因。不同位置可能遇到不同问题。"
    else:
        summary = outcome.message
        detail = []
        tip = "请检查文件是否完整可播放，或重新选择歌曲。"
    if failed:
        tip += "两种切点偏好只影响排序，不能绕过适配要求。"
    body = [summary, *detail, "", *evidence, "", "建议", tip]
    return summary, "\n".join(body)
