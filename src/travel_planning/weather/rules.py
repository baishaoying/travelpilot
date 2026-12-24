"""Deterministic clothing, umbrella and weather-safety rules (pure functions)."""

from __future__ import annotations

WMO_LABELS = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾凇/雾",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "较强毛毛雨",
    56: "冻毛毛雨",
    57: "较强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "小阵雨",
    81: "阵雨",
    82: "强阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷暴",
    96: "雷暴伴冰雹",
    99: "强雷暴伴冰雹",
}

SNOW_CODES = {71, 73, 75, 77, 85, 86}
THUNDER_CODES = {95, 96, 99}
WET_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82} | SNOW_CODES | THUNDER_CODES


def wmo_label(code: int | float | None) -> str:
    if code is None:
        return "天气待定"
    try:
        return WMO_LABELS.get(int(code), f"天气代码 {int(code)}")
    except (TypeError, ValueError):
        return "天气待定"


def umbrella_advice(
    pop_max: float | None,
    precip_sum_mm: float | None,
    weather_code: int | None,
) -> dict:
    """Return umbrella guidance for forecast days using real probability & amount."""
    pop = pop_max if pop_max is not None else 0.0
    precip = precip_sum_mm if precip_sum_mm is not None else 0.0
    code = int(weather_code) if weather_code is not None else -1
    if code in SNOW_CODES or (isinstance(code, int) and code in {71, 73, 75, 77, 85, 86}):
        return {
            "should_bring_umbrella": False,
            "umbrella_level": "防雪防滑",
            "text": f"预报有{wmo_label(code)}，普通雨伞防风性有限，建议带防水外套与防滑雪地靴",
        }
    if code in THUNDER_CODES or precip >= 15 or (code == 82):
        return {
            "should_bring_umbrella": True,
            "umbrella_level": "强烈建议带雨具",
            "text": f"预报有{wmo_label(code)}（预计降水约 {precip:.1f}mm），建议带伞，风雨大时雨衣更实用，远离空旷高处",
        }
    if pop >= 60 or precip >= 3 or code in {61, 63, 65, 81}:
        return {
            "should_bring_umbrella": True,
            "umbrella_level": "建议带伞",
            "text": f"最高降水概率 {pop:.0f}%，建议随身携带折叠伞",
        }
    if pop >= 40 or code in WET_CODES:
        return {
            "should_bring_umbrella": True,
            "umbrella_level": "建议备伞",
            "text": f"有阵雨/降水可能（最高概率 {pop:.0f}%），建议带一把轻便晴雨伞",
        }
    if pop >= 20:
        return {
            "should_bring_umbrella": False,
            "umbrella_level": "可带晴雨伞备用",
            "text": f"降水概率约 {pop:.0f}%，大部分时间可不撑伞，对紫外线敏感可带晴雨伞",
        }
    return {
        "should_bring_umbrella": False,
        "umbrella_level": "一般不需要带伞",
        "text": f"降水概率较低（约 {pop:.0f}%），一般无需专门带雨伞",
    }


def clothing_advice(
    temp_min: float,
    temp_max: float,
    feels_min: float | None = None,
    feels_max: float | None = None,
    wind_max: float | None = None,
    precip_sum: float | None = None,
    uv_max: float | None = None,
    snow: bool = False,
) -> dict:
    """Clothing layers from temperature, apparent temperature, wind, UV and rain."""
    t_low = temp_min if feels_min is None else min(temp_min, feels_min)
    t_high = temp_max if feels_max is None else feels_max
    items: list[str] = []
    if t_low < -10:
        label = "严寒保暖"
        text = "厚羽绒服或长款棉服 + 抓绒/羊毛衫 + 保暖内衣 + 加绒裤，配帽子、围巾和手套"
        items += ["厚羽绒服", "保暖内衣套装", "帽子手套围巾", "加绒保暖裤"]
    elif t_low < 0:
        label = "寒冷叠穿"
        text = "羽绒服/厚棉衣 + 毛衣 + 秋衣秋裤（体感更低时加绒裤），早晚注意防风"
        items += ["羽绒服/厚棉衣", "毛衣", "秋衣秋裤"]
    elif t_low < 8:
        label = "偏凉保暖"
        text = "大衣、夹棉外套或薄羽绒服 + 毛衣/针织衫，长裤为主"
        items += ["厚外套/薄羽绒服", "针织衫"]
    elif t_low < 15:
        label = "微凉外套"
        text = "风衣/夹克/针织开衫 + 长袖内搭，早晚微凉可叠穿马甲"
        items += ["薄外套/风衣", "长袖上衣"]
    elif t_low < 22:
        label = "舒适薄装"
        text = "长袖T恤/衬衫即可，早晚可加一件薄开衫或薄外套"
        items += ["长袖上衣", "薄开衫"]
    elif t_high < 29:
        label = "清爽夏装"
        text = "短袖/薄衬衫 + 透气长裤或裙装；空调房或早晚偏凉可备薄外套"
        items += ["透气夏装", "薄空调衫"]
    else:
        label = "炎热清凉"
        text = "速干透气短袖短裤/裙装，尽量选浅色防晒面料，减少正午暴晒"
        items += ["速干夏装"]

    if temp_max - temp_min >= 10:
        text += f"；昼夜温差约 {temp_max - temp_min:.0f}°C，建议洋葱式叠穿方便增减"
        items.append("便于穿脱的薄中层")
    if snow:
        items.append("防滑鞋/雪地靴")
        text += "；降雪天气注意脚下防滑"
    elif (precip_sum or 0) >= 2:
        items.append("防泼水鞋/备用鞋袜")
        text += "；有雨路面湿滑，鞋子优先选防滑防泼水款"

    uv = uv_max if uv_max is not None else 0
    if uv >= 5:
        items += ["防晒霜(SPF30+)", "遮阳帽/墨镜"]
        text += f"；紫外线指数约 {uv:.0f}，注意防晒"
    if (wind_max or 0) >= 30:
        items.append("防风外套")
        text += "；风力偏大，建议穿防风外套并固定帽子"
    # Deduplicate items while preserving order.
    uniq = list(dict.fromkeys(items))[:7]
    return {"level_label": label, "text": text, "items": uniq}


def safety_notes_for_day(
    weather_code: int | None,
    temp_max: float | None,
    temp_min: float | None,
    wind_max: float | None,
    uv_max: float | None,
    pop_max: float | None,
) -> list[str]:
    notes: list[str] = []
    code = int(weather_code) if weather_code is not None else -1
    if code in THUNDER_CODES:
        notes.append("有雷暴可能，避免空旷高地、水边与山顶停留，雷雨时优先进入室内场馆")
    elif (pop_max or 0) >= 70:
        notes.append("强降水概率偏高，留意低洼积水与城市内涝提示，合理安排返程时间")
    if (temp_max or 0) >= 35:
        notes.append("最高气温 ≥35°C，注意防暑补水，尽量把长时间户外活动放在上午或傍晚")
    if (temp_min if temp_min is not None else 0) <= -10:
        notes.append("最低气温 ≤-10°C，注意脸部/手部防冻，缩短连续户外暴露时间")
    if (wind_max or 0) >= 40:
        notes.append("阵风较强，登高观景、索道和海岛船类项目建议先确认是否停运")
    if (uv_max or 0) >= 7:
        notes.append("紫外线很强，高原或海边需加强补涂防晒并佩戴墨镜")
    return notes[:3]


def climate_normal_day(month_info: dict | None, month: int, target_iso: str | None) -> dict:
    """Fallback when outside the forecast horizon: use monthly climate normals honestly.

    Daily min/max ranges are explicitly marked as approximations derived from the
    monthly mean (± offset), never presented as observed daily extremes or forecast.
    """
    mean_temp = float(month_info.get("temp_c", 15.0)) if month_info else 15.0
    precip_mm = float(month_info.get("precip_mm", 30.0)) if month_info else 30.0
    t_min = round(mean_temp - 3.5, 1)
    t_max = round(mean_temp + 4.0, 1)
    if precip_mm >= 150:
        umbrella = {
            "should_bring_umbrella": True,
            "umbrella_level": "常年雨季备伞",
            "text": f"{month}月常年平均月降水约 {precip_mm:.0f}mm，属多雨月份，建议行李常备雨具",
        }
    elif precip_mm >= 60:
        umbrella = {
            "should_bring_umbrella": True,
            "umbrella_level": "建议备折叠伞",
            "text": f"{month}月常年平均月降水约 {precip_mm:.0f}mm，可能有阵雨，建议备一把折叠伞",
        }
    else:
        umbrella = {
            "should_bring_umbrella": False,
            "umbrella_level": "常年偏干少雨",
            "text": f"{month}月常年平均月降水约 {precip_mm:.0f}mm，常年偏干，但仍需留意临近天气预报",
        }
    clothing = clothing_advice(t_min, t_max)
    return {
        "date": target_iso,
        "basis": "climate_normal",
        "is_forecast": False,
        "is_stale": False,
        "weather_text": f"{month}月历史均温约 {mean_temp:.1f}°C",
        "temp_mean_c": round(mean_temp, 1),
        "temp_min": t_min,
        "temp_max": t_max,
        "range_is_approx": True,
        "precip_month_mm": round(precip_mm, 1),
        "pop_max": None,
        "umbrella": umbrella,
        "clothing": clothing,
        "safety_notes": [],
        "advice_summary": f"按历史同期气候参考：均温约 {mean_temp:.1f}°C，{umbrella['umbrella_level']}；非天气预报，请临行前复核。",
        "source_provider": "meteostat",
        "attribution_text": "气候均值来源：Meteostat（2010–2024 气象站历史均值插值，CC BY 4.0）",
        "attribution_url": "https://meteostat.net/",
        "license": "CC BY 4.0",
        "basis_label": "历史同期气候参考（非天气预报）",
    }
