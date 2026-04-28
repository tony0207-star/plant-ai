from typing import Dict, List


def _disease_category(disease_label: str) -> str:
    label = disease_label.lower()
    if "healthy" in label:
        return "healthy"
    fungal_keywords = ["blight", "mildew", "mold", "rust", "spot", "scab"]
    bacterial_keywords = ["bacterial", "canker"]
    viral_keywords = ["virus", "viral", "mosaic", "yellow leaf curl"]

    if any(k in label for k in fungal_keywords):
        return "fungal"
    if any(k in label for k in bacterial_keywords):
        return "bacterial"
    if any(k in label for k in viral_keywords):
        return "viral"
    return "unknown"


def generate_recommendation(
    species_result: Dict,
    disease_result: Dict,
    weather: Dict,
) -> Dict:
    diagnosis: List[str] = []
    actions: List[str] = []

    species_label = species_result.get("label", "unknown")
    disease_label = disease_result.get("label", "unknown")
    disease_conf = float(disease_result.get("confidence", 0.0))

    temp = weather.get("temperature_c")
    humidity = weather.get("humidity")
    precipitation = weather.get("precipitation_mm", 0.0)
    sunlight = weather.get("sunlight_level", "medium")

    category = _disease_category(disease_label)

    if category == "healthy":
        diagnosis.append("현재 모델 기준으로 건강 상태로 보입니다.")
    else:
        diagnosis.append(f"질병 의심: {disease_label} (신뢰도 {disease_conf * 100:.1f}%)")

    if humidity is not None and humidity >= 80:
        diagnosis.append("습도가 높아 곰팡이성 질환 확산 위험이 증가할 수 있습니다.")
        actions.append("물 주기 빈도를 줄이고 토양 과습을 피하세요.")
        actions.append("통풍이 잘 되는 위치로 이동하세요.")

    if category == "fungal" and humidity is not None and humidity >= 70:
        actions.append("잎 표면에 물이 오래 남지 않도록 아침 시간대에 관수하세요.")

    if temp is not None and temp <= 10:
        diagnosis.append("기온이 낮아 생장 속도가 둔화될 수 있습니다.")
        actions.append("실내 또는 바람이 덜한 곳으로 이동을 고려하세요.")

    if temp is not None and temp >= 33:
        diagnosis.append("고온 스트레스 가능성이 있습니다.")
        actions.append("직사광선을 완화하고 한낮에는 반그늘에서 관리하세요.")

    if sunlight == "low":
        diagnosis.append("일조량이 부족한 환경일 수 있습니다.")
        actions.append("하루 3-6시간 이상 밝은 간접광이 드는 위치를 확보하세요.")

    if precipitation is not None and precipitation >= 3:
        actions.append("강수량이 높은 날은 추가 관수를 지연하세요.")

    if category in {"bacterial", "viral"}:
        actions.append("감염 의심 잎은 소독한 도구로 분리/제거를 검토하세요.")

    if category != "healthy":
        actions.append("증상이 빠르게 확산되면 지역 농업기술센터 또는 전문가 상담을 권장합니다.")

    if not actions:
        actions.append("현재 환경을 유지하며 2-3일 간격으로 상태를 재확인하세요.")

    return {
        "plant": species_label,
        "disease_category": category,
        "diagnosis": diagnosis,
        "actions": actions,
    }
