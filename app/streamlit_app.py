from pathlib import Path
from typing import Dict, Optional

import streamlit as st
from PIL import Image

from src.inference.pipeline import PlantDiagnosisPipeline
from src.services.recommendation import generate_recommendation
from src.services.weather import WeatherServiceError, fetch_openweather_by_city
from src.utils.config import load_config


st.set_page_config(page_title="Plant Diagnosis MVP", layout="wide")


@st.cache_resource
def load_pipeline(config_path: str) -> PlantDiagnosisPipeline:
    return PlantDiagnosisPipeline(config_path=config_path)


def _check_model_files(config_path: str) -> Optional[str]:
    try:
        cfg = load_config(config_path)
    except Exception as e:
        return f"Failed to read config: {e}"

    missing = []
    for key in ["species", "disease"]:
        ckpt = cfg.get(key, {}).get("checkpoint_path")
        cmap = cfg.get(key, {}).get("class_map_path")
        if not ckpt or not Path(ckpt).exists():
            missing.append(f"{key}.checkpoint_path -> {ckpt}")
        if not cmap or not Path(cmap).exists():
            missing.append(f"{key}.class_map_path -> {cmap}")

    if missing:
        return "Missing model files:\n- " + "\n- ".join(missing)
    return None


def _manual_weather_input() -> Dict:
    c1, c2, c3 = st.columns(3)
    with c1:
        temperature_c = st.number_input("Temperature (°C)", value=20.0)
    with c2:
        humidity = st.slider("Humidity (%)", min_value=0, max_value=100, value=55)
    with c3:
        precipitation_mm = st.number_input("Precipitation (mm/h)", value=0.0)

    sunlight_level = st.selectbox("Sunlight level", options=["low", "medium", "high"], index=1)
    weather_description = st.text_input("Weather description", value="N/A")

    return {
        "location": "manual",
        "temperature_c": float(temperature_c),
        "humidity": int(humidity),
        "precipitation_mm": float(precipitation_mm),
        "weather_main": weather_description,
        "weather_description": weather_description,
        "cloudiness": None,
        "sunlight_level": sunlight_level,
    }


def main() -> None:
    st.title("Plant Status Analysis and Recommendation MVP")
    st.caption("Species classifier + Disease classifier + Weather-aware recommendation")

    with st.sidebar:
        st.subheader("Settings")
        config_path = st.text_input("Inference config file", value="configs/inference.yaml")
        weather_mode = st.radio("Weather input mode", ["API", "Manual"], horizontal=True)
        city_name = st.text_input("City", value="Seoul")

    pipeline_error = _check_model_files(config_path)
    pipeline = None
    if pipeline_error:
        st.warning(pipeline_error)
        st.info("Train species/disease models first, then rerun the app.")
    else:
        try:
            pipeline = load_pipeline(config_path)
        except Exception as e:
            st.error(f"Pipeline load failed: {e}")
            return

    uploaded_file = st.file_uploader("Upload plant image", type=["jpg", "jpeg", "png"])

    if not uploaded_file:
        st.info("Upload an image to start analysis.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    run = st.button("Run analysis", type="primary")
    if not run:
        return

    if pipeline is None:
        st.error("Model files are missing. Please train models first.")
        return

    with st.spinner("Running model inference..."):
        result = pipeline.analyze(image)

    if weather_mode == "API":
        try:
            weather = fetch_openweather_by_city(city_name)
        except WeatherServiceError as e:
            st.warning(f"Weather API failed: {e} -> fallback to manual input.")
            weather = _manual_weather_input()
    else:
        weather = _manual_weather_input()

    rec = generate_recommendation(
        species_result=result["species"],
        disease_result=result["disease"],
        weather=weather,
    )

    st.subheader("Model Output")
    st.write(f"Plant name: **{result['species']['label']}**")
    st.write(f"Species confidence: **{result['species']['confidence'] * 100:.2f}%**")
    st.write(f"Disease/Status: **{result['disease']['label']}**")
    st.write(f"Disease confidence: **{result['disease']['confidence'] * 100:.2f}%**")

    st.subheader("Current Environment")
    st.write(f"Location: **{weather.get('location', city_name)}**")
    st.write(f"Temperature: **{weather.get('temperature_c')}°C**")
    st.write(f"Humidity: **{weather.get('humidity')}%**")
    st.write(f"Precipitation: **{weather.get('precipitation_mm')} mm/h**")
    st.write(f"Weather: **{weather.get('weather_description')}**")
    st.write(f"Sunlight level: **{weather.get('sunlight_level')}**")

    st.subheader("Diagnosis")
    for line in rec["diagnosis"]:
        st.write(f"- {line}")

    st.subheader("Actionable Recommendations")
    for act in rec["actions"]:
        st.write(f"- {act}")


if __name__ == "__main__":
    main()
