# Bangkok CCTV → Fire Truck Routing

แนะนำสถานีและเส้นทางรถดับเพลิงในกรุงเทพฯ รายชั่วโมง โดยใช้สภาพรถติดจริงที่นับจากภาพ CCTV 100 กล้องของ กทม.
(2110531 Data Science Project)

```
CCTV images ──► YOLO (fine-tuned) ──► vehicles / PCU per image ──► congestion index per camera-hour
                                                                      │
OSM roads + betweenness ─────────────────────────────────► LightGBM (GroupKFold by camera)
                                                                      │  CI for every road edge × hour
Fire stations (BMA) ──► Dijkstra, edge time = t0 × BPR(CI) ◄──────────┘
                           │
                           ├─► best station + route for any incident
                           └─► city-wide 10-min coverage per hour ──► Streamlit + Folium dashboard
```

## Setup
```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
brew install libomp        # macOS only, for LightGBM
```
Put the instructor's `cctv_images.zip` and `cctv_info.csv` in `data/raw/download/`
(or `gdown --folder <drive-url> -O data/raw/download`).

## Run
```bash
python -m src.pipeline.flow            # whole pipeline (Prefect); every step is cached / idempotent
streamlit run dashboard/app.py         # dashboard
```
YOLO fine-tuning and full inference: `notebooks/colab/01_train_yolo.ipynb`, `02_inference_all.ipynb`
(Colab GPU). Put the resulting `detections.parquet` in `data/interim/`; until then the pipeline
falls back to a COCO-pretrained baseline.

Individual steps:

| Step | Command | Output |
|---|---|---|
| Unzip images | `python -m src.pipeline.extract_images` | `data/raw/images/<camera>/` |
| Inventory + cleaning | `python -m src.pipeline.build_inventory` | `cameras`, `images_clean` |
| OSM / BMA / weather / news | `python -m src.scraping.{osm,bma_opendata,weather,fire_news}` | `data/raw/api_cache/`, `weather_hourly`, `fire_events` |
| Label set (pre-annotated) | `python -m src.vision.prepare_label_set` | `data/interim/label_set/` |
| Detections | `python -m src.vision.infer --weights models/best.pt` | `data/interim/detections.parquet` |
| Graph features | `python -m src.routing.graph` | `edges`, `nodes`, `camera_edges` |
| Camera-hour table | `python -m src.analysis.camera_hourly` | `camera_hourly` |
| Patterns + figures | `python -m src.analysis.patterns` | `reports/figures/`, `reports/analysis_summary.json` |
| LightGBM | `python -m src.analysis.density_model` | `models/lgbm_ci.txt`, `edge_ci`, `reports/lgbm_cv.csv` |
| Coverage | `python -m src.routing.coverage` | `coverage_nodes`, `coverage_summary`, `coverage_district` |
| New stations (greedy) | `python -m src.routing.new_stations` | `reports/new_stations.json` |
| Insights (replay real fires) | `python -m src.analysis.insights` | `reports/insights.json` |

All paths and parameters live in `config.yaml`. Progress log: `reports/progress.md`.
