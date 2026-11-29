"""End-to-end Prefect flow: raw images + APIs -> processed tables -> model -> routing coverage.

    python -m src.pipeline.flow                 # full run (every step is idempotent / cached)
    python -m src.pipeline.flow --skip-vision   # use existing detections (Colab output or baseline)

YOLO training/inference runs on Colab (notebooks/colab/); locally the flow only runs inference
if no detections file exists yet (COCO baseline).
"""
import argparse

from prefect import flow, task

from src.config import load_config, path, resolve


@task(retries=2, retry_delay_seconds=30)
def extract():
    from src.pipeline.extract_images import extract_images
    return extract_images()


@task
def inventory():
    from src.pipeline.build_inventory import main
    main()


@task(retries=3, retry_delay_seconds=60)
def scrape_osm():
    from src.scraping.osm import fetch_districts, fetch_fire_stations, fetch_graph
    fetch_fire_stations(); fetch_districts(); fetch_graph()


@task(retries=3, retry_delay_seconds=30)
def scrape_bma():
    from src.scraping.bma_opendata import fetch_files
    fetch_files()


@task(retries=3, retry_delay_seconds=30)
def scrape_weather():
    from src.scraping.weather import build_weather
    build_weather()


@task(retries=2, retry_delay_seconds=120)
def scrape_fire_news():
    from src.scraping.fire_news import build_fire_events
    build_fire_events()


@task
def vision_detections():
    cfg = load_config()
    if resolve(cfg["vision"]["detections_file"]).exists() or resolve(cfg["analysis"]["baseline_detections_file"]).exists():
        return "existing"
    from src.vision.infer import run
    run(str(path("models") / "yolo11s.pt"), resolve(cfg["analysis"]["baseline_detections_file"]), coco=True)
    return "baseline"


@task
def graph_features():
    from src.routing.graph import build_edges, build_nodes, snap_cameras
    snap_cameras(build_edges()); build_nodes()


@task
def camera_hourly():
    from src.analysis.camera_hourly import build
    build()


@task
def patterns():
    from src.analysis.patterns import main
    main()


@task
def density_model():
    from src.analysis.density_model import main
    main()


@task
def coverage():
    from src.routing.coverage import main
    main()


@task
def new_stations():
    from src.routing.new_stations import main
    main()


@task
def insights():
    from src.analysis.insights import main
    main()


@flow(name="bkk-fire-routing", log_prints=True)
def pipeline(skip_vision: bool = False):
    imgs = inventory.submit(wait_for=[extract.submit()])
    osm = scrape_osm.submit()
    bma = scrape_bma.submit()
    wx = scrape_weather.submit(wait_for=[imgs])
    news = scrape_fire_news.submit(wait_for=[osm])
    det = vision_detections.submit(wait_for=[imgs]) if not skip_vision else None
    g = graph_features.submit(wait_for=[osm, imgs])
    ch = camera_hourly.submit(wait_for=[wx] + ([det] if det else []))
    pat = patterns.submit(wait_for=[ch])
    dm = density_model.submit(wait_for=[ch, g])
    cov = coverage.submit(wait_for=[dm, bma])
    ns = new_stations.submit(wait_for=[cov])
    ins = insights.submit(wait_for=[cov, news])
    for f in (pat, ns, ins):
        f.result()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-vision", action="store_true")
    pipeline(skip_vision=ap.parse_args().skip_vision)
