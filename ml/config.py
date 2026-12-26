"""Shared configuration, environment loading, and Spark session builder."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (PROJECT_ROOT / "configs" / "profiles.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def get_raw_paths(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    cfg = cfg or load_config()
    raw_dir = resolve_path(os.getenv("RAW_DATA_DIR", "."))
    return {k: (raw_dir / v).resolve() for k, v in cfg["raw_files"].items()}


def get_data_dir(profile: str) -> Path:
    return resolve_path(os.getenv("DATA_DIR", "data")) / "processed" / profile


def get_splits_dir(profile: str) -> Path:
    return resolve_path(os.getenv("DATA_DIR", "data")) / "splits" / profile


def get_artifacts_dir(profile: str) -> Path:
    return resolve_path(os.getenv("ARTIFACTS_DIR", "artifacts")) / profile


def get_reports_dir() -> Path:
    return resolve_path(os.getenv("REPORTS_DIR", "reports"))


def configure_spark_env(cfg: dict[str, Any] | None = None) -> None:
    cfg = cfg or load_config()
    spark_cfg = cfg.get("spark", {})

    java_home = os.getenv("JAVA_HOME") or spark_cfg.get("java_home", "")
    if java_home and Path(java_home).exists():
        os.environ["JAVA_HOME"] = str(Path(java_home))
        java_bin = str(Path(java_home) / "bin")
        if java_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = java_bin + os.pathsep + os.environ.get("PATH", "")

    hadoop_home_raw = os.getenv("HADOOP_HOME") or spark_cfg.get("hadoop_home", "tools/hadoop")
    hadoop_home = resolve_path(hadoop_home_raw)
    if hadoop_home.exists():
        os.environ["HADOOP_HOME"] = str(hadoop_home)
        hadoop_bin = str(hadoop_home / "bin")
        if hadoop_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = hadoop_bin + os.pathsep + os.environ.get("PATH", "")

    py_exec = sys.executable
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(1024)
            if ctypes.windll.kernel32.GetShortPathNameW(py_exec, buf, 1024):
                py_exec = buf.value
        except Exception:
            pass
    os.environ["PYSPARK_PYTHON"] = py_exec
    os.environ["PYSPARK_DRIVER_PYTHON"] = py_exec

    local_dir = resolve_path(os.getenv("SPARK_LOCAL_DIR") or spark_cfg.get("local_dir", "D:/BookVerseData/spark_tmp"))
    local_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SPARK_LOCAL_DIR"] = str(local_dir)


def build_spark_session(
    app_name: str = "BookVerse",
    driver_memory: str | None = None,
    shuffle_partitions: int | None = None,
    master: str = "local[6]",
):
    cfg = load_config()
    configure_spark_env(cfg)
    spark_cfg = cfg.get("spark", {})

    from pyspark.sql import SparkSession

    mem = driver_memory or spark_cfg.get("driver_memory", "3g")
    parts = str(shuffle_partitions or spark_cfg.get("shuffle_partitions", 32))
    local_dir = str(resolve_path(os.getenv("SPARK_LOCAL_DIR") or spark_cfg.get("local_dir", "D:/BookVerseData/spark_tmp")))

    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", mem)
        .config("spark.driver.maxResultSize", "1g")
        .config("spark.sql.shuffle.partitions", parts)
        .config("spark.default.parallelism", str(spark_cfg.get("default_parallelism", 12)))
        .config("spark.local.dir", local_dir)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
