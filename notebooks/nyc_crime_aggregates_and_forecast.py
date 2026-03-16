# Databricks notebook source
# MAGIC %md
# MAGIC # NYC Crime Data – Aggregates and 2026 Forecast
# MAGIC
# MAGIC Reads `bronze_dev.nyc_crime_data.nypd_complaint_data_current_year_to_date_20260314`,
# MAGIC aggregates by **BORO_NM** and **JURIS_DESC**, then projects volumes for the remainder of 2026.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T
import requests
from datetime import date, datetime, timedelta


def parse_complaint_datetime(date_str: str, time_str: str) -> datetime | None:
    """
    Parse NYPD complaint date/time strings into a Python datetime.
    Tries several common patterns seen in NYC Open Data.
    """
    if date_str is None or time_str is None:
        return None

    date_str = str(date_str).strip()
    time_str = str(time_str).strip()
    candidates = [
        ("%m/%d/%Y", "%H:%M:%S"),
        ("%Y-%m-%d", "%H:%M:%S"),
        ("%m/%d/%Y", "%H:%M"),
        ("%Y-%m-%d", "%H:%M"),
    ]
    for date_fmt, time_fmt in candidates:
        try:
            return datetime.strptime(f"{date_str} {time_str}", f"{date_fmt} {time_fmt}")
        except Exception:
            continue
    return None


def fetch_weather_observations(
    start_ts: datetime,
    end_ts: datetime,
    weather_gov_zone_id: str = "NYZ072",
) -> list[dict]:
    """
    Call the weather.gov observations endpoint for the given forecast zone and time window.

    Endpoint pattern (zone-based):
      https://api.weather.gov/zones/forecast/{zoneId}/observations?start=...&end=...
    """
    base_url = "https://api.weather.gov"
    path = f"/zones/forecast/{weather_gov_zone_id}/observations"

    params = {
        "start": start_ts.isoformat(),
        "end": end_ts.isoformat(),
    }

    # NWS requires a User-Agent with contact info; replace with your team/email if desired.
    headers = {
        "Accept": "application/geo+json",
        "User-Agent": "cursor-nyc-crime-analysis (contact: you@example.com)",
    }

    try:
        resp = requests.get(base_url + path, headers=headers, params=params, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as e:
        print(f"Weather API call failed for zone {weather_gov_zone_id} between {start_ts} and {end_ts}: {e}")
        return []

    observations: list[dict] = []
    for feature in payload.get("features", []):
        props = feature.get("properties", {}) or {}

        # Station may be an ID or URL; we store it as stationName per requirement.
        station = props.get("station")
        station_name = None
        if isinstance(station, str):
            station_name = station
        elif isinstance(station, dict):
            # In case the API returns an expanded station object.
            station_name = station.get("name") or station.get("id")

        observations.append(
            {
                "textDescription": props.get("textDescription"),
                "stationName": station_name,
                "timestamp": props.get("timestamp"),
            }
        )

    return observations

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Read source table

# COMMAND ----------

table_name = "bronze_dev.nyc_crime_data.nypd_complaint_data_current_year_to_date_20260314"
df = spark.table(table_name)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Aggregate record counts by BORO_NM and JURIS_DESC

# COMMAND ----------

agg_boro = (
    df.groupBy("BORO_NM")
    .agg(F.count("*").alias("record_count"))
    .orderBy(F.desc("record_count"))
)
agg_boro.show(100, truncate=False)

# COMMAND ----------

agg_juris = (
    df.groupBy("JURIS_DESC")
    .agg(F.count("*").alias("record_count"))
    .orderBy(F.desc("record_count"))
)
agg_juris.show(100, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Prediction volumes for remainder of 2026
# MAGIC
# MAGIC Uses year-to-date daily rate × remaining days in 2026.

# COMMAND ----------

ytd_end = date(2026, 3, 14)
year_start = date(2026, 1, 1)
year_end = date(2026, 12, 31)
ytd_days = (ytd_end - year_start).days + 1
remaining_days = (year_end - ytd_end).days

print(f"YTD days (through {ytd_end}): {ytd_days}")
print(f"Remaining days in 2026: {remaining_days}")

# COMMAND ----------

# Find date column and parse; table name suggests data is already YTD, so we use full table if filter yields nothing
date_col = None
for c in ["CMPLNT_FR_DT", "RPT_DT", "CMPLNT_TO_DT", "Created_Date", "created_date"]:
    if c in df.columns:
        date_col = c
        break

if date_col:
    # Try common formats: NYC Open Data often uses MM/dd/yyyy; some sources use yyyy-MM-dd
    col_dt = F.col(date_col)
    _dt = (
        F.coalesce(
            F.to_date(col_dt, "yyyy-MM-dd"),
            F.to_date(col_dt, "MM/dd/yyyy"),
            F.to_date(col_dt, "yyyy-MM-dd HH:mm:ss"),
            F.to_date(col_dt, "MM/dd/yyyy HH:mm:ss"),
        )
    )
    df_with_date = df.withColumn("_dt", _dt)
    ytd_df = df_with_date.filter(
        (F.col("_dt").isNotNull())
        & (F.col("_dt") >= F.lit(year_start))
        & (F.col("_dt") <= F.lit(ytd_end))
    )
    ytd_count = ytd_df.count()
    if ytd_count == 0:
        # Date filter left empty (wrong format or no 2026 data); use full table as YTD
        print("Date filter returned 0 rows; using full table as YTD (table is assumed to be YTD).")
        ytd_df = df
    else:
        print(f"Using date column '{date_col}'; YTD row count: {ytd_count}")
else:
    print("No date column found; using full table as YTD.")
    ytd_df = df

# COMMAND ----------

# Build prediction tables: daily_rate = ytd_count / ytd_days; predicted_remainder = daily_rate * remaining_days
count_col = F.count("*").alias("ytd_count")
agg_boro_ytd = (
    ytd_df.groupBy("BORO_NM")
    .agg(count_col)
    .withColumn("daily_rate", F.col("ytd_count") / F.lit(ytd_days).cast("double"))
    .withColumn("predicted_remainder_2026", F.round(F.col("daily_rate") * remaining_days, 0).cast("long"))
    .withColumn("predicted_total_2026", (F.col("ytd_count") + F.col("predicted_remainder_2026")).cast("long"))
    .orderBy(F.desc("predicted_total_2026"))
)

agg_juris_ytd = (
    ytd_df.groupBy("JURIS_DESC")
    .agg(count_col)
    .withColumn("daily_rate", F.col("ytd_count") / F.lit(ytd_days).cast("double"))
    .withColumn("predicted_remainder_2026", F.round(F.col("daily_rate") * remaining_days, 0).cast("long"))
    .withColumn("predicted_total_2026", (F.col("ytd_count") + F.col("predicted_remainder_2026")).cast("long"))
    .orderBy(F.desc("predicted_total_2026"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Predictions by borough (BORO_NM)

# COMMAND ----------

predictions_boro = agg_boro_ytd.select(
    F.col("BORO_NM").alias("borough"),
    F.col("ytd_count").alias("ytd_count"),
    F.col("predicted_remainder_2026").alias("predicted_remainder_2026"),
    F.col("predicted_total_2026").alias("predicted_total_2026"),
)
print("Predicted volumes by BORO_NM for remainder of 2026 and full year:")
predictions_boro.show(100, truncate=False)
display(predictions_boro)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Predictions by jurisdiction (JURIS_DESC)

# COMMAND ----------

predictions_juris = agg_juris_ytd.select(
    F.col("JURIS_DESC").alias("jurisdiction"),
    F.col("ytd_count").alias("ytd_count"),
    F.col("predicted_remainder_2026").alias("predicted_remainder_2026"),
    F.col("predicted_total_2026").alias("predicted_total_2026"),
)
print("Predicted volumes by JURIS_DESC for remainder of 2026 and full year:")
predictions_juris.show(100, truncate=False)
display(predictions_juris)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary: prediction volumes for remainder of 2026
# MAGIC
# MAGIC **predicted_remainder_2026** = expected count for Mar 15–Dec 31, 2026.  
# MAGIC **predicted_total_2026** = YTD count + predicted remainder (full year).

# COMMAND ----------

print("=" * 80)
print("PREDICTION VOLUMES FOR REMAINDER OF 2026 CALENDAR YEAR")
print("=" * 80)
display(predictions_boro)
display(predictions_juris)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Weather.gov observations lookup (per complaint time)

# COMMAND ----------

# Extract distinct complaint date/time pairs from the source table
complaint_times_df = (
    df.select("CMPLNT_FR_DT", "CMPLNT_FR_TM")
    .dropna(subset=["CMPLNT_FR_DT", "CMPLNT_FR_TM"])
    .distinct()
)

print(f"Distinct complaint date/time combinations: {complaint_times_df.count()}")

# Collect to driver for API calls (suitable for prototyping / limited YTD size)
complaint_times = complaint_times_df.collect()
print(f"Collected {len(complaint_times)} complaint timestamps for weather lookup.")

zone_id = "NYZ072"
weather_rows: list[tuple] = []

for row in complaint_times:
    dt_str = row["CMPLNT_FR_DT"]
    tm_str = row["CMPLNT_FR_TM"]
    base_dt = parse_complaint_datetime(dt_str, tm_str)
    if base_dt is None:
        continue

    start_ts = base_dt - timedelta(minutes=10)
    end_ts = base_dt + timedelta(minutes=10)

    obs = fetch_weather_observations(start_ts, end_ts, weather_gov_zone_id=zone_id)
    for o in obs:
        if not o.get("timestamp"):
            continue
        weather_rows.append(
            (
                o.get("textDescription"),
                o.get("stationName"),
                o.get("timestamp"),
            )
        )

print(f"Total weather observations fetched: {len(weather_rows)}")

if weather_rows:
    weather_df_raw = spark.createDataFrame(
        weather_rows,
        schema=T.StructType(
            [
                T.StructField("textDescription", T.StringType(), True),
                T.StructField("stationName", T.StringType(), True),
                T.StructField("timestamp_str", T.StringType(), True),
            ]
        ),
    )

    weather_df = weather_df_raw.withColumn(
        "timestamp", F.to_timestamp(F.col("timestamp_str"))
    ).drop("timestamp_str")

    # Create or replace Unity Catalog table in bronze_dev schema
    target_table = "bronze_dev.weather_gov_observations"
    (
        weather_df.write.mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(target_table)
    )
    print(f"Weather observations written to {target_table}")
else:
    print("No weather observations fetched; weather_gov_observations table not updated.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Join complaint data to weather observations
# MAGIC
# MAGIC Joins complaints to weather by matching observations whose timestamps fall within
# MAGIC ±10 minutes of the complaint time.

# COMMAND ----------

# Build a complaint timestamp from date + time for joining
complaints_with_ts = df.withColumn(
    "cmplnt_ts",
    F.to_timestamp(
        F.concat_ws(" ", F.col("CMPLNT_FR_DT").cast("string"), F.col("CMPLNT_FR_TM").cast("string"))
    ),
)

weather_obs_df = spark.table("bronze_dev.weather_gov_observations")

joined_df = complaints_with_ts.join(
    weather_obs_df,
    (
        (weather_obs_df.timestamp >= complaints_with_ts.cmplnt_ts - F.expr("INTERVAL 10 MINUTES"))
        & (weather_obs_df.timestamp <= complaints_with_ts.cmplnt_ts + F.expr("INTERVAL 10 MINUTES"))
    ),
    how="left",
)

print("Sample of complaints joined to weather observations:")
display(joined_df.limit(100))
