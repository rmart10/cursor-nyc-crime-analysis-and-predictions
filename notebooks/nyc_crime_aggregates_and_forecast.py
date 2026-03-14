# Databricks notebook source
# MAGIC %md
# MAGIC # NYC Crime Data – Aggregates and 2026 Forecast
# MAGIC
# MAGIC Reads `bronze_dev.nyc_crime_data.nypd_complaint_data_current_year_to_date_20260314`,
# MAGIC aggregates by **BORO_NM** and **JURIS_DESC**, then projects volumes for the remainder of 2026.

# COMMAND ----------

from pyspark.sql import functions as F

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

# YTD window: data is through 2026-03-14 → 74 days (Jan 1–Mar 14)
# Remainder of 2026: Mar 15–Dec 31
from datetime import date

ytd_end = date(2026, 3, 14)
year_start = date(2026, 1, 1)
year_end = date(2026, 12, 31)
ytd_days = (ytd_end - year_start).days + 1
remaining_days = (year_end - ytd_end).days

print(f"YTD days (through {ytd_end}): {ytd_days}")
print(f"Remaining days in 2026: {remaining_days}")

# COMMAND ----------

# Assume a date column exists; if not, use current row count as YTD total
# Common column names: CMPLNT_FR_DT, RPT_DT, or similar
date_col = None
for c in ["CMPLNT_FR_DT", "RPT_DT", "Created_Date", "created_date"]:
    if c in df.columns:
        date_col = c
        break

if date_col:
    df_with_date = df.withColumn("_dt", F.to_date(F.col(date_col), "yyyy-MM-dd"))
    ytd_df = df_with_date.filter(
        (F.col("_dt") >= F.lit(year_start)) & (F.col("_dt") <= F.lit(ytd_end))
    )
else:
    # No date column: treat entire table as YTD
    ytd_df = df

# COMMAND ----------

# Predict by BORO_NM: daily rate * remaining days
count_col = F.count("*").alias("ytd_count")
agg_boro_ytd = (
    ytd_df.groupBy("BORO_NM")
    .agg(count_col)
    .withColumn("daily_rate", F.col("ytd_count") / ytd_days)
    .withColumn("predicted_remainder_2026", F.round(F.col("daily_rate") * remaining_days, 0))
    .withColumn("predicted_total_2026", F.col("ytd_count") + F.col("predicted_remainder_2026"))
    .orderBy(F.desc("predicted_total_2026"))
)

print("Predicted volumes by BORO_NM for remainder of 2026 (and full year):")
agg_boro_ytd.show(100, truncate=False)

# COMMAND ----------

# Predict by JURIS_DESC
agg_juris_ytd = (
    ytd_df.groupBy("JURIS_DESC")
    .agg(count_col)
    .withColumn("daily_rate", F.col("ytd_count") / ytd_days)
    .withColumn("predicted_remainder_2026", F.round(F.col("daily_rate") * remaining_days, 0))
    .withColumn("predicted_total_2026", F.col("ytd_count") + F.col("predicted_remainder_2026"))
    .orderBy(F.desc("predicted_total_2026"))
)

print("Predicted volumes by JURIS_DESC for remainder of 2026 (and full year):")
agg_juris_ytd.show(100, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary: prediction volumes for remainder of 2026
# MAGIC
# MAGIC Display as pandas for clean printout.

# COMMAND ----------

print("=" * 80)
print("PREDICTION VOLUMES FOR REMAINDER OF 2026 CALENDAR YEAR")
print("=" * 80)
print("\nBy BORO_NM:")
display(agg_boro_ytd.select("BORO_NM", "ytd_count", "predicted_remainder_2026", "predicted_total_2026"))

# COMMAND ----------

print("\nBy JURIS_DESC:")
display(agg_juris_ytd.select("JURIS_DESC", "ytd_count", "predicted_remainder_2026", "predicted_total_2026"))
