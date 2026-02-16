# scripts/eda_analysis.py
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, when
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create Spark session
spark = SparkSession.builder.appName("EDA_Flight_Delays").getOrCreate()

# Paths
cleaned_data_path = "output/cleaned_flights.csv"
report_dir = "report"
os.makedirs(report_dir, exist_ok=True)

# Load cleaned data
df = spark.read.csv(cleaned_data_path, header=True, inferSchema=True)

# Show schema
df.printSchema()

# Show first few rows
df.show(5)

# Summary statistics
summary_df = df.describe()
summary_df.show()
summary_df.toPandas().to_csv(f"{report_dir}/summary_statistics.csv", index=False)

# Missing values per column
missing_df = df.select([count(when(col(c).isNull(), c)).alias(c) for c in df.columns])
missing_df.show()
missing_df.toPandas().to_csv(f"{report_dir}/missing_values.csv", index=False)

# Top 10 busiest routes
busiest_routes = df.groupBy("ORIGIN", "DEST").count().orderBy(col("count").desc()).limit(10)
busiest_routes.show()
busiest_routes_pd = busiest_routes.toPandas()
busiest_routes_pd.to_csv(f"{report_dir}/busiest_routes.csv", index=False)

# Plot busiest routes
plt.figure(figsize=(10, 6))
sns.barplot(data=busiest_routes_pd, x="count", y="ORIGIN", hue="DEST")
plt.title("Top 10 Busiest Routes")
plt.savefig(f"{report_dir}/busiest_routes.png")
plt.close()

# Average Arrival Delay by Airline
avg_delay_airline = df.groupBy("OP_CARRIER").agg(avg("ARR_DELAY").alias("Avg_Arr_Delay")).orderBy(col("Avg_Arr_Delay").desc())
avg_delay_airline.show()
avg_delay_airline_pd = avg_delay_airline.toPandas()
avg_delay_airline_pd.to_csv(f"{report_dir}/avg_delay_airline.csv", index=False)

# Plot average delay by airline
plt.figure(figsize=(10, 6))
sns.barplot(data=avg_delay_airline_pd, x="Avg_Arr_Delay", y="OP_CARRIER", palette="viridis")
plt.title("Average Arrival Delay by Airline")
plt.savefig(f"{report_dir}/avg_delay_airline.png")
plt.close()

# Airports with highest average arrival delay
avg_delay_airport = df.groupBy("ORIGIN").agg(avg("ARR_DELAY").alias("Avg_Arr_Delay")).orderBy(col("Avg_Arr_Delay").desc()).limit(10)
avg_delay_airport.show()
avg_delay_airport_pd = avg_delay_airport.toPandas()
avg_delay_airport_pd.to_csv(f"{report_dir}/avg_delay_airport.csv", index=False)

# Plot airport delays
plt.figure(figsize=(10, 6))
sns.barplot(data=avg_delay_airport_pd, x="Avg_Arr_Delay", y="ORIGIN", palette="magma")
plt.title("Airports with Highest Average Arrival Delay")
plt.savefig(f"{report_dir}/avg_delay_airport.png")
plt.close()

print(f"\n✅ EDA Completed! Reports and plots are saved in the '{report_dir}' folder.")
