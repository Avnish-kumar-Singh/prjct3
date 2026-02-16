from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# Create Spark session
spark = SparkSession.builder.appName("DataCleaning").getOrCreate()

# Load data
df = spark.read.csv("data/flights.csv", header=True, inferSchema=True)

# Drop unwanted column if it exists
if "Unnamed: 27" in df.columns:
    df = df.drop("Unnamed: 27")

# Keep only non-cancelled flights
df_cleaned = df.filter(col("CANCELLED") == "0")

# Drop rows with nulls in important columns
important_columns = ["FL_DATE", "OP_CARRIER", "ORIGIN", "DEST", "DEP_TIME", "ARR_TIME", "ARR_DELAY"]
df_cleaned = df_cleaned.na.drop(subset=important_columns)

# Convert FL_DATE to date type
df_cleaned = df_cleaned.withColumn("FL_DATE", col("FL_DATE").cast("date"))

# Save cleaned data
df_cleaned.write.csv("output/cleaned_flights.csv", header=True, mode="overwrite")

# Show result
df_cleaned.show(5)
print(f"Total rows after cleaning: {df_cleaned.count()}")
