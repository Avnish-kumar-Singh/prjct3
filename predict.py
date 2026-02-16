# from pyspark.sql import SparkSession
# from pyspark.ml import PipelineModel

# # Create Spark session
# spark = SparkSession.builder.appName("FlightDelayPrediction").getOrCreate()

# # Load trained model
# model = PipelineModel.load("models/flight_rf_model")

# # Example new flight data
# data = [
#     (1, "AA", "JFK", "LAX", 15, 6, 2025, 1200, 5)  
#     # (id, airline, origin, destination, day, month, year, departure_time, distance)
# ]

# columns = ["id", "Airline", "Origin", "Dest", "Day", "Month", "Year", "DepTime", "Distance"]

# new_df = spark.createDataFrame(data, columns)

# # Run prediction
# predictions = model.transform(new_df)
# predictions.select("Airline", "Origin", "Dest", "DepTime", "prediction").show()







from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

# Create Spark session
spark = SparkSession.builder.appName("FlightDelayPrediction").getOrCreate()

# Load trained model
model = PipelineModel.load("models/flight_rf_model")

# Example: create sample test data (replace with real input later)
data = [
    ("AA", "JFK", "LAX", 930, 2475, "2023-08-10"),
    ("DL", "ATL", "ORD", 1430, 606, "2023-08-11")
]

# Define schema
columns = ["OP_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME", "DISTANCE", "FL_DATE"]
df = spark.createDataFrame(data, columns)

# Feature engineering (same as training)
from pyspark.sql.functions import col, dayofmonth, month, dayofweek
df = df.withColumn("FL_DATE", col("FL_DATE").cast("date")) \
       .withColumn("Day", dayofmonth(col("FL_DATE"))) \
       .withColumn("Month", month(col("FL_DATE"))) \
       .withColumn("DayOfWeek", dayofweek(col("FL_DATE"))) \
       .withColumn("DepHour", (col("CRS_DEP_TIME") / 100).cast("int"))

# Run predictions
predictions = model.transform(df)

# Show results
predictions.select("OP_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME", "DISTANCE", "prediction").show()
