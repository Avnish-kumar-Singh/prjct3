# from pyspark.sql import SparkSession
# from pyspark.sql.functions import col, dayofmonth, month, dayofweek
# from pyspark.ml.feature import StringIndexer, VectorAssembler
# from pyspark.ml.regression import RandomForestRegressor
# from pyspark.ml.evaluation import RegressionEvaluator
# from pyspark.ml import Pipeline

# # Create Spark session
# spark = SparkSession.builder.appName("FlightDelayPrediction").getOrCreate()

# # Load cleaned data
# df = spark.read.csv("output/cleaned_flights.csv", header=True, inferSchema=True)

# # ===== FEATURE ENGINEERING =====
# df = df.withColumn("Day", dayofmonth(col("FL_DATE"))) \
#        .withColumn("Month", month(col("FL_DATE"))) \
#        .withColumn("DayOfWeek", dayofweek(col("FL_DATE"))) \
#        .withColumn("DepHour", (col("CRS_DEP_TIME") / 100).cast("int"))

# # Index categorical columns
# indexer_carrier = StringIndexer(inputCol="OP_CARRIER", outputCol="CarrierIndex", handleInvalid="skip")
# indexer_origin = StringIndexer(inputCol="ORIGIN", outputCol="OriginIndex", handleInvalid="skip")
# indexer_dest = StringIndexer(inputCol="DEST", outputCol="DestIndex", handleInvalid="skip")

# # Assemble features
# feature_cols = ["CarrierIndex", "OriginIndex", "DestIndex", "DepHour", "DISTANCE", "Day", "Month", "DayOfWeek"]
# assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# # ===== MODEL =====
# rf = RandomForestRegressor(
#     featuresCol="features",
#     labelCol="ARR_DELAY",
#     numTrees=50,
#     maxBins=500  # FIX: Increased to handle large number of categories
# )

# pipeline = Pipeline(stages=[indexer_carrier, indexer_origin, indexer_dest, assembler, rf])

# # Train-test split
# train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

# # Train model
# model = pipeline.fit(train_df)

# # Predictions
# predictions = model.transform(test_df)

# # ===== EVALUATION =====
# evaluator_rmse = RegressionEvaluator(labelCol="ARR_DELAY", predictionCol="prediction", metricName="rmse")
# evaluator_mae = RegressionEvaluator(labelCol="ARR_DELAY", predictionCol="prediction", metricName="mae")
# evaluator_r2 = RegressionEvaluator(labelCol="ARR_DELAY", predictionCol="prediction", metricName="r2")

# rmse = evaluator_rmse.evaluate(predictions)
# mae = evaluator_mae.evaluate(predictions)
# r2 = evaluator_r2.evaluate(predictions)

# print(f"📊 Model Performance:")
# print(f"  RMSE = {rmse:.2f}")
# print(f"  MAE  = {mae:.2f}")
# print(f"  R²   = {r2:.2f}")

# # Save model
# model.write().overwrite().save("output/flight_delay_model")
# print("✅ Model saved to output/flight_delay_model")



from pyspark.sql import SparkSession
from pyspark.sql.functions import col, dayofmonth, month, dayofweek
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline

# Create Spark session
spark = SparkSession.builder.appName("FlightDelayPrediction").getOrCreate()

# Load cleaned data
df = spark.read.csv("output/cleaned_flights.csv", header=True, inferSchema=True)

# ===== FEATURE ENGINEERING =====
df = df.withColumn("Day", dayofmonth(col("FL_DATE"))) \
       .withColumn("Month", month(col("FL_DATE"))) \
       .withColumn("DayOfWeek", dayofweek(col("FL_DATE"))) \
       .withColumn("DepHour", (col("CRS_DEP_TIME") / 100).cast("int"))

# Index categorical columns
indexer_carrier = StringIndexer(inputCol="OP_CARRIER", outputCol="CarrierIndex", handleInvalid="skip")
indexer_origin = StringIndexer(inputCol="ORIGIN", outputCol="OriginIndex", handleInvalid="skip")
indexer_dest = StringIndexer(inputCol="DEST", outputCol="DestIndex", handleInvalid="skip")

# Assemble features
feature_cols = ["CarrierIndex", "OriginIndex", "DestIndex", "DepHour", "DISTANCE", "Day", "Month", "DayOfWeek"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# ===== MODEL =====
rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="ARR_DELAY",
    numTrees=50,
    maxBins=500  # To handle large categorical values
)

pipeline = Pipeline(stages=[indexer_carrier, indexer_origin, indexer_dest, assembler, rf])

# Train-test split
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

# Train model
model = pipeline.fit(train_df)

# Predictions
predictions = model.transform(test_df)

# ===== EVALUATION =====
evaluator_rmse = RegressionEvaluator(labelCol="ARR_DELAY", predictionCol="prediction", metricName="rmse")
evaluator_mae = RegressionEvaluator(labelCol="ARR_DELAY", predictionCol="prediction", metricName="mae")
evaluator_r2 = RegressionEvaluator(labelCol="ARR_DELAY", predictionCol="prediction", metricName="r2")

rmse = evaluator_rmse.evaluate(predictions)
mae = evaluator_mae.evaluate(predictions)
r2 = evaluator_r2.evaluate(predictions)

print(f"📊 Model Performance:")
print(f"  RMSE = {rmse:.2f}")
print(f"  MAE  = {mae:.2f}")
print(f"  R²   = {r2:.2f}")

# ===== SAVE MODEL =====
model.write().overwrite().save("models/flight_rf_model")
print("✅ Model saved to models/flight_rf_model")

