from pyspark.sql import SparkSession

# Create Spark session
spark = SparkSession.builder \
    .appName("FlightDelayTest") \
    .getOrCreate()

# Load the CSV
df = spark.read.csv("data/flights.csv", header=True, inferSchema=True)

# Show schema and few rows
df.printSchema()
df.show(5)
