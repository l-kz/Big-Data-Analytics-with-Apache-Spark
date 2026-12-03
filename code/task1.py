# Task 1
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import countDistinct, to_timestamp, to_date, month, dayofweek, hour, count, sum as spark_sum, col, when, row_number, avg

spark = SparkSession.builder.appName("Task1_Q1").getOrCreate()

# environment variables 
my_bucket = os.environ['BUCKET_NAME']
data_bucket = os.environ['DATA_REPOSITORY_BUCKET']

# question 1 
# loading data from csv
df = spark.read.csv(
    f"s3a://{data_bucket}/Expedia/hotels.csv",
    header=True,
    inferSchema=True
)

df.cache()

# counting rows and distinct searches
total_rows = df.count()
distinct_searches = df.select(countDistinct("srch_id")).collect()[0][0]

# printing schema, rows and distinct searches
df.printSchema()
print("Total number of rows:", total_rows)
print("Total number of distinct srch_id values:", distinct_searches)

# enter resultsd in bnucket
from pyspark.sql import Row

# creating a dataframe for csv
result_df = spark.createDataFrame([
    Row(metric="total_rows", value=total_rows),
    Row(metric="distinct_srch_id", value=distinct_searches)
])

# merging csv file into one summary file
result_df.coalesce(1).write.csv(
    f"s3a://{my_bucket}/task1/task1_q1_summary.csv",
    header=True,
    mode="overwrite"
)


# question 2 

# convert date_time to Spark timestamp
df = df.withColumn("date_time", to_timestamp("date_time"))
#  Derive and add the following new columns:
#– date (YYYY-MM-DD)
#– month (1–12)
#– dow (1–7) assumign sunday = 1
#– hour (0–23)

# derived new columns
df = df.withColumn("date", to_date("date_time"))
df = df.withColumn("month", month("date_time"))
df = df.withColumn("dow", dayofweek("date_time"))  
df = df.withColumn("hour", hour("date_time"))

cols = ["srch_id","date_time","date","month","dow","hour"]

sample_df = df.select(*cols).limit(10)
# showing 10 samples:
sample_df.show(10, truncate=False)
# creating csv file for question 2
# write csv file 
sample_df.write.csv(
    f"s3a://{my_bucket}/task1/output/task1_q2_sample/",
    header=True,
    mode="overwrite"
)

# question 3
# question 3a
# group the dataset by date and aggregate
#  total impressions per day = number of rows per day
# total distinct searches per day
# total clicks per day
# total bookings per day
#Create table based on the aggregated metrics.
# one row is one impression
# creating a dataframe to group by date and aggregrate
q3_df = df.groupBy("date").agg(
    count("*").alias("total_impressions"),
    countDistinct("srch_id").alias("total_distinct_searches"),
    spark_sum("click_bool").alias("total_clicks"),
    spark_sum("booking_bool").alias("total_bookings")
)
# ctr = total clicks/ total impressions
q3_df = q3_df.withColumn(
    "ctr",
    col("total_clicks") / col("total_impressions")
)
# conversion rate = total bookings / total impressions
q3_df = q3_df.withColumn(
    "conversion_rate",
    col("total_bookings") / col("total_impressions")
)
# group by date
q3_df = q3_df.orderBy("date")
# dispaly
q3_df.show(10, truncate=False)
# csv question3
q3_df.coalesce(1).write.csv(
    f"s3a://{my_bucket}/task1/output/task1_q3/",
    header=True,
    mode="overwrite"
)

# question 4

#Line chart: hour vs total impressions, split by srch saturday night bool.
#Bar chart: hour vs CTR, split by srch saturday night bool.
# creating dataframe to group by hour and staurday night bool
# computing tot impressions and ctr
q4_df = df.groupBy("hour", "srch_saturday_night_bool").agg(
    count("*").alias("total_impressions"),
    (spark_sum("click_bool") / count("*")).alias("ctr")
)
# sort by hour and then by srch_saturday_night_bool.
q4_df = q4_df.orderBy("hour", "srch_saturday_night_bool")

q4_df.show(10, truncate=False)

# csv file 
q4_df.coalesce(1).write.csv(
    f"s3a://{my_bucket}/task1/output/task1_q4/",
    header=True,
    mode="overwrite"
)

# question 5
# prop_starrating
# Search result ranking position may influence user behaviour
#create a derived column star band using the following groups: 0-2, 3, 4, 5
df = df.withColumn(
    "star_band",
    when(col("prop_starrating") <= 2, "0-2")
    .when(col("prop_starrating") == 3, "3")
    .when(col("prop_starrating") == 4, "4")
    .when(col("prop_starrating") == 5, "5")
)
# Group by position and star band 
q5_df = df.groupBy("position", "star_band").agg(
    spark_sum("click_bool").alias("total_clicks"),
    count("*").alias("total_impressions"),
    spark_sum("booking_bool").alias("total_bookings")
)

# compute total clicks, CTR, conversion rate
q5_df = q5_df.withColumn(
    "ctr",
    col("total_clicks") / col("total_impressions")
)

q5_df = q5_df.withColumn(
    "conversion_rate",
    col("total_bookings") / col("total_impressions")
)
#Sort by position ascending, then by star band.
q5_df = q5_df.orderBy("position", "star_band")
# dispaly table
q5_df.show(10, truncate=False)
# csv file
q5_df.coalesce(1).write.csv(
    f"s3a://{my_bucket}/task1/output/task1_q5_results/",
    header=True,
    mode="overwrite"
)


# question 6
# Group by month and srch destination id and compute total impressions, total bookings, conversion rate
# for each month, Top 10 destinations by total bookings, Top 10 destinations by conversion rate.
# total impressions, total bookings
df = df.withColumn("date", to_date("date_time"))
df = df.withColumn("month", month("date_time"))

q6_df = df.groupBy("month", "srch_destination_id").agg(
    count("*").alias("total_impressions"),
    spark_sum("booking_bool").alias("total_bookings")
)
# compute conversion rate = total bookings/ total impressions
q6_df = q6_df.withColumn(
    "conversion_rate",
    col("total_bookings") / col("total_impressions")
)
# top 10 destinations by total bookings
months = [row["month"] for row in q6_df.select("month").distinct().orderBy("month").collect()]

top10_bookings = None

for mon in months:
    top10 = (
        q6_df.filter(col("month") == mon)
        .orderBy(col("total_bookings").desc())
        .limit(10)
    )
    top10_bookings = top10 if top10_bookings is None else top10_bookings.union(top10)
# top 10 destinations by conversion rate
top10_conversion = None

for mon in months:
    top10 = (
        q6_df.filter(col("month") == mon)
        .orderBy(col("conversion_rate").desc())
        .limit(10)
    )

    top10_conversion = top10 if top10_conversion is None else top10_conversion.union(top10)

# displayign top 10
top10_bookings.orderBy("month", col("total_bookings").desc()).show(40, truncate=False)

top10_conversion.orderBy("month", col("conversion_rate").desc()).show(40, truncate=False)
# csv file
top10_bookings.write.csv(
    f"s3a://{my_bucket}/task1/output/task1_q6_bookings/",
    header=True,
    mode="overwrite"
)

top10_conversion.write.csv(
    f"s3a://{my_bucket}/task1/output/task1_q6_conversion/",
    header=True,
    mode="overwrite"
)

# question 7
# Compute the mean daily search count (distinct searches per date).
#  Identify dates where total searches exceed the mean.
# Display the filtered results
df = df.withColumn("date", to_date("date_time"))
# Compute the mean daily search count (distinct searches per date).
searches = df.groupBy("date").agg(
    countDistinct("srch_id").alias("total_searches")
)
# calc mean
mean = searches.agg(
    avg("total_searches").alias("mean_searches")
).collect()[0]["mean_searches"]

print("Mean searches:", mean)
#  Identify dates where total searches exceed the mean.
exceeded_days = searches.filter(
    col("total_searches") > mean)
# displaying results
exceeded_days.orderBy("date").show(10, truncate=False)
# csv file
exceeded_days.coalesce(1).write.csv(
    f"s3a://{my_bucket}/task1/output/task1_q7_results/",
    header=True,
    mode="overwrite"
)
# all searches csv for line chart
searches.coalesce(1).write.csv(
    f"s3a://{my_bucket}/task1/output/task1_q7_all/",
    header=True,
    mode="overwrite"
)
spark.stop()
