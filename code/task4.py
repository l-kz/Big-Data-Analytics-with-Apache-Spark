# task 4 
# question 1
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, split, to_timestamp, window, count, avg, when, sum as spark_sum
from pyspark.sql.types import DoubleType, IntegerType
from pyspark.sql.functions import regexp_extract
from pyspark.sql.functions import from_unixtime

spark = SparkSession.builder.appName("Task4").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
spark.conf.set(
    "spark.sql.streaming.statefulOperator.checkCorrectness.enabled",
    "false"
)
my_bucket = os.environ["BUCKET_NAME"]
# streaming source
smoke_host = os.getenv(
    "STREAMING_SERVER_SMOKE",
    "smoke-detection.stream-emulator.svc.cluster.local"
)
smoke_port = int(os.getenv("STREAMING_SERVER_SMOKE_PORT", "5551"))

logsDF = (spark.readStream
    .format("socket")
    .option("host", smoke_host)
    .option("port", smoke_port)
    .option("includeTimestamp", "true")
    .load()
)

# split csv
split_df = logsDF.withColumn("cols", split(col("value"), ","))

#Parse and cast fields
parsed_df = split_df.filter(
    col("cols")[1].rlike("^\\d{10}$")  # Unix timestamp = 10 digits
).select(
    to_timestamp(from_unixtime(col("cols")[1].cast("long"))).alias("event_time"),
    col("cols")[2].cast(DoubleType()).alias("temperature"),
    col("cols")[3].cast(DoubleType()).alias("humidity"),
    col("cols")[4].cast(DoubleType()).alias("tvoc"),
    col("cols")[5].cast(DoubleType()).alias("eco2"),
    col("cols")[10].cast(DoubleType()).alias("pm25"),
    col("cols")[15].cast(IntegerType()).alias("fire_alarm")
)
# printSchema()
# use ==== for search through terminla later
print("----===== Q1: schema =====----")
parsed_df.printSchema()

# Write output to console in append mode, non-truncated.
q1 = parsed_df.writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", "false") \
    .start()

print("----===== Q1: run 60 =====----")
time.sleep(60)
q1.stop()
print("----===== Q1: completed =====-----=")


# question 2
# Apply a watermark of 5 seconds on event time
watermarked_df = parsed_df.withWatermark("event_time", "5 seconds")
# Use an aggregation that requires event-time state
windowed_counts = watermarked_df.groupBy(
    window(col("event_time"), "10 seconds")
).agg(
    count("*").alias("num_events")
)
# make watermark effect visible
# append
# windowed results are only emitted once compleyte
q2 = windowed_counts.writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", "false") \
    .start()

print("----===== Q2: run 60 =====----")
time.sleep(60)
q2.stop()
print("----===== Q2: Dcompleted =====----")

# question 3a
# windowDuration = 60 seconds
# slideDuration = 30 seconds
#  number of readings where humidity < 50 per window# Name the output column low humidity count
low_humidity_df = parsed_df.filter(col("humidity") < 50)

sliding_counts = low_humidity_df.groupBy(
    window(col("event_time"), "60 seconds", "30 seconds")
).agg(
    count("*").alias("low_humidity_count")
)
# writing stream
# Name the output column low humidity count
# Write to console in update mode
q3a = sliding_counts.writeStream \
    .outputMode("update") \
    .format("console") \
    .option("truncate", "false") \
    .start()

print("----===== Q3a: run 120 =====----")
time.sleep(60)
q3a.stop()
print("----===== Q3a: completed =====----")

# question 3b
# Maintain running (stateful) counts of readings grouped by fire alarm
checkpoint_path = f"s3a://{my_bucket}/task4/checkpoints/q3b_new/"
alarm_counts = parsed_df.groupBy("fire_alarm").count()
# Compute alarm totals grouped by fire alarm
# sort
#  either groubBy("fire alarm") in complete mode, or mapGroupsWithState
#  output is sorted by descending count


q3b = alarm_counts.writeStream \
    .outputMode("update") \
    .format("console") \
    .option("truncate", "false") \
    .option("checkpointLocation", checkpoint_path) \
    .start()

print("----===== Q3b: Run 60 =====----")
time.sleep(60)

q3b.stop()
print("----===== Q3b: completed =====----")


# question 4a
# Group by fire alarm and compute:
# average temperature (avg temp)

# average PM2.5 (avg pm25)
alarm_agg = parsed_df.groupBy("fire_alarm").agg(
    avg("temperature").alias("avg_temp"),
    avg("pm25").alias("avg_pm25")
)

# wrtie
q4a = alarm_agg.writeStream \
    .outputMode("complete") \
    .format("console") \
    .option("truncate", "false") \
    .start()

print("----===== Q4a: run 60 =====----")
time.sleep(60)
q4a.stop()
print("----===== Q4a: completed =====----")

# question 4b
# high-risk reading as a row

# eco2 ≥ 415 and humidity ≥ 50
# Create a derived binary column high risk
# high risk = 1 if the row satisfies the high-risk condition, else =0
risk_df = parsed_df.withColumn(
    "high_risk",
    when(
        (col("eco2") >= 415) & (col("humidity") >= 50),
        1
    ).otherwise(0)
)
# Group by high risk
#  compute counts risk_count
risk_counts = risk_df.groupBy("high_risk") \
    .count() \
    .withColumnRenamed("count", "risk_count")
# trigger(processingTime = "15 seconds")
# output in complete mod#
q4b = risk_counts.writeStream \
    .outputMode("complete") \
    .format("console") \
    .option("truncate", "false") \
    .trigger(processingTime="15 seconds") \
    .start()

print("----===== Q4b: run 60 =====----")
time.sleep(60)
q4b.stop()
print("----===== Q4b: completed =====----")

# questyion 5
# same sliding window parameters as Q3a
# window tvoc alert = 1 if the number of rows with tvoc ≥ T in the window is at least K
# window risk = 1 if the number of high-risk rows in the window is at least M, where high-risk means eco2 ≥ 415 and humidity ≥ 50.
# Use T = 20, K = 1, and M = 1
flagged_df = parsed_df.withWatermark("event_time", "10 seconds") \
    .withColumn(
        "tvoc_flag",
        when(col("tvoc") >= 20, 1).otherwise(0)
    ).withColumn(
        "risk_flag",
        when(
            (col("eco2") >= 415) & (col("humidity") >= 50),
            1
        ).otherwise(0)
    )
#  tvoc alert count = count of rows where tvoc ≥ 20
#  risk count = count of rows satisfying the high-risk condition

window_counts = flagged_df.groupBy(
    window(col("event_time"), "60 seconds", "30 seconds")
).agg(
    spark_sum("tvoc_flag").alias("tvoc_alert_count"),
    spark_sum("risk_flag").alias("risk_count")
)
# window tvoc alert = (tvoc alert count ≥ K)
# window risk = (risk count ≥ M)
window_labels = window_counts.withColumn(
    "window_tvoc_alert",
    when(col("tvoc_alert_count") >= 1, 1).otherwise(0)
).withColumn(
    "window_risk",
    when(col("risk_count") >= 1, 1).otherwise(0)
)
# 2 × 2 confusion matrix
confusion_matrix = window_labels.groupBy(
    "window_tvoc_alert",
    "window_risk"
).count()
#  grouping windows on window tvoc alert and window risk
# Treat window risk as the “ground truth”
# Precision of window tvoc alert, Recall of window tvoc alert
# 
q5 = confusion_matrix.writeStream \
    .outputMode("complete") \
    .format("console") \
    .option("truncate", "false") \
    .start()

print("----===== Q5: run 120 =====---")
time.sleep(120)
q5.stop()
print("---===== Q5: completed =====---")

# question 6
#Configure a checkpoint directory
# task 3a
checkpoint_path_q6 = f"s3a://{my_bucket}/task4/checkpoints/q6_recovery/"
low_humidity_df_q6 = parsed_df.filter(col("humidity") < 50)

sliding_counts_q6 = parsed_df \
    .filter(col("humidity") < 50) \
    .groupBy(
        window(col("event_time"), "60 seconds", "30 seconds")
    ) \
    .agg(
        count("*").alias("low_humidity_count")
    )
# fisrst run
print("---===== Q6: run 1 =====---")
q6_first = sliding_counts_q6.writeStream \
    .outputMode("update") \
    .format("console") \
    .option("truncate", "false") \
    .option("checkpointLocation", checkpoint_path_q6) \
    .start()

time.sleep(90)
q6_first.stop()
print("---===== Q6: stopped 1 =====---")
# Stop the streaming query and then restart it using the same checkpoint #location
# restart and second run
time.sleep(5)
q6_restart = sliding_counts_q6.writeStream \
    .outputMode("update") \
    .format("console") \
    .option("truncate", "false") \
    .option("checkpointLocation", checkpoint_path_q6) \
    .start()

print("---===== Q6: restarted =====---")
time.sleep(60)
q6_restart.stop()
print("---===== Q6: completes =====---")

print("---===== doneeeeeee =====---")
spark.stop()
